"""Matched-backbone low-budget pixel AL on CamVid: TEAL vs PixelPick vs 2-stage eDALD.

All methods share: frozen DINOv3 ViT-B/16 features (cached), the same Mini-DPT-style
head (64x64 decoder grid), the same training schedule (warm-started each round,
<=10 epochs, Adam 1e-4, stop once epoch train accuracy >= 95%), 10 rounds with
m = round(0.1*N) (1 px/img) or round(1.0*N) (10 px/img) pixels per round, so the
final (round 9) model is trained on exactly 1 or 10 labels per image on average.

Usage: python al.py --method teal|pixelpick|edald|full --budget 1|10 --seed 0
"""
import argparse, json, os, time, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--method", required=True)
p.add_argument("--budget", type=int, default=1)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--data", default="/root/data")
p.add_argument("--out", default="/root/results")
p.add_argument("--rounds", type=int, default=10)
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--bs", type=int, default=4)
p.add_argument("--k_local", type=int, default=20)        # TEAL local herding budget
p.add_argument("--keep_global", type=float, default=0.5)
p.add_argument("--edald_local_cand", type=int, default=10000)
p.add_argument("--edald_local_budget", type=int, default=50)
p.add_argument("--mc_steps", type=int, default=5)
p.add_argument("--mc_p", type=float, default=0.2)
p.add_argument("--full_epochs", type=int, default=50)
p.add_argument("--no_early_stop", action="store_true")
p.add_argument("--tag", default="")
p.add_argument("--save_queries", action="store_true")  # output-only: no effect on RNG or selection
args = p.parse_args()

dev = "cuda"
torch.manual_seed(args.seed); np.random.seed(args.seed)
rng = np.random.default_rng(args.seed)
NC, IGN, S, G, T = 11, 255, 256, 64, 16  # classes, ignore, image size, decoder grid, token grid
LAYER_IDX = {2: 0, 5: 1, 8: 2, 9: 3, 10: 4, 11: 5}
HEAD_LAYERS = [2, 5, 8, 11]
HERD_LAYERS = [8, 9, 10, 11]
os.makedirs(args.out, exist_ok=True)
tag = f"{args.method}_b{args.budget}_s{args.seed}{args.tag}"
logf = open(os.path.join(args.out, tag + ".log"), "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()
log(json.dumps(vars(args)))

# ---------------- data ----------------
def load(split):
    f = torch.from_numpy(np.load(os.path.join(args.data, f"{split}_feat.npy")))  # N,6,768,16,16 fp16
    y = torch.from_numpy(np.load(os.path.join(args.data, f"{split}_lbl.npy")).astype(np.int64))
    return f, y
ftr, ytr = load("train"); fva, yva = load("val"); fte, yte = load("test")
N = ftr.shape[0]
# fixed per-layer (per-channel) normalization, stats over all training tokens (exact, equivalent to Welford)
ftr = ftr.to(dev); fva = fva.to(dev); fte = fte.to(dev)   # keep host RAM small (VM has 16 GB)
s1 = torch.zeros(6, 768, device=dev, dtype=torch.float64); s2 = torch.zeros_like(s1)
for i in range(0, N, 32):
    c = ftr[i:i + 32].double(); s1 += c.sum((0, 3, 4)); s2 += (c ** 2).sum((0, 3, 4))
cnt = N * T * T
mu = (s1 / cnt).float(); sd = ((s2 / cnt - (s1 / cnt) ** 2).clamp_min(0).sqrt() + 1e-6).float()
def norm(f):
    return torch.cat([((f[i:i + 32].float() - mu[None, :, :, None, None]) / sd[None, :, :, None, None]).half()
                      for i in range(0, f.shape[0], 32)])
ftr_n = norm(ftr); fva_n = norm(fva); fte_n = norm(fte)
del ftr, fva, fte
ytr_d = ytr.to(dev)
head_idx = [LAYER_IDX[l] for l in HEAD_LAYERS]
herd_idx = [LAYER_IDX[l] for l in HERD_LAYERS]
# herding descriptors per token: N,256,3072
H_tok = ftr_n[:, herd_idx].float().reshape(N, 4 * 768, T * T).permute(0, 2, 1).contiguous()
log(f"N_train={N} N_val={fva_n.shape[0]} N_test={fte_n.shape[0]}")

# ---------------- head ----------------
class RCU(nn.Module):
    def __init__(s, c):
        super().__init__(); s.c1 = nn.Conv2d(c, c, 3, 1, 1); s.c2 = nn.Conv2d(c, c, 3, 1, 1)
    def forward(s, x):
        return x + s.c2(F.relu(s.c1(F.relu(x))))
class Fuse(nn.Module):
    def __init__(s, c, up=True):
        super().__init__(); s.r1 = RCU(c); s.r2 = RCU(c); s.oc = nn.Conv2d(c, c, 1); s.up = up
    def forward(s, x, skip=None):
        if skip is not None: x = x + s.r1(skip)
        x = s.r2(x)
        if s.up: x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True)
        return s.oc(x)
class MiniDPT(nn.Module):
    """Mini-DPT variant per TEAL App. B: 4 layers -> 1x1 proj to 128 ch, DPT reassemble
    (ConvT x4, ConvT x2, identity, strided 3x3 conv) -> pyramid 64/32/16/8, residual fusion,
    logits on a 64x64 grid (bilinearly upsampled to 256 outside)."""
    def __init__(s, nc=NC, c=128, feat=64):
        super().__init__()
        s.proj = nn.ModuleList([nn.Conv2d(768, c, 1) for _ in range(4)])
        s.rs = nn.ModuleList([nn.ConvTranspose2d(c, c, 4, 4, bias=False), nn.ConvTranspose2d(c, c, 2, 2, bias=False),
                              nn.Identity(), nn.Conv2d(c, c, 3, 2, 1, bias=False)])
        s.rn = nn.ModuleList([nn.Conv2d(c, feat, 3, 1, 1, bias=False) for _ in range(4)])
        s.f4 = Fuse(feat); s.f3 = Fuse(feat); s.f2 = Fuse(feat); s.f1 = Fuse(feat, up=False)
        s.h1 = nn.Conv2d(feat, feat // 2, 3, 1, 1); s.drop = nn.Dropout(0.0); s.h2 = nn.Conv2d(feat // 2, nc, 1)
    def forward(s, f):  # f: B,4,768,16,16
        l = [s.rn[i](s.rs[i](s.proj[i](f[:, i]))) for i in range(4)]
        x = s.f4(l[3]); x = s.f3(x, l[2]); x = s.f2(x, l[1]); x = s.f1(x, l[0])
        return s.h2(s.drop(F.relu(s.h1(x))))  # B,nc,64,64

def up(logits): return F.interpolate(logits, size=(S, S), mode="bilinear", align_corners=False)

model = MiniDPT().to(dev)
log("head params", sum(p.numel() for p in model.parameters()),
    "resampling params", sum(p.numel() for p in model.rs.parameters()))

def feats_of(fn, idx): return fn[idx][:, head_idx].float()

def train_round(lab_mask, epochs):
    """lab_mask: N,256,256 bool on dev. Train on labeled pixels only (others ignored)."""
    imgs = torch.nonzero(lab_mask.flatten(1).any(1)).flatten().cpu().numpy()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    model.train()
    for ep in range(epochs):
        perm = rng.permutation(imgs); corr = tot = 0; ls = 0.
        for i in range(0, len(perm), args.bs):
            b = torch.from_numpy(perm[i:i + args.bs]).to(dev)
            y = ytr_d[b].clone(); y[~lab_mask[b]] = IGN
            out = up(model(feats_of(ftr_n, b)))
            loss = F.cross_entropy(out, y, ignore_index=IGN)
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                m = y != IGN; corr += (out.argmax(1)[m] == y[m]).sum().item(); tot += m.sum().item(); ls += loss.item() * m.sum().item()
        acc = corr / max(tot, 1)
        if acc >= 0.95 and not args.no_early_stop:
            return ep + 1, acc, ls / max(tot, 1)
    return epochs, acc, ls / max(tot, 1)

@torch.no_grad()
def evaluate(fn, y):
    model.eval(); cm = torch.zeros(NC, NC, dtype=torch.long, device=dev)
    for i in range(0, fn.shape[0], 32):
        b = torch.arange(i, min(i + 32, fn.shape[0]), device=dev)
        pred = up(model(feats_of(fn, b))).argmax(1); gt = y[i:i + 32].to(dev)
        m = gt != IGN
        cm += torch.bincount(gt[m] * NC + pred[m], minlength=NC * NC).view(NC, NC)
    cm = cm.double(); iou = cm.diag() / (cm.sum(0) + cm.sum(1) - cm.diag())
    return float(np.nanmean(iou.cpu().numpy()) * 100), (iou.cpu().numpy() * 100).round(2).tolist()

@torch.no_grad()
def predict_grid(bidx, mc=False):
    """softmax probs on the 64x64 decoder grid."""
    model.eval()
    if mc: model.drop.p = args.mc_p; model.drop.train()
    out = model(feats_of(ftr_n, bidx))
    model.drop.p = 0.0; model.drop.eval()
    return out

# ---------------- herding ----------------
def median_sigma(X, s=2.0, max_n=2000):
    if X.shape[0] > max_n:
        X = X[torch.from_numpy(rng.choice(X.shape[0], max_n, replace=False)).to(X.device)]
    d = torch.cdist(X, X); iu = torch.triu_indices(X.shape[0], X.shape[0], 1, device=X.device)
    d = d[iu[0], iu[1]]; d = d[d > 0]
    return s * (d.median().item() if d.numel() else 1.0)

def rbf(A, B, sigma): return torch.exp(-(torch.cdist(A, B) / sigma) ** 2)

def maxherd(X, size, sigma=None, prev=None, chunk=None):
    """Greedy MaxHerding: maximize mean_i max_{j in S} k(x_i, x_j) over pool X.
    prev: optional features counted as already covering the pool (eDALD-style)."""
    n = X.shape[0]; size = min(size, n)
    if size <= 0: return torch.empty(0, dtype=torch.long)
    sigma = sigma or median_sigma(X)
    K = rbf(X, X, sigma)
    cur = torch.zeros(n, device=X.device)
    if prev is not None and prev.shape[0] > 0:
        cur = rbf(X, prev, sigma).max(1).values
    # Lazy greedy (exact for this submodular objective): gains only shrink as cur grows,
    # so stale gains are upper bounds; re-evaluate the top-B bounds until the best is fresh.
    ub = torch.clamp(K - cur[None, :], min=0).mean(1)  # K symmetric: row j = gains of adding j
    order = []; B = 64
    for _ in range(size):
        while True:
            idx = torch.topk(ub, min(B, n)).indices
            g = torch.clamp(K[idx] - cur[None, :], min=0).mean(1)
            ub[idx] = g
            jj = int(torch.argmax(g))
            if g[jj] >= ub.max():
                j = int(idx[jj]); break
        order.append(j); ub[j] = -float("inf")
        cur = torch.maximum(cur, K[j])
    del K
    return torch.tensor(order, dtype=torch.long)

# ---------------- acquisition ----------------
m_round = round(args.budget * 0.1 * N)
lab = torch.zeros(N, S, S, dtype=torch.bool, device=dev)
valid_px = (ytr_d != IGN)                       # never query void pixels (as eDALD's candidate filter)
cell_c = torch.arange(G, device=dev) * 4 + 2    # decoder-cell centre pixel coords (offsets 2,6,10,14 in a token)

def token_has_label():
    return lab.view(N, T, 16, T, 16).any(4).any(2).flatten(1)  # N,256

def teal_tokens_stage1(round0):
    """two-level herding in native token space. returns list of (img, token) candidates."""
    has_lab = token_has_label()
    # token is valid if unlabeled and has at least one queryable (non-void, unlabeled) cell centre
    cv = valid_px[:, cell_c][:, :, cell_c] & ~lab[:, cell_c][:, :, cell_c]   # N,64,64
    tok_ok = cv.view(N, T, 4, T, 4).any(4).any(2).flatten(1) & ~has_lab
    pool_f, pool_id = [], []
    for n in range(N):
        ids = torch.nonzero(tok_ok[n]).flatten()
        if ids.numel() == 0: continue
        X = H_tok[n, ids]
        s_loc = maxherd(X, args.k_local)
        pool_f.append(X[s_loc.to(dev)]); pool_id += [(n, int(t)) for t in ids[s_loc.to(dev)].tolist()]
    M = torch.cat(pool_f)
    size = m_round if round0 else int(round(args.keep_global * M.shape[0]))
    sel = maxherd(M, size)
    log(f"  TEAL stage1: |M|={M.shape[0]} |C|={len(sel)}")
    return [pool_id[i] for i in sel.tolist()], cv

def acquire_teal(rnd):
    cands, cv = teal_tokens_stage1(round0=(rnd == 0))
    new = torch.zeros_like(lab)
    if rnd == 0:  # no model yet: label one cell centre per herded token (closest to token centre)
        order = [(1, 1), (1, 2), (2, 1), (2, 2), (0, 1), (1, 0), (0, 2), (2, 0), (1, 3), (3, 1), (2, 3), (3, 2), (0, 0), (0, 3), (3, 0), (3, 3)]
        for n, t in cands:
            ti, tj = divmod(t, T)
            for a, b in order:
                ci, cj = ti * 4 + a, tj * 4 + b
                if cv[n, ci, cj]: new[n, ci * 4 + 2, cj * 4 + 2] = True; break
        return new
    cand_mask = torch.zeros(N, T, T, dtype=torch.bool, device=dev)
    for n, t in cands: cand_mask[n, t // T, t % T] = True
    cell_ok = cand_mask.repeat_interleave(4, 1).repeat_interleave(4, 2) & cv     # N,64,64
    imgs = torch.nonzero(cell_ok.flatten(1).any(1)).flatten()
    scores = torch.full((N, G, G), float("inf"), device=dev)
    for i in range(0, len(imgs), 64):
        b = imgs[i:i + 64]
        pr = predict_grid(b).softmax(1).topk(2, dim=1).values
        scores[b] = pr[:, 0] - pr[:, 1]
    scores[~cell_ok] = float("inf")
    flat = scores.flatten(); k = min(m_round, int(cell_ok.sum()))
    top = torch.topk(-flat, k).indices
    n_, rem = top // (G * G), top % (G * G); ci, cj = rem // G, rem % G
    new[n_, ci * 4 + 2, cj * 4 + 2] = True
    return new

def acquire_pixelpick(rnd):
    new = torch.zeros_like(lab)
    ok = valid_px & ~lab
    if rnd == 0:
        idx = torch.nonzero(ok.flatten()).flatten()
        pick = idx[torch.from_numpy(rng.choice(idx.numel(), m_round, replace=False)).to(dev)]
        new.view(-1)[pick] = True; return new
    scores = torch.empty(N, S, S, device=dev)
    for i in range(0, N, 32):
        b = torch.arange(i, min(i + 32, N), device=dev)
        pr = up(predict_grid(b)).softmax(1).topk(2, dim=1).values
        scores[b] = pr[:, 0] - pr[:, 1]
    scores[~ok] = float("inf")
    top = torch.topk(-scores.flatten(), m_round).indices
    new.view(-1)[top] = True; return new

ed_cands = None
def pixel_feats(n, pix):
    """DINOv3 herding descriptors bilinearly upsampled to pixel resolution, at flat pixel ids."""
    f = H_tok[n].t().reshape(1, -1, T, T)
    yy = (pix // S).float(); xx = (pix % S).float()
    grid = torch.stack([(xx + 0.5) / S * 2 - 1, (yy + 0.5) / S * 2 - 1], -1).view(1, 1, -1, 2)
    return F.grid_sample(f, grid, mode="bilinear", align_corners=False, padding_mode="border")[0, :, 0].t()

def acquire_edald(rnd):
    global ed_cands
    if ed_cands is None:  # fixed random local candidate pool per image (eDALD: local_candidate=10000)
        ed_cands = []
        for n in range(N):
            v = torch.nonzero(valid_px[n].flatten()).flatten().cpu().numpy()
            c = rng.choice(v, min(args.edald_local_cand, len(v)), replace=False)
            ed_cands.append(torch.from_numpy(np.sort(c)).to(dev))
    new_f, new_id, prev_f = [], [], []
    for n in range(N):
        labn = lab[n].flatten()
        prev_pix = torch.nonzero(labn).flatten()
        if prev_pix.numel(): prev_f.append(pixel_feats(n, prev_pix))
        c = ed_cands[n][~labn[ed_cands[n]]]
        X = pixel_feats(n, c)
        s = maxherd(X, args.edald_local_budget).to(dev)
        new_f.append(X[s]); new_id += [(n, int(q)) for q in c[s].tolist()]
    Xn = torch.cat(new_f)
    prev = torch.cat(prev_f) if prev_f else None
    if prev is not None and prev.shape[0] > 5000:
        prev = prev[torch.from_numpy(rng.choice(prev.shape[0], 5000, replace=False)).to(dev)]
    size = m_round if rnd == 0 else max(1, round(args.keep_global * Xn.shape[0]))
    sigma = median_sigma(torch.cat([prev, Xn]) if prev is not None else Xn)
    sel = maxherd(Xn, size, sigma=sigma, prev=prev).tolist()
    log(f"  eDALD stage1: |M|={Xn.shape[0]} |C|={len(sel)} prev={0 if prev is None else prev.shape[0]}")
    new = torch.zeros_like(lab)
    if rnd == 0:
        for i in sel:
            n, q = new_id[i]; new[n].view(-1)[q] = True
        return new
    # stage 2: eBALD = entropy(deterministic) + BALD mutual information (MC dropout in the head)
    by_img = {}
    for i in sel:
        n, q = new_id[i]; by_img.setdefault(n, []).append(q)
    cand = []
    for n, qs in by_img.items():
        b = torch.tensor([n], device=dev); qs_t = torch.tensor(qs, device=dev)
        p0 = up(predict_grid(b)).softmax(1)[0].flatten(1)[:, qs_t]           # C,q
        ent = -(p0 * torch.log(p0 + 1e-8)).sum(0)
        ps = torch.stack([up(predict_grid(b, mc=True)).softmax(1)[0].flatten(1)[:, qs_t] for _ in range(args.mc_steps)])  # K,C,q
        pm = ps.mean(0)
        mi = -(pm * torch.log(pm + 1e-8)).sum(0) + (ps * torch.log(ps + 1e-8)).sum(1).mean(0)
        sc = (ent + mi).tolist()
        cand += [(sc[j], n, qs[j]) for j in range(len(qs))]
    cand.sort(key=lambda t: -t[0])
    for _, n, q in cand[:m_round]: new[n].view(-1)[q] = True
    return new

# ---------------- main ----------------
t_start = time.time()
if args.method == "full":
    lab[:] = valid_px
    best = None
    for e in range(args.full_epochs):
        model.train(); perm = rng.permutation(N)
        opt = getattr(model, "_opt", None) or torch.optim.Adam(model.parameters(), lr=args.lr); model._opt = opt
        for i in range(0, N, args.bs):
            b = torch.from_numpy(perm[i:i + args.bs]).to(dev)
            loss = F.cross_entropy(up(model(feats_of(ftr_n, b))), ytr_d[b], ignore_index=IGN)
            opt.zero_grad(); loss.backward(); opt.step()
        if (e + 1) % 5 == 0:
            v, _ = evaluate(fva_n, yva); t, _ = evaluate(fte_n, yte)
            log(f"full epoch {e+1}: val mIoU {v:.2f} test mIoU {t:.2f}")
    v, vc = evaluate(fva_n, yva); t, tc = evaluate(fte_n, yte)
    json.dump({"method": "full", "seed": args.seed, "val": v, "test": t, "val_cls": vc, "test_cls": tc},
              open(os.path.join(args.out, tag + ".json"), "w"))
    raise SystemExit

acq = {"teal": acquire_teal, "pixelpick": acquire_pixelpick, "edald": acquire_edald}[args.method]
hist = []; q_rounds = []
for rnd in range(args.rounds):
    t0 = time.time()
    new = acq(rnd)
    assert not (new & lab).any() and not (new & ~valid_px).any()
    lab |= new
    if args.save_queries: q_rounds.append(torch.nonzero(new).cpu().numpy().astype(np.int16))  # (img, y, x)
    t1 = time.time()
    ep, acc, ls = train_round(lab, args.epochs)
    v, vc = evaluate(fva_n, yva); t, tc = evaluate(fte_n, yte)
    nl = int(lab.sum())
    tl = token_has_label(); multi = (lab.view(N, T, 16, T, 16).sum((2, 4)).flatten(1) > 1).sum().item() / max(1, tl.sum().item())
    hist.append({"round": rnd, "n_labels": nl, "px_per_img": nl / N, "new": int(new.sum()), "epochs": ep,
                 "train_acc": acc, "val": v, "test": t, "acq_s": t1 - t0, "train_s": time.time() - t1, "multi_label_tokens": multi})
    log(f"round {rnd}: labels={nl} ({nl/N:.2f}/img) new={int(new.sum())} ep={ep} tr_acc={acc:.3f} "
        f"val={v:.2f} test={t:.2f} acq={t1-t0:.1f}s train={time.time()-t1:.1f}s multi_tok={multi:.3f}")
if args.save_queries:
    np.savez_compressed(os.path.join(args.out, tag + "_queries.npz"), **{f"round{i}": q for i, q in enumerate(q_rounds)})
yl = ytr_d[lab]
cls_hist = torch.bincount(yl, minlength=NC).tolist()
json.dump({"method": args.method, "budget": args.budget, "seed": args.seed, "final_val": hist[-1]["val"],
           "final_test": hist[-1]["test"], "val_cls": vc, "test_cls": tc, "label_class_hist": cls_hist,
           "hist": hist, "wall_s": time.time() - t_start, "args": vars(args)},
          open(os.path.join(args.out, tag + ".json"), "w"))
log(f"FINAL {tag}: val {hist[-1]['val']:.2f} test {hist[-1]['test']:.2f} wall {time.time()-t_start:.0f}s")
