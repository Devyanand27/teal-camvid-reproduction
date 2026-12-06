"""Extract frozen DINOv3 ViT-B/16 (LVD-1689M) patch-token features for CamVid.

Layers (0-indexed transformer blocks): 2,5,8 (head + herding), 9,10 (herding), 11.
Saved as fp16 arrays of shape (N, 6, 768, 16, 16) in order LAYERS.
Weights: timm 'vit_base_patch16_dinov3.lvd1689m' (ungated re-host of
facebook/dinov3-vitb16-pretrain-lvd1689m).
"""
import sys, os, time
import numpy as np
import torch, timm

LAYERS = [2, 5, 8, 9, 10, 11]
data = sys.argv[1]
dev = "cuda"
model = timm.create_model("vit_base_patch16_dinov3.lvd1689m", pretrained=True, img_size=256).to(dev).eval()
cfg = timm.data.resolve_data_config({}, model=model)
print("data cfg", cfg)
mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
for split in ["train", "val", "test"]:
    X = np.load(os.path.join(data, f"{split}_img.npy"))
    feats = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(X), 32):
            x = torch.from_numpy(X[i:i + 32]).to(dev).permute(0, 3, 1, 2).float() / 255.
            x = (x - mean) / std
            outs = model.forward_intermediates(x, indices=LAYERS, norm=False, output_fmt="NCHW", intermediates_only=True)
            f = torch.stack(outs, 1)  # B,6,768,16,16
            assert f.shape[2:] == (768, 16, 16), f.shape
            feats.append(f.half().cpu())
    feats = torch.cat(feats).numpy()
    np.save(os.path.join(data, f"{split}_feat.npy"), feats)
    print(split, feats.shape, f"{time.time()-t0:.1f}s")
