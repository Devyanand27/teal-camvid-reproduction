import torch, sys, re, time
import os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'al.py')).read()
fn = src[src.index('def median_sigma'):src.index('# ---------------- acquisition')]
import numpy as np; rng = np.random.default_rng(0); import torch.nn.functional as F
exec(fn)
def naive(X, size, sigma, prev=None):
    K = rbf(X, X, sigma); n=X.shape[0]; cur = torch.zeros(n, device=X.device)
    if prev is not None: cur = rbf(X, prev, sigma).max(1).values
    sel = torch.zeros(n, dtype=torch.bool, device=X.device); o=[]
    for _ in range(size):
        g = torch.clamp(K - cur[:, None], min=0).mean(0); g[sel] = -1; j=int(g.argmax()); sel[j]=True; o.append(j); cur=torch.maximum(cur,K[j])
    return o
torch.manual_seed(0)
for n,size,pv in [(256,20,0),(3000,1500,0),(5000,2500,300)]:
    X = torch.randn(n, 64, device='cuda') + torch.randn(10,64,device='cuda').repeat(n//10+1,1)[:n]*3
    prev = torch.randn(pv,64,device='cuda') if pv else None
    s = median_sigma(X)
    t=time.time(); a = maxherd(X, size, sigma=s, prev=prev).tolist(); t1=time.time()-t
    t=time.time(); b = naive(X, size, s, prev); t2=time.time()-t
    print(n, size, 'identical' if a==b else f'DIFF first at {next(i for i,(x,y) in enumerate(zip(a,b)) if x!=y)}', f'lazy {t1:.2f}s naive {t2:.2f}s')
