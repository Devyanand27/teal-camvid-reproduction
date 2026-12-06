"""Prepare CamVid (SegNet-Tutorial split, 11 classes, void=11 -> 255) at 256x256.

Follows the eDALD preprocessing (preprocess/camvid.py in jn-kim/two-stage-edald):
direct resize of the 480x360 SegNet-Tutorial images to 256x256 (bilinear for
images, nearest for labels). Writes uint8 numpy arrays per split.
"""
import os, sys, glob
import numpy as np
from PIL import Image

src = sys.argv[1]  # .../SegNet-Tutorial/CamVid
out = sys.argv[2]
os.makedirs(out, exist_ok=True)
for split in ["train", "val", "test"]:
    imgs = sorted(glob.glob(os.path.join(src, split, "*.png")))
    X, Y, names = [], [], []
    for p in imgs:
        name = os.path.basename(p)
        lp = os.path.join(src, split + "annot", name)
        x = Image.open(p).convert("RGB").resize((256, 256), Image.BILINEAR)
        y = Image.open(lp).resize((256, 256), Image.NEAREST)
        y = np.array(y, dtype=np.uint8)
        y[y == 11] = 255
        assert y[y != 255].max() <= 10
        X.append(np.array(x, dtype=np.uint8)); Y.append(y); names.append(name)
    np.save(os.path.join(out, f"{split}_img.npy"), np.stack(X))
    np.save(os.path.join(out, f"{split}_lbl.npy"), np.stack(Y))
    with open(os.path.join(out, f"{split}_names.txt"), "w") as f:
        f.write("\n".join(names))
    print(split, len(X))
