#!/bin/bash
# Extra eDALD seeds at 10 px/img (main protocol, unchanged) + reproducibility controls.
set -x
# Originally run with WORKDIR=/root on the GPU VM. Set WORKDIR to the repo checkout (with data/ inside) to rerun.
cd "${WORKDIR:-/root}"
mkdir -p rerun/extra_10px
pip list --format=freeze | grep -E "^(torch|torchvision)==" > c.txt
pip install -q -c c.txt "timm==1.0.31" scipy 2>&1 | grep -v -i notice
python -c "import torch,timm;print('torch',torch.__version__,'timm',timm.__version__)"
nvidia-smi --query-gpu=name,driver_version --format=csv
[ -d SegNet-Tutorial ] || (git clone -q --depth 1 --filter=blob:none --sparse https://github.com/alexgkendall/SegNet-Tutorial && cd SegNet-Tutorial && git sparse-checkout set CamVid && git rev-parse HEAD)
python code/prep_data.py SegNet-Tutorial/CamVid data
python code/cache_feats.py data
sha256sum data/*_lbl.npy data/*_img.npy data/*_feat.npy > rerun/extra_10px/data_sha256.txt
( for s in 6 7 8 9; do echo "edald 10 $s"; done; echo "edald 10 0 --tag _repro"; echo "teal 10 0 --tag _repro" ) > rerun/extra_10px/jobs.txt
cat rerun/extra_10px/jobs.txt | xargs -P 6 -L 1 bash -c 'python code/al.py --data data --method $0 --budget $1 --seed $2 $3 $4 --save_queries --out rerun/extra_10px > rerun/extra_10px/stdout_$0_b$1_s$2$4.txt 2>&1'
echo DONE > rerun/extra_10px/DONE
