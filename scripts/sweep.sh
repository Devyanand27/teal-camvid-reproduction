#!/bin/bash
# Originally run with WORKDIR=/root on the GPU VM. Set WORKDIR to the repo checkout (with data/ inside) to rerun.
cd "${WORKDIR:-/root}"
mkdir -p rerun/main_runs
( for s in 0 1 2; do for b in 1 10; do echo "edald $b $s"; done; done
  for s in 0 1 2; do for b in 1 10; do for m in teal pixelpick; do echo "$m $b $s"; done; done; done
  for s in 0 1 2; do echo "full 1 $s"; done ) > jobs.txt
cat jobs.txt | xargs -P 3 -L 1 bash -c 'python code/al.py --data data --method $0 --budget $1 --seed $2 --out rerun/main_runs > rerun/main_runs/stdout_$0_b$1_s$2.txt 2>&1'
echo SWEEP_DONE > rerun/main_runs/DONE
