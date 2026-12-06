#!/bin/bash
# Originally run with WORKDIR=/root on the GPU VM. Set WORKDIR to the repo checkout (with data/ inside) to rerun.
cd "${WORKDIR:-/root}"
while [ ! -f rerun/main_runs/DONE ]; do sleep 10; done
( for s in 0 1 2; do for b in 1 10; do echo "edald $b $s --no_early_stop --tag _noes"; done; done
  for s in 3 4 5 6 7 8 9; do for b in 1 10; do for m in teal pixelpick; do echo "$m $b $s"; done; done; done
  for s in 0 1 2 3 4; do for b in 1 10; do for m in teal pixelpick; do echo "$m $b $s --no_early_stop --tag _noes"; done; done; done
  for s in 3 4 5; do for b in 1 10; do echo "edald $b $s"; done; done ) > jobs2.txt
cat jobs2.txt | xargs -P 3 -L 1 bash -c 'python code/al.py --data data --method $0 --budget $1 --seed $2 $3 $4 $5 --out rerun/main_runs > rerun/main_runs/stdout2_$0_b$1_s$2$5.txt 2>&1'
echo SWEEP2_DONE > rerun/main_runs/DONE2
