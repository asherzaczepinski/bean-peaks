#!/bin/bash
# Runs ON the rented box (PLAN.md): pins, smoke of all three stages, then simple -> cache -> train.
cd /root/radius
ulimit -n 65536
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 LTC=/root/ltc
mkdir -p results data; L=results/run_log.txt; touch $L
TV=$(python -c "import torch; print(torch.__version__)")
pip install -q -r /root/ltc/picker4/requirements.txt > results/pip_log.txt 2>&1
python -c "import torch, sklearn; assert torch.__version__ == '$TV' and sklearn.__version__ == '1.6.1'" >> $L 2>&1 || { echo "!! pins failed" >> $L; touch /root/DONE2; exit 1; }
fail(){ echo "!! $1 failed" >> $L; tar czf results/radius_results.tgz results/*.txt results/*.json 2>/dev/null; touch /root/DONE2; exit 1; }
for st in simple cache train; do
  SMOKE=1 python radius.py $st > results/smoke_${st}_log.txt 2>&1 && grep -q "$(echo $st | tr a-z A-Z) DONE" results/smoke_${st}_log.txt || fail "smoke $st"
done
echo "$(date) smoke ok" >> $L
python radius.py simple > results/simple_log.txt 2>&1 && grep -q "SIMPLE DONE" results/simple_log.txt || fail simple
grep -E "real-whole|synthetic" results/simple_log.txt >> $L
python radius.py cache > results/cache_log.txt 2>&1 && grep -q "CACHE DONE" results/cache_log.txt || fail cache
tail -n 2 results/cache_log.txt | head -n 1 >> $L
python radius.py train > results/train_log.txt 2>&1
grep "fold .* done" results/train_log.txt >> $L
grep -q "TRAIN DONE" results/train_log.txt && echo "RADIUS DONE" >> $L || echo "!! train failed" >> $L
tar czf results/radius_results.tgz results/*.txt results/simple.json results/learned.json results/*smoke*.json 2>/dev/null
touch /root/DONE2
