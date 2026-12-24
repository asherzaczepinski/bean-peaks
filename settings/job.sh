#!/bin/bash
# Runs ON the rented box: Node -> practice data (made-up clustering sets, score of every setting) and the 24-benchmark
# test file, then train.py (smoke first). Results land in settings/out/.
cd /root/radius/settings; mkdir -p data out; L=out/run_log.txt; touch $L
fail(){ echo "!! $1 failed" >> $L; touch /root/DONE2; exit 1; }
curl -fsSL https://nodejs.org/dist/v20.18.1/node-v20.18.1-linux-x64.tar.xz | tar xJ -C /root || fail "node download"
export PATH=/root/node-v20.18.1-linux-x64/bin:$PATH; node -v >> $L
NSETS=${NSETS:-30000}; J=$(nproc); [ $J -gt 48 ] && J=48; PER=$(( (NSETS + J - 1) / J ))
echo "$(date) generating $NSETS made-up sets on $J cores" >> $L
node gen.js bench data/bench.json 2> out/bench_log.txt &
for i in $(seq 0 $((J-1))); do node gen.js synth $((i*PER)) $PER data/synth_$i.jsonl & done
wait
[ -s data/bench.json ] || fail "bench gen"
echo "$(date) data done: $(cat data/synth_*.jsonl | wc -l) sets, $(du -sh data | cut -f1)" >> $L
python train.py "data/synth_*.jsonl" --bench data/bench.json --out out/smoke --smoke --epochs 1 --seeds 1 > out/smoke_log.txt 2>&1 && grep -q "SETTINGS DONE" out/smoke_log.txt || fail "smoke"
echo "$(date) smoke ok" >> $L
python train.py "data/synth_*.jsonl" --bench data/bench.json --out out > out/train_stdout.txt 2>&1
grep -q "SETTINGS DONE" out/train_log.txt && echo "$(date) SETTINGS DONE" >> $L || echo "!! train failed" >> $L
grep SUMMARY out/train_log.txt >> $L
rm -rf out/smoke/settings_weights.json
touch /root/DONE2
