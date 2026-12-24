#!/bin/bash
# Runs ON the box: made-up sets for choosing HDBSCAN's setting, then hdbscan_eval.py. Output: merge/out/hdb_*.
cd /root/radius/merge; mkdir -p data out; L=out/hdb_log.txt
curl -fsSL https://nodejs.org/dist/v20.18.1/node-v20.18.1-linux-x64.tar.xz | tar xJ -C /root && export PATH=/root/node-v20.18.1-linux-x64/bin:$PATH
node gen.js raw data/raw.jsonl && python -c "import sklearn; print('sklearn', sklearn.__version__)" > $L 2>&1
python hdbscan_eval.py >> $L 2>&1
touch /root/DONE2
