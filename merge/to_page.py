"""out/combine_weights.json -> Cluster Lab's combine.json (weights as base64 float32, much smaller than JSON lists)."""
import base64, json, os, sys
import numpy as np
src = sys.argv[1] if len(sys.argv) > 1 else "out/combine_weights.json"
C = json.load(open(src))
C["W"] = {k: {"b": base64.b64encode(np.asarray(v, np.float32).ravel().tobytes()).decode(), "s": list(np.shape(v)) or [1]} for k, v in C["W"].items()}
dst = os.path.expanduser("~/Desktop/Learning to Cluster/site/cluster_lab/combine.json")
json.dump(C, open(dst, "w")); print("wrote", dst, os.path.getsize(dst) // 1024, "KB")
