"""Build Bean Peaks (beansite/index.html): template + the playground's own code (merge/play.js) + settings/study.js
(bean peaks, the settings grid, point features, made-up clustering data) + the ordinary-clustering benchmarks
+ the settings finder's weights (settings/out/settings_weights.json, if trained)."""
import json, os, re
here = os.path.dirname(os.path.abspath(__file__)); R = f"{here}/.."
rd = lambda p: open(p).read()
code = re.sub(r"^module\.exports.*$", "", rd(f"{R}/merge/play.js"), flags=re.M)
study = rd(f"{R}/settings/study.js"); nodeonly = lambda src: "\n".join(l for l in src.split("\n") if "// node-only" not in l) + "\n"
code += "\n" + nodeonly(study) + nodeonly(rd(f"{R}/settings/finder.js"))
blob = json.loads("[" + re.search(r"const BLOBSETS = \[(.*?)\];", study, re.S).group(1) + "]")
bench = [{"name": b["name"], "P": [[round(x, 4), round(y, 4)] for x, y in b["P"]], "L": b["L"]} for b in json.load(open(f"{R}/merge/bench.json")) if b["name"] in blob or b["name"].startswith("graves/zigzag")]
wp = f"{R}/settings/out/settings_weights.json"
finder = rd(wp) if os.path.exists(wp) else "null"
res = f"{R}/settings/out/results.json"
results = rd(res) if os.path.exists(res) else "null"
s = rd(f"{here}/template.html").replace("__CODE__", code).replace("__BENCH__", json.dumps(bench, separators=(",", ":")))
s = s.replace("__FINDER__", finder).replace("__FRESULTS__", results)
head = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"></head><body>'
os.makedirs(f"{here}/vercel/bean-peaks", exist_ok=True)
for p in (f"{here}/index.html", f"{here}/vercel/bean-peaks/index.html"): open(p, "w").write(head + s + "</body></html>")
print("built", len(s) // 1024, "KB")
