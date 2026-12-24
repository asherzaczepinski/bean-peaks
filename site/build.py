"""Build Bean Blobs (site/index.html): template + the playground's own code (merge/play.js, features.js,
combine_page.js, makeSet from gen.js) + the 56 benchmarks + the transformer weights (Cluster Lab's combine.json)."""
import json, os, re
here = os.path.dirname(os.path.abspath(__file__)); M = f"{here}/../merge"
rd = lambda p: open(p).read()
code = rd(f"{M}/play.js").replace(re.search(r"^module\.exports.*$", rd(f"{M}/play.js"), re.M).group(0), "")
feat = rd(f"{M}/features.js"); feat = re.sub(r"^const d2 = .*$", "", feat, flags=re.M); feat = re.sub(r"^module\.exports.*$", "", feat, flags=re.M)
gen = rd(f"{M}/gen.js"); i = gen.index("function makeSet(r){"); depth = 0
for j in range(gen.index("{", i), len(gen)):
    depth += gen[j] == "{"; depth -= gen[j] == "}"
    if depth == 0: break
make = gen[i:j + 1].replace("p.GEN", "GEN")
code += "\n" + feat + "\nlet LEARNED = null;\n" + rd(f"{M}/combine_page.js") + "\n" + make + "\n"
bench = [{"name": b["name"], "P": [[round(x, 4), round(y, 4)] for x, y in b["P"]], "L": b["L"]} for b in json.load(open(f"{M}/bench.json"))]
comb = rd(os.path.expanduser("~/Desktop/Learning to Cluster/site/cluster_lab/combine.json"))
s = rd(f"{here}/template.html")
s = s.replace("__CODE__", code).replace("__BENCH__", json.dumps(bench, separators=(",", ":"))).replace("__COMBINE__", comb.replace("<", "\\u003c"))
head = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"></head><body>'
os.makedirs(f"{here}/vercel/bean-blobs", exist_ok=True)
for p in (f"{here}/index.html", f"{here}/vercel/bean-blobs/index.html"): open(p, "w").write(head + s + "</body></html>")
open(f"{here}/artifact.html", "w").write(s)
print("built", len(s) // 1024, "KB")
