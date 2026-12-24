"""Copy the playground's own clustering code out of Cluster Lab's template.html into play.js (a Node module), and the
56 classic 2-D benchmark sets out of data.json into bench.json. Run on the Mac before a box run, so the box trains
on exactly the code the playground runs."""
import json, os, re
LAB = os.path.expanduser("~/Desktop/Learning to Cluster/site/cluster_lab")
s = open(f"{LAB}/template.html").read()
NAMES = ["rng", "kmeans", "silhouette", "bestK", "beanPeaks", "pullPeaks", "selfGrade", "tuneSettings", "runOn",
         "asherMethod", "asherSettle", "groupBlobs", "ari", "gmm", "dbscan", "adaptiveDbscan", "overlapPeaks", "linkageCuts", "linkage", "wardAuto", "knn", "spectral", "louvain", "meanshift", "plateauPull"]
CONSTS = ["d2", "GEN", "TUNE", "PEAKVIEW", "ASHER", "SETTLE", "PLATEAU"]

def block(start):   # from start to the matching close of the first { (top-level declaration)
    i = s.index("{", start); depth = 0
    for j in range(i, len(s)):
        depth += s[j] == "{"; depth -= s[j] == "}"
        if depth == 0: return s[start:j + 1]

out = ["// AUTO-COPIED from Cluster Lab template.html by sync_play.py - do not edit here", re.search(r'^const PAL = .*$', s, re.M).group(0)]
for c in CONSTS:
    m = re.search(rf"^(const|let) {c}\s*=.*$", s, re.M)
    line = m.group(0)
    out.append(block(m.start()) + ";" if line.count("{") > line.count("}") else line)
for n in NAMES:
    m = re.search(rf"^function {n}\(", s, re.M); assert m, n
    out.append(block(m.start()))
out.append("module.exports = {" + ", ".join(NAMES + CONSTS) + ", getPV: () => PEAKVIEW, getAsher: () => ASHER, getSettle: () => SETTLE};")
open("play.js", "w").write("\n".join(out) + "\n")

D = json.load(open(f"{LAB}/data.json"))
bench = [{"name": x["name"].replace(" (2-D)", ""), "P": [[.05 + .9 * x["xy"][2*i] / 999, .05 + .9 * (999 - x["xy"][2*i+1]) / 999] for i in range(len(x["lab"]))], "L": x["lab"]}
         for x in D["sets"] if x.get("group") == "benchmark" and x.get("d") == 2]
json.dump(bench, open("bench.json", "w"))
print("play.js", len(out), "blocks; bench.json", len(bench), "sets")
