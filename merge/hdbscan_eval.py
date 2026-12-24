"""HDBSCAN (scikit-learn) on the 56 classic 2-D benchmarks, next to the learned combine (runs on the box).
Fair setting: min_cluster_size and selection method chosen on the 400 held-out MADE-UP sets (the same sets the
learned combine used for its choices). Also shown: HDBSCAN defaults, and the best single setting picked on the
benchmarks themselves (unfair upper bound). Noise (-1) scored as one group, and also with noise points given to the
nearest group."""
import json, sys, numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score as ari
raw = [json.loads(l) for l in open("data/raw.jsonl")]; B = json.load(open("bench.json")); C = json.load(open("out/compare.json"))
assert [b["name"] for b in B] == C["names"]
L = np.array(C["learned"])
GRID = [(m, s) for m in (5, 8, 10, 15, 20, 30, 45) for s in ("eom", "leaf")]
def run(P, m, s, fill):
    P = np.array(P); lab = HDBSCAN(min_cluster_size=m, cluster_selection_method=s).fit_predict(P)
    if fill and (lab >= 0).any() and (lab < 0).any():
        good = lab >= 0; d = ((P[~good][:, None] - P[good][None]) ** 2).sum(-1); lab = lab.copy(); lab[~good] = lab[good][d.argmin(1)]
    return lab
out = {}
for fill in (False, True):
    tag = "noise-to-nearest" if fill else "noise-as-group"
    val = {g: np.mean([ari(r["L"], run(r["P"], *g, fill)) for r in raw]) for g in GRID}
    g = max(val, key=val.get)
    bench = {gg: np.array([ari(b["L"], run(b["P"], *gg, fill)) for b in B]) for gg in GRID}
    best_b = max(bench, key=lambda k: bench[k].mean())
    dflt = bench[(5, "eom")]
    ci = lambda x: [float(x.mean()), *[float(v) for v in np.percentile([np.random.default_rng(s).choice(x, len(x)).mean() for s in range(4000)], [2.5, 97.5])]]
    out[tag] = {"chosen_on_made_up": list(g), "made_up_val_ari": float(val[g]), "bench_chosen": float(bench[g].mean()),
                "bench_default": float(dflt.mean()), "bench_best_setting_cheat": [list(best_b), float(bench[best_b].mean())],
                "learned": float(L.mean()), "learned_minus_chosen": ci(L - bench[g]), "learned_minus_cheat": ci(L - bench[best_b]),
                "learned_better_worse_vs_chosen": [int((L > bench[g] + .01).sum()), int((L < bench[g] - .01).sum())],
                "per_set_chosen": bench[g].tolist()}
    print(tag, json.dumps({k: v for k, v in out[tag].items() if k != "per_set_chosen"}), flush=True)
json.dump(out, open("out/hdb_results.json", "w")); print("HDB DONE")
