"""Figures for the paper (matplotlib; HDBSCAN via scikit-learn for the comparison panels)."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score as ari
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": .5})
S = {s["name"]: s for s in json.load(open("figdata.json"))}
PAL = S["Two rings (made up)"]["pal"]
def col(L): return [PAL[v % len(PAL)] if v >= 0 else "#9ca3af" for v in L]
def panel(ax, s, L, blob=None, title=""):
    P = np.array(s["P"])
    if blob is not None: ax.imshow(np.array(blob, np.uint8).reshape(150, 150, 4), extent=[0, 1, 1, 0], interpolation="bilinear")
    ax.scatter(P[:, 0], P[:, 1], s=2.2, c=col(L), linewidths=0)
    ax.set_xlim(0, 1); ax.set_ylim(1, 0); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal"); ax.set_title(title, fontsize=7.5, pad=3)
def hdb(s):
    P = np.array(s["P"]); lab = HDBSCAN(min_cluster_size=8).fit_predict(P)
    if (lab >= 0).any() and (lab < 0).any():
        g = lab >= 0; d = ((P[~g][:, None] - P[g][None]) ** 2).sum(-1); lab[~g] = lab[g][d.argmin(1)]
    return lab
# Fig 1: the pipeline on two rings
s = S["Two rings (made up)"]; f, ax = plt.subplots(1, 4, figsize=(6.8, 1.9))
panel(ax[0], s, s["L"], title="(a) true groups")
panel(ax[1], s, s["plain"], s["blobPlain"], f"(b) bean peaks, size 1.5: ARI {s['ari']['plain']:.2f}")
panel(ax[2], s, s["pieces"], s["blobPieces"], f"(c) size 0.3: {s['info']['pieces']} pieces")
panel(ax[3], s, s["learned"], s["blobLearned"], f"(d) learned combine: ARI {s['ari']['learned']:.2f}")
f.tight_layout(pad=.3); f.savefig("fig_pipeline.pdf"); plt.close(f)
# Fig 2: benchmarks, plain vs HDBSCAN vs learned
names = ["fcps/target", "graves/ring_noisy", "sipu/a1", "sipu/compound", "wut/smile", "sipu/r15"]
f, ax = plt.subplots(len(names), 4, figsize=(6.0, 1.5 * len(names)))
for r, n in enumerate(names):
    s = S[n]; h = hdb(s)
    panel(ax[r, 0], s, s["L"], title=f"{n}: true" if r == 0 else n)
    panel(ax[r, 1], s, s["plain"], s["blobPlain"], f"bean peaks {s['ari']['plain']:.2f}")
    panel(ax[r, 2], s, h, None, f"HDBSCAN* {ari(s['L'], h):.2f}")
    panel(ax[r, 3], s, s["learned"], s["blobLearned"], f"learned combine {s['ari']['learned']:.2f}")
ax[0, 0].set_title("fcps/target: true", fontsize=7.5)
f.tight_layout(pad=.3); f.savefig("fig_bench.pdf"); plt.close(f)
# Fig 3: failures
names = ["graves/zigzag", "sipu/spiral", "wut/stripes", "wut/mk1"]
f, ax = plt.subplots(2, 4, figsize=(6.8, 3.4))
for c, n in enumerate(names):
    s = S[n]; panel(ax[0, c], s, s["L"], title=f"{n}: true"); panel(ax[1, c], s, s["learned"], s["blobLearned"], f"learned {s['ari']['learned']:.2f}")
f.tight_layout(pad=.3); f.savefig("fig_fail.pdf"); plt.close(f)
# Fig 4: mean ARI of every method with bootstrap 95% intervals
R = json.load(open("../merge/out/results.json")); C = json.load(open("../merge/out/compare.json")); H = json.load(open("../merge/out/hdb_results.json"))
rows = {"Learned combine (ours)": C["learned"], "HDBSCAN, noise filled": H["noise-to-nearest"]["per_set_chosen"], "HDBSCAN": H["noise-as-group"]["per_set_chosen"]}
for k, v in C["per"].items(): rows[k] = v
rows.update({"Bean peaks, first settle": R["base"]["settle"], "Bean peaks, self-tuned": R["base"]["tuned"], "Bean peaks": R["base"]["plain"]})
dn = np.mean([R["models"][k]["bench"] for k in R["models"] if k.startswith("deep")], 0); rows["Deep net, no attention (ours)"] = dn.tolist()
items = sorted(rows.items(), key=lambda kv: np.mean(kv[1]))
f, ax = plt.subplots(figsize=(5.2, 4.4))
for i, (k, v) in enumerate(items):
    v = np.array(v); bs = [np.random.default_rng(j).choice(v, len(v)).mean() for j in range(2000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
    c = "#0f766e" if "ours" in k else ("#b45309" if "true K" in k else "#64748b")
    ax.barh(i, v.mean(), color=c, height=.7); ax.plot([lo, hi], [i, i], color="black", lw=.7)
ax.axvline(np.mean(R["models"]["transformer_s0"]["oracle_at_size"]), color="#0f766e", ls=":", lw=.8)
ax.text(np.mean(R["models"]["transformer_s0"]["oracle_at_size"]) - .01, 1, "perfect combine\nof the pieces", ha="right", va="center", fontsize=6.5, color="#0f766e")
ax.set_yticks(range(len(items))); ax.set_yticklabels([k for k, _ in items], fontsize=6.8); ax.set_xlabel("mean ARI on 56 benchmarks (95% bootstrap interval)")
ax.set_xlim(0, 1); ax.spines[["top", "right"]].set_visible(False)
f.savefig("fig_bars.pdf", bbox_inches="tight"); plt.close(f)
print("figures ok")
