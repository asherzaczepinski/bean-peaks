"""Apply PLAN.md's gate to results/simple.json + results/learned.json. Arithmetic only (runs on the Mac).

    ~/Desktop/Learning\\ to\\ Cluster/.venv/bin/python report.py     # -> RESULTS.md
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LTC = os.environ.get("LTC") or os.path.expanduser("~/Desktop/Learning to Cluster")
sys.path.insert(0, os.path.join(LTC, "realtrain"))
from report import boot, v5_per_set  # noqa: E402


def main():
    J = json.load(open(os.path.join(LTC, "realtrain", "data", "problems.json")))
    opts, probs = J["options"], {p["row"]: p for p in J["problems"]}
    S = json.load(open(os.path.join(HERE, "results", "simple.json")))
    Lf = os.path.join(HERE, "results", "learned.json")
    Ld = json.load(open(Lf)) if os.path.exists(Lf) else []
    arms = {"plain DBSCAN": {}, "adaptive rule": {}, "peaks": {}, "peaks + k-means": {}, "oval peaks": {}, "pull peaks": {}, "pull self-tuned": {}, "learned (local only)": {}, "learned (transformer)": {}}
    for r in S:
        for a, k in (("plain DBSCAN", "plain"), ("adaptive rule", "simple"), ("peaks", "peaks"), ("peaks + k-means", "peaks_km"), ("oval peaks", "ovals"), ("pull peaks", "pull"), ("pull self-tuned", "pull_tuned")):
            arms[a][r["row"]] = r[k]
    for r in Ld:
        arms["learned (local only)" if r["arm"] == "local" else "learned (transformer)"][r["row"]] = r["ari"]
    ctrl = np.array([abs(r["hdbscan"] - probs[r["row"]]["S"][opts.index("HDBSCAN")]) for r in S])
    ctrl_ok = ctrl.mean() < 0.02
    rows = {r["row"]: r for r in S}
    real = [w for w in rows if rows[w]["kind"] == "real-whole"]
    syn = [w for w in rows if rows[w]["kind"] == "synthetic"]
    sets = sorted({rows[w]["src"] for w in real})
    v5 = v5_per_set()

    def per_set(vals):
        return np.array([np.mean([vals[w] for w in real if rows[w]["src"] == s and w in vals]) if any(w in vals for w in real if rows[w]["src"] == s) else np.nan for s in sets])

    R = {a: per_set(v) for a, v in arms.items()}
    O = {o: per_set({w: probs[w]["S"][i] for w in real}) for i, o in enumerate(opts)}
    R5 = np.array([v5[s] for s in sets])
    Y = {a: np.array([v.get(w, np.nan) for w in syn]) for a, v in arms.items()}
    YO = {o: np.array([probs[w]["S"][i] for w in syn]) for i, o in enumerate(opts)}

    def cmp(a, b):
        d = a - b
        d = d[~np.isnan(d)]
        return boot(d) if len(d) else (np.nan, np.nan, np.nan)

    T = "learned (transformer)"
    have = not np.all(np.isnan(R[T]))
    g1 = cmp(Y[T], YO["HDBSCAN"]) if have else (np.nan,) * 3
    g2 = cmp(Y[T], Y["adaptive rule"]) if have else (np.nan,) * 3
    g3 = cmp(R[T], O["HDBSCAN"]) if have else (np.nan,) * 3
    G = [g[1] > 0 for g in (g1, g2, g3)]
    L = ["# Learned Radius: development results (leave-family-out, spent data)", "",
         "Plan and gate: PLAN.md (written before the run).", "",
         f"Control: HDBSCAN recomputed on the box vs the stored column: mean abs difference {ctrl.mean():.4f} -> "
         f"{'OK' if ctrl_ok else '**FAILED: do not read the results below**'}.", "",
         f"## Scores (mean ARI; real = {len(sets)} whole sets, one value each; shapes = {len(syn)} synthetic problems)", "",
         "| Method | real | shapes |", "|---|---:|---:|"]
    for a in arms:
        L.append(f"| **{a}** | {np.nanmean(R[a]):.3f} | {np.nanmean(Y[a]):.3f} |" if not np.all(np.isnan(R[a])) else f"| **{a}** | not run | not run |")
    for o in ("HDBSCAN", "UMAP-HDBSCAN", "LEIDEN", "GMM", "SHAPES"):
        L.append(f"| {o} (stored) | {np.nanmean(O[o]):.3f} | {np.nanmean(YO[o]):.3f} |")
    L.append(f"| picker v5 | {R5.mean():.3f} | 0.912 |")
    L += ["", "## Gate", "", "| Gate | difference [95% CI] | passes |", "|---|---:|---|",
          f"| G1 shapes: learned radius > HDBSCAN | {g1[0]:+.3f} [{g1[1]:+.3f}, {g1[2]:+.3f}] | {'yes' if G[0] else 'no'} |",
          f"| G2 shapes: learned radius > adaptive rule | {g2[0]:+.3f} [{g2[1]:+.3f}, {g2[2]:+.3f}] | {'yes' if G[1] else 'no'} |",
          f"| G3 real: learned radius > HDBSCAN | {g3[0]:+.3f} [{g3[1]:+.3f}, {g3[2]:+.3f}] | {'yes' if G[2] else 'no'} |", "",
          f"**Verdict: {'ALL PASS -> fresh pre-registered test (ask Asher)' if all(G) and ctrl_ok else 'not all gates pass'}.**", "",
          "## Other comparisons (reported, not gated)", "", "| Comparison | real [95% CI] | shapes [95% CI] |", "|---|---:|---:|"]
    pairs = [(a, b) for a in arms for b in ("plain DBSCAN", "adaptive rule") if a != b]
    pairs += [(T, "learned (local only)")]
    for a in arms:
        for o in ("HDBSCAN", "UMAP-HDBSCAN", "LEIDEN", "SHAPES"):
            pairs.append((a, o))
    for a, b in pairs:
        ra = cmp(R[a], R[b] if b in R else O[b])
        sa = cmp(Y[a], Y[b] if b in Y else YO[b])
        if not np.isnan(ra[0]):
            L.append(f"| {a} vs {b} | {ra[0]:+.3f} [{ra[1]:+.3f}, {ra[2]:+.3f}] | {sa[0]:+.3f} [{sa[1]:+.3f}, {sa[2]:+.3f}] |")
    Om = np.stack([O[o] for o in opts], 1)
    YOm = np.stack([YO[o] for o in opts], 1)
    L += ["", "## Picker headroom: perfect pick over the 11 options, and with each new method as a 12th", "",
          f"11 options: real {Om.max(1).mean():.3f}, shapes {YOm.max(1).mean():.3f}", ""]
    for a in arms:
        if not np.all(np.isnan(R[a])):
            L.append(f"- + {a}: real {np.nanmax(np.c_[Om, R[a]], 1).mean():.3f}, shapes {np.nanmax(np.c_[YOm, Y[a]], 1).mean():.3f}; "
                     f"best option on {int((R[a] > Om.max(1) + 1e-9).sum())} of {len(sets)} real sets")
    open(os.path.join(HERE, "RESULTS.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
