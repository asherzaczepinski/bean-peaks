# Learned combine for bean pieces: result (Dec 23, 2026)

Box: RTX 4060 Ti, Quebec, $0.135/hr, about 23 min (job itself: data 5 min, training 14 min). Instance deleted (verified).

Setup: bean-shape peaks (k 30, bend 1) at small sizes (0.3 to 1.0) cut each true group into pieces. 10,000 made-up
2-D sets (blobs, rings, arcs, curves, bars, patches, spirals, many-small-blob sets, some noise) -> 50,160 piece
records. Inputs are bean/blob features only. Selection (size, combine rule, threshold) used held-out made-up sets.
Test = the 56 classic 2-D benchmarks (260-point samples), used once.

| method (56 benchmarks, mean ARI) | score |
|---|---:|
| **transformer combine** (2 seeds, chose size 0.3, average-linkage rule) | **0.645** |
| deep network, same depth, no attention (2 seeds, chose size 0.45) | 0.545 |
| Asher first settle (best bean-only baseline) | 0.413 |
| bean tuned by self-grade | 0.389 |
| Asher method + self-grade combine | 0.349 |
| plain bean peaks (page defaults) | 0.334 |
| ceiling: perfect combine of the size-0.3 pieces | 0.927 |

- transformer - best bean baseline: +0.232, 95% bootstrap [+0.155, +0.313] -> **WIN** (rule written before the run)
- transformer - deep network: +0.100 [+0.040, +0.166] -> seeing all the pieces at once helps
- transformer beats first settle on 45 of 56 sets and loses on 11 (spiral, mk1, trajectories, stripes, flame, labirynth, twosplashes, ...)

Caveats: compared only with bean methods, not yet with HDBSCAN, spectral and the rest on the same 260-point samples.
The made-up generator was written by someone who had seen the benchmark pictures. Synthetic val pair accuracy:
transformer 0.907, deep net 0.880.

Page: the seed-0 model (benchmark 0.626) is in Cluster Lab as "Bean peaks + learned combine"; check_port.js confirms
the page's JavaScript gives identical answers (max diff 0.0000).

## Against every playground method (compare.js, same 56 sets, same 260-point samples)

| method | mean ARI |
|---|---:|
| **learned combine** | **0.645** |
| spectral, given true K | 0.607 |
| GMM, given true K | 0.557 |
| Ward, given true K | 0.534 |
| adaptive DBSCAN (best method that picks its own K) | 0.518 |
| GMM, BIC picks K | 0.506 |
| Ward / k-means, silhouette picks K | 0.490 / 0.478 |
| mean shift, spectral (eigengap K), Louvain, DBSCAN | 0.42 / 0.39 / 0.38 / 0.38 |

learned - adaptive DBSCAN +0.127 [+0.018, +0.232]; - GMM BIC +0.138 [+0.068, +0.211]; - spectral given true K
+0.037 [-0.034, +0.108] (tie). Not yet tested against HDBSCAN (not in the playground). These are the playground's
simple browser versions, with fixed defaults (DBSCAN, mean shift) and no per-set tuning.

## Against HDBSCAN (scikit-learn 1.10, run on the Mac at Asher's request; hdbscan_eval.py)

Setting chosen on the 400 held-out made-up sets: min_cluster_size 8, eom (same protocol as the learned combine).

| HDBSCAN version (56 benchmarks) | mean ARI | learned − HDBSCAN |
|---|---:|---|
| as is (noise = one group) | 0.524 | +0.121 [+0.050, +0.194] win (better on 34, worse on 18) |
| noise points given to the nearest group | 0.595 | +0.050 [−0.019, +0.124] tie (better on 28, worse on 22) |
| best setting picked on the benchmarks (unfair), noise filled | 0.602 | +0.043 [−0.025, +0.113] tie |
| defaults (5, eom), noise as group / filled | 0.509 / 0.569 | |

Verdict: clearly beats HDBSCAN as it ships; ties HDBSCAN's strongest version (noise filled in, even with a
cherry-picked setting). Ahead on average, not proven ahead.
