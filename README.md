# Bean Peaks

Clustering 2-D points with **bean-shaped density peaks**, and **Equilibrium**: a way to use them without choosing a size.

*Asher Zaczepinski, December 2026. Built with the help of Claude (Anthropic).*

## What it is

**Bean peaks.** Every point fits an oval to its 30 nearest neighbours: long along the way they spread, short across,
slightly bent if they curve (a "bean"). A point's density is how many beans cover it. Each point climbs to the nearest
denser point inside its own bean; points with nothing denser nearby are peaks, and every peak is one group. It handles
stretched and curved groups well, but one setting decides everything: the **size** of the beans.

**Equilibrium.** Instead of picking a size, run bean peaks at all 40 sizes (0.2 to 8), keep the sizes before
everything melts into one group, and for every pair of neighbouring points take the share of those sizes in which
they were in the same group. Pairs together more often than not are linked; the linked pieces are the groups.
Then **density cuts**: each group is laid out along its bean and smoothed into a density profile; if the second
derivative finds a valley deeper than 30% and than two standard deviations of chance wobble, the group is two hills
and is cut there.

The averaging step is evidence accumulation clustering (Fred & Jain, 2005) applied over the size; the paper says so.

## Results (mean adjusted Rand index; methods not told the number of groups)

| Method | Main 24 sets | Fresh 21 sets | All 45 |
|---|---|---|---|
| **Equilibrium + density cuts** | **0.761** | **0.599** | **0.686** |
| k-means (silhouette K) | 0.634 | 0.599 | 0.618 |
| Ward (silhouette K) | 0.640 | 0.565 | 0.605 |
| Mean shift | 0.585 | 0.560 | 0.573 |
| Gaussian mixture (BIC K) | 0.637 | 0.399 | 0.526 |
| Spectral (eigengap K) | 0.505 | 0.274 | 0.398 |
| DBSCAN | 0.447 | 0.286 | 0.372 |

The main 24 were used while designing the method; the fresh 21 were not. On the fresh sets it ties k-means; its
clearest weakness is two heavily overlapping round groups. Bootstrap intervals and per-set numbers are in the paper.

## Try it

- Open `beansite/index.html` in a browser (works offline), or run `bash beansite/serve.sh` and open
  <http://localhost:4320/#equilibrium>. Size experimenter → **Equilibrium (every size)** → **Watch it decide** replays
  every size with each group's bean outline and the pick building up.
- Other tabs: the step-by-step bean peaks walkthrough, bean + oval, and the Bean blobs experiments.

## Papers

- `paper/equilibrium.pdf` — *No Size to Choose: Averaging Bean-Shaped Density Peaks over Every Size, with
  Density-Valley Cuts* (source `paper/equilibrium.tex`).
- `paper/learning-when-to-combine.pdf` — the earlier study (transformers that choose bean-peak settings).

## Reproduce the numbers

```
node merge/eval_main24.js    # Equilibrium on the main 24 sets, bootstrap vs each method
node merge/eval_fresh.js     # the 21 fresh sets
node merge/eval_all45.js     # all 45 together
```

Node 18+; no packages needed. Methods live in `settings/study.js` (`equilibriumLabels`, `densitySplit`,
`makeSweeper`, ...) and `merge/play.js` (bean peaks and the comparison methods).

## Data

`merge/bench.json` and `merge/data/fresh/fresh.json` hold the prepared datasets (scaled to [0.05, 0.95],
subsampled to 260 points). The points come from the public clustering benchmark collection by M. Gagolewski et al.
(<https://github.com/gagolews/clustering-data-v1>), which gathers the FCPS, SIPU, Graves and WUT sets; see that
collection for the original sources and licences.

`NOTES.md` is the original working note for the project.
