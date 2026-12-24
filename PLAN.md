# Learned Radius: plan and gate (Dec 23 2026, written before any run)

Asher's ideas (Dec 23): (1) DBSCAN where the radius changes with where you are: sparse places that still have points
get a bigger radius; (2) a transformer that looks at the points and sets the radii; (3) overlap peaks: every point
gets a circle sized by its local crowding, find the spots where many circles overlap, and build groups from those
spots (follow-the-denser-neighbour, or k-means started there).

## Methods (radius.py)
- **plain**: DBSCAN, one radius = c x median k-th-neighbour distance, core = >= m links.
- **adaptive rule**: radius_i = c x distance to the k-th neighbour; link only if each point is inside the other's
  circle; core = >= m links. Grid k {3,5,7,10,15,20} x c {0.8..3} x m {1,2,3,5}.
- **peaks** / **peaks + k-means**: circles as the adaptive rule; density = number of circles covering a point; peak =
  no denser point inside its own circle and density above the q-quantile (q in {0, .25, .5}).
- **learned radius (judged arm: transformer)**: frozen SHAPES transformer (ckpt_vbig_control_q2) features + local
  density -> a small head -> log multiplier on the 7th-neighbour distance; trained per point toward the window [longest
  own-group spanning-tree edge, gap to the nearest other group]; core rule m in {1,2,3} chosen on practice puzzles.
  Ablation arm **local**: same head without the transformer features (only local density).
- Every grid setting / m is chosen per fold on that fold's practice puzzles only (families never in the fold).

## Data and protocol (all from Learning to Cluster, unchanged)
Practice: 30 puzzles from each of the 240 spent real sets + 1,500 synthetic (pieces.py items). Scored: the picker's
exact problems (800-point samples, 3 seeds, labels spread by 1-NN, ARI on all points): 106 whole real sets (318
problems) and 1,887 synthetic shape problems, on v4/v5's leave-family-out folds. Control: HDBSCAN recomputed on the
box must match the stored column (mean abs difference < 0.02), or nothing below is read.

## Gate (paired bootstrap, 4000, seed 0; real = one value per set, synthetic = per problem)
- **G1** shapes: learned radius (transformer) > HDBSCAN alone (CI above 0).
- **G2** shapes: learned radius (transformer) > adaptive rule (CI above 0): the transformer adds something.
- **G3** real: learned radius (transformer) > HDBSCAN alone (CI above 0).
Reported, not gated: every arm vs plain DBSCAN, UMAP-HDBSCAN, Leiden, GMM, SHAPES and picker v5; transformer vs local
arm; the perfect pick with the best new arm added as a 12th option vs the 11 (does it add headroom for the picker).
These are development results on spent data. G1-G3 all pass -> a fresh pre-registered test (Asher approves cost).
Honest prior: likely G1/G2 on shapes; G3 unlikely (density methods are weak on 16-D embeddings: HDBSCAN 0.208).

## Cost
One box (GPU for the transformer features, 30+ CPU cores for the grids): ~1.5 h at ~$0.20-0.40/h, about $0.30-0.60.

## Amendment (Dec 23 ~12:25, before the box started and before any result): oval peaks
Asher: make each point's shape an oval stretched the way its neighbours spread. Added arm **oval peaks**: shape =
the spread matrix of the point and its k neighbours (regularised, scaled to volume 1), size = c x k-th-neighbour
distance; density = shapes covering a point; peak / climbing measured in the point's own oval. Grid k {10,20,30} x
c {1.5,2,3,4} x q {0,.25}, chosen per fold like the others. Reported like the other rule arms; not gated (the gate
above stays as written). In the browser playground on the six made-up 2-D sets it beat circles (0.773 vs 0.632, both
tuned on those same sets, so only a hint).

## Amendments 2-3 (Dec 23 ~12:30, before any result; the first box never started)
Asher: shapes need not be ovals, "a shape that represents where it is being pulled and at what strength"; and
"devalue closer-together density centres". Added arm **pull peaks**: each of a point's k neighbours pulls toward
itself (weight exp(-sh (d/d_k)^2)); pull toward direction v = sum w max(0, v.u)^p; the shape reaches
c d_k (0.2 + 0.8 pull/strongest pull) in direction v; peaks/climbing as the oval arm, and a peak only counts if its
nearest denser point is more than lam shape-sizes away (lam 1 or 2). Grid k {20,30} x c {1.5,2,3} x p {2,8} x
sh {0,1} x lam {1,2}, chosen per fold. Reported, not gated. Playground hint (six made-up 2-D sets, tuned on them):
pull shapes 0.795 vs ovals 0.773 vs circles 0.632.

## Amendment 4 (Dec 23 ~14:20, before any result; no box has run yet)
Asher: the method should grade itself (size, distance between points, closeness between clusters, fewer clusters
better) and adjust its settings to the data. Added arm **pull self-tuned**: self-grade = log(gap / tightness) -
0.5 log(groups) - 2 x share in groups under 3% (tightness = mean distance to the nearest point of the own group; gap
= size-weighted distance from each group to the nearest other group); start from k 30, c 2, p 2 and keep any
one-step nudge that raises the grade, until none does. Uses no labels and no practice data (run on each scored
problem). Reported, not gated. Playground hint (12 fresh made-up 2-D sets, grade weights fixed before the test):
pull self-tuned 0.853 vs pull fixed 0.762. Aura (Asher, Dec 23) is dropped and is not a method here.
