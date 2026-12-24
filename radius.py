"""Learned Radius: DBSCAN where every point has its own radius (Asher's idea, Dec 23 2026). Plan and gate: PLAN.md.

Rule version (stage 1): radius_i = c * distance to the k-th nearest neighbour. Two points link only if each is
inside the other's radius (d_ij <= min(r_i, r_j)), so a lonely point's big radius cannot grab a dense group. A point
with >= m links is a core point; groups = connected core points, plus the non-core points linked to them; the rest
is noise. Plain DBSCAN is the same with one radius for everyone.

Overlap peaks (stage 1, Asher's second idea): every point's circle covers its neighbours; density = how many circles
cover a point; peaks = points with no denser point inside their own circle; then either follow each point up to its
peak (density peaks), or start k-means from the peaks.

Learned version (stage 2): the SHAPES transformer from Learning to Cluster (ckpt_vbig_control_q2, frozen) reads all
points at once; a small head turns each point's transformer features (+ its local density) into a radius, as a
multiplier on its 7th-neighbour distance. Training targets come from the true labels: big enough to reach its own
group (its longest edge in its group's minimum spanning tree), smaller than the gap to the nearest other group.

Runs on the rented box (no ML runs on the Mac):
    python radius.py simple     # rule versions, settings chosen per leave-family-out fold -> results/simple.json
    python radius.py cache      # transformer features + radius targets of every problem    -> data/h.npy, data/meta.pkl
    python radius.py train      # heads per fold (local-only, transformer), held-out scores  -> results/learned.json
"""

import json
import math
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LTC = os.environ.get("LTC") or ("/root/ltc" if os.path.isdir("/root/ltc") else os.path.expanduser("~/Desktop/Learning to Cluster"))
sys.path.insert(0, os.path.join(LTC, "pieces"))
import pieces as P  # noqa: E402  (Learning to Cluster: problems, folds, picker samples; puts picker4/picker/proto on the path)
from hybrid import ari, spread  # noqa: E402

SMOKE = P.SMOKE
DATA, RES = os.path.join(HERE, "data"), os.path.join(HERE, "results")
KREF = 7                                                    # learned radius = multiplier on the 7th-neighbour distance
LOCAL_K = (3, 5, 7, 10, 15, 20)
ADAPT = [(k, c, m) for k in (3, 5, 7, 10, 15, 20) for c in (0.8, 1.0, 1.2, 1.5, 2.0, 3.0) for m in (1, 2, 3, 5)]
PLAIN = [(k, c, m) for k in (5, 10) for c in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0) for m in (3, 5, 10)]
PEAKS = [(k, c, q) for k in (5, 10, 20) for c in (1.0, 1.5, 2.0, 3.0) for q in (0.0, 0.25, 0.5)]   # q: a peak must beat this share of points
OVALS = [(k, c, q) for k in (10, 20, 30) for c in (1.5, 2.0, 3.0, 4.0) for q in (0.0, 0.25)]       # oval peaks (amendment, PLAN.md)
PULL = [(k, c, p, sh, lam) for k in (20, 30) for c in (1.5, 2.0, 3.0) for p in (2, 8) for sh in (0.0, 1.0) for lam in (1.0, 2.0)]  # pull-shape peaks (amendments 2-3)
FLOOR = 0.2                                                 # a pull shape reaches at least this share of full size
MS = (1, 2, 3)                                              # core rule for the learned radius, chosen per fold
DELTA = 0.05                                                # margin (log units) inside the target window
SUF = "_smoke" if SMOKE else ""


def ncpu():
    return max(2, (os.cpu_count() or 4) - 2)


# ---------------------------------------------------------------- the clustering itself

def dists(xs):
    from scipy.spatial.distance import cdist

    D = cdist(xs, xs)
    return D, np.sort(D, 1)                                 # S[:, k] = distance to the k-th neighbour (S[:, 0] = self)


def link_groups(D, eps, m):
    """eps: one radius per point. Link i-j iff D_ij <= min(eps_i, eps_j); core = >= m links; groups = components of
    the core-core links; a non-core point linked to a core point joins its nearest linked core point; rest = -1."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    A = D <= np.minimum.outer(eps, eps)
    np.fill_diagonal(A, False)
    core = A.sum(1) >= m
    lab = np.full(len(D), -1)
    if core.any():
        ci = np.where(core)[0]
        _, cc = connected_components(csr_matrix(A[np.ix_(ci, ci)]), directed=False)
        lab[ci] = cc
        bor = np.where(~core & A[:, ci].any(1))[0]
        if len(bor):
            lab[bor] = cc[np.where(A[np.ix_(bor, ci)], D[np.ix_(bor, ci)], np.inf).argmin(1)]
    return lab


def peak_groups(D, eps, q, xs=None):
    """Asher's overlap idea: every point has a circle (its radius); a point's density = how many circles cover it.
    A peak = a point whose nearest denser point lies outside its own circle, with density above the q-quantile.
    Readout 'chain' (density peaks): every point follows its nearest denser point up to a peak; one group per peak.
    Readout 'kmeans' (xs given): k-means started from the peaks."""
    n = len(D)
    cov = (D <= eps[None, :]).sum(1).astype(float)          # circle of j covers i if d_ij <= r_j
    higher = (cov[None, :] > cov[:, None]) | ((cov[None, :] == cov[:, None]) & (np.arange(n)[None, :] < np.arange(n)[:, None]))
    Dm = np.where(higher, D, np.inf)
    parent, delta = Dm.argmin(1), Dm.min(1)
    peak = (delta > eps) & (cov >= np.quantile(cov, q))
    peak[np.isinf(delta)] = True                             # the densest point is always a peak
    if xs is not None:
        from sklearn.cluster import KMeans

        c = xs[peak]
        return np.zeros(n, int) if len(c) < 2 else KMeans(len(c), init=c, n_init=1, max_iter=100).fit_predict(xs)
    lab = np.full(n, -1)
    nxt = 0
    for i in np.argsort(-cov, kind="stable"):
        if peak[i] or lab[parent[i]] < 0:
            lab[i], nxt = nxt, nxt + 1
        else:
            lab[i] = lab[parent[i]]
    return lab


def oval_peaks(xs, D, S, k, cq):
    """Asher's ovals (amendment): each point's shape is stretched the way its k neighbours spread (their spread matrix,
    regularised and scaled to volume 1); size = c x k-th-neighbour distance. Density = how many shapes cover a point;
    peak = no denser point inside its own shape; each point climbs to its nearest denser point measured in its own
    shape. cq: list of (c, q); returns one labelling per (c, q)."""
    n, d = xs.shape
    nb = np.argsort(D, 1)[:, :min(k, n - 1) + 1]             # the point itself + its k neighbours
    P_ = xs[nb]                                              # (n, k+1, d)
    Z = P_ - P_.mean(1, keepdims=True)
    C = np.einsum("nkd,nke->nde", Z, Z) / P_.shape[1]
    tr = np.trace(C, axis1=1, axis2=2) / d
    C = C + (0.05 * tr + 1e-12)[:, None, None] * np.eye(d)
    C = C / np.exp(np.linalg.slogdet(C)[1] / d)[:, None, None]
    INV = np.linalg.inv(C)
    diff = xs[:, None, :] - xs[None, :, :]                   # diff[i, j] = x_i - x_j
    Mj = np.einsum("ijd,jde,ije->ij", diff, INV, diff)       # i measured in j's shape
    Mi = np.einsum("ijd,ide,ije->ij", diff, INV, diff)       # j measured in i's shape
    ref = kcol(S, k)
    out = []
    for c, q in cq:
        R2 = (c * ref) ** 2
        cov = (Mj <= R2[None, :]).sum(1).astype(float)
        higher = (cov[None, :] > cov[:, None]) | ((cov[None, :] == cov[:, None]) & (np.arange(n)[None, :] < np.arange(n)[:, None]))
        Dm = np.where(higher, Mi, np.inf)
        parent, delta = Dm.argmin(1), Dm.min(1)
        peak = (delta > R2) & (cov >= np.quantile(cov, q))
        peak[np.isinf(delta)] = True
        lab = np.full(n, -1)
        nxt = 0
        for i in np.argsort(-cov, kind="stable"):
            if peak[i] or lab[parent[i]] < 0:
                lab[i], nxt = nxt, nxt + 1
            else:
                lab[i] = lab[parent[i]]
        out.append(lab)
    return out


def pull_peaks(xs, D, S, k, cfg):
    """Asher's pull shapes (amendment 2): a point's k neighbours pull on it (weight exp(-sh (d/d_k)^2)); the pull
    toward direction v is sum_n w_n max(0, v . u_n)^p; the shape reaches c d_k (FLOOR + (1 - FLOOR) pull / strongest
    pull) in direction v. Density = shapes covering a point; peak = no denser point inside its own shape; climb to the
    nearest denser point measured inside its own shape. Asher's spacing rule (amendment 3): a peak only counts if the
    nearest denser point is more than lam shape-sizes away (lam > 1 devalues centres close to a denser one).
    cfg: list of (c, p, sh, lam); one labelling each (q = 0)."""
    n = len(xs)
    kk = min(k, n - 1)
    nb = np.argsort(D, 1)[:, 1:kk + 1]
    dn = np.take_along_axis(D, nb, 1) + 1e-12                 # (n, k)
    U = (xs[nb] - xs[:, None, :]) / dn[..., None]             # unit directions to the neighbours (n, k, d)
    diff = xs[None, :, :] - xs[:, None, :]                    # diff[j, i] = x_i - x_j
    Dn = D + np.eye(n)
    C = np.einsum("jid,jkd->jik", diff / Dn[..., None], U).astype(np.float32)    # cos(direction j->i, j's neighbour k)
    CU = np.einsum("jmd,jkd->jmk", U, U)                      # cos between j's neighbour directions
    dk = dn[:, -1]
    out = []
    for c, p, sh, lam in cfg:
        W = np.exp(-sh * (dn / dk[:, None]) ** 2).astype(np.float32)               # closer neighbours pull harder
        f = np.einsum("jik,jk->ji", np.maximum(C, 0) ** p, W)
        mx = np.maximum(np.einsum("jmk,jk->jm", np.maximum(CU, 0) ** p, W).max(1), 1e-12)
        reach = c * dk[:, None] * (FLOOR + (1 - FLOOR) * np.minimum(1, f / mx[:, None]))
        Rt = D / reach                                        # Rt[j, i] <= 1: i is inside j's shape
        np.fill_diagonal(Rt, 0)
        cov = (Rt <= 1).sum(0).astype(float)
        higher = (cov[None, :] > cov[:, None]) | ((cov[None, :] == cov[:, None]) & (np.arange(n)[None, :] < np.arange(n)[:, None]))
        Dm = np.where(higher, Rt, np.inf)                     # row i: candidates j measured in i's own shape
        parent, delta = Dm.argmin(1), Dm.min(1)
        peak = (delta > lam) | np.isinf(delta)
        lab = np.full(n, -1)
        nxt = 0
        for i in np.argsort(-cov, kind="stable"):
            if peak[i] or lab[parent[i]] < 0:
                lab[i], nxt = nxt, nxt + 1
            else:
                lab[i] = lab[parent[i]]
        out.append(lab)
    return out


def self_grade(D, lab):
    """Asher's self-grade (no labels): log(gap / tightness) - 0.5 log(groups) - 2 x tiny share. tightness = mean
    distance from a point to the nearest point of its own group; gap = size-weighted mean distance from each group to
    the nearest point of another group; groups under 3% of the points count as tiny."""
    n = len(lab)
    ids, cnt = np.unique(lab[lab >= 0], return_counts=True)
    big = ids[cnt >= max(3, 0.03 * n)]
    inbig = np.isin(lab, big)
    tiny = 1 - inbig.mean()
    if len(big) < 2:
        return -2 * tiny
    same = (lab[:, None] == lab[None, :]) & inbig[:, None] & inbig[None, :]
    np.fill_diagonal(same, False)
    tight = np.where(same, D, np.inf).min(1)[inbig]
    tight = tight[np.isfinite(tight)].mean()
    other = inbig[:, None] & inbig[None, :] & (lab[:, None] != lab[None, :])
    gaps, w = [], []
    for g in big:
        m = lab == g
        gaps.append(np.where(other[m], D[m], np.inf).min())
        w.append(m.sum())
    gap = np.average(gaps, weights=w)
    return float(np.log(gap / (tight + 1e-12)) - 0.5 * np.log(len(big)) - 2 * tiny)


TUNE_STEPS = (("k", 5, 3, 60), ("c", 0.25, 0.5, 5.0), ("p", 1, 1, 12))


def tune_pull(xs, D, S, start=(30, 2.0, 2)):
    """Asher's self-tuning (amendment 4): start from k 30, c 2, p 2; try nudging each setting up and down; keep the
    nudge that raises the self-grade most; repeat until none helps (12 rounds at most). No labels."""
    cur = dict(k=start[0], c=start[1], p=start[2])
    run = lambda o: pull_peaks(xs, D, S, int(o["k"]), [(o["c"], o["p"], 0.0, 1.0)])[0]  # noqa: E731
    lab = run(cur)
    best = self_grade(D, lab)
    for _ in range(12):
        move = None
        for name, step, lo, hi in TUNE_STEPS:
            for sgn in (-1, 1):
                v = min(hi, max(lo, round(cur[name] + sgn * step, 3)))
                if v == cur[name]:
                    continue
                t = dict(cur, **{name: v})
                lb = run(t)
                g = self_grade(D, lb)
                if g > best + 1e-9 and (move is None or g > move[1]):
                    move = (t, g, lb)
        if move is None:
            break
        cur, best, lab = move
    return lab, cur


def kcol(S, k):
    return S[:, min(k, S.shape[1] - 1)]


class Spreader:
    """hybrid.spread (sample labels -> every point by the nearest non-noise sample point), with the neighbour search
    done once per problem instead of once per setting."""

    def __init__(self, x, xs):
        from sklearn.neighbors import NearestNeighbors

        self.x, self.xs = x, xs
        self.idx = NearestNeighbors(n_neighbors=min(30, len(xs))).fit(xs).kneighbors(x, return_distance=False)

    def __call__(self, lab):
        lab = np.asarray(lab)
        keep = lab >= 0
        if not keep.any():
            return np.zeros(len(self.x), int)
        K = keep[self.idx]
        out = lab[self.idx[np.arange(len(self.x)), K.argmax(1)]]
        bad = ~K.any(1)
        if bad.any():
            out[bad] = spread(self.x[bad], self.xs, lab)
        return out


def score_meta(it):
    return {k: it.get(k) for k in ("role", "kind", "fam", "row", "src", "emb", "seed", "set", "j")}


# ---------------------------------------------------------------- stage 1: the rule versions

def job_simple(it):
    try:
        got = P.materialize(it)
        if got is None:
            return None
        x, y, xs, ys = got
        D, S = dists(xs)
        sp = Spreader(x, xs)
        a = [ari(y, sp(link_groups(D, c * kcol(S, k), m))) for k, c, m in ADAPT]
        med = {k: float(np.median(kcol(S, k))) for k in (5, 10)}
        p = [ari(y, sp(link_groups(D, np.full(len(D), c * med[k]), m))) for k, c, m in PLAIN]
        pc = [ari(y, sp(peak_groups(D, c * kcol(S, k), q))) for k, c, q in PEAKS]
        pk = [ari(y, sp(peak_groups(D, c * kcol(S, k), q, xs))) for k, c, q in PEAKS]
        ov = []
        for k in sorted({k for k, _, _ in OVALS}):
            cq = [(c, q) for kk, c, q in OVALS if kk == k]
            ov += [ari(y, sp(lb)) for lb in oval_peaks(xs, D, S, k, cq)]
        pu = []
        for k in sorted({k for k, _, _, _, _ in PULL}):
            pu += [ari(y, sp(lb)) for lb in pull_peaks(xs, D, S, k, [(c, pp, sh, lam) for kk, c, pp, sh, lam in PULL if kk == k])]
        if it["role"] == "score":       # self-tuned pull shapes need no practice data: run on scored problems only
            lt, st = tune_pull(xs, D, S)
            tuned, tuned_set = ari(y, sp(lt)), st
        else:
            tuned, tuned_set = None, None
        out = dict(score_meta(it), adapt=np.array(a, np.float32), plain=np.array(p, np.float32), pull_tuned=tuned, pull_tuned_setting=tuned_set,
                   peaks=np.array(pc, np.float32), peaks_km=np.array(pk, np.float32), ovals=np.array(ov, np.float32),
                   pull=np.array(pu, np.float32))
        if it["role"] == "score":   # control: HDBSCAN recomputed exactly as the picker did must match the stored column
            out["hdbscan"] = ari(y, spread(x, xs, P.pick.hdbscan(xs)))
        return out
    except Exception as e:  # noqa: BLE001
        print("skip", it.get("src", it.get("set")), repr(e)[:160], flush=True)
        return None


def per_fold(res, key, grid):
    """settings chosen on each fold's practice puzzles (families not in the fold), applied to its held-out problems"""
    fo = P.fold_of()
    out = {}
    for fold in range(5):
        tr = [r for r in res if r["role"] == "train" and fo.get(r["fam"], -1) != fold]
        te = [r for r in res if r["role"] == "score" and fo.get(r["fam"], -1) == fold]
        if not tr or not te:
            continue
        b = int(np.mean([r[key] for r in tr], 0).argmax())
        for r in te:
            out[r["row"]] = (fold, grid[b], float(r[key][b]))
    return out


def simple():
    os.makedirs(RES, exist_ok=True)
    its = P.items()
    t0 = time.time()
    with Pool(ncpu()) as pool:
        res = [r for r in pool.imap(job_simple, its, chunksize=4) if r is not None]
    print(f"{len(res)} problems in {time.time() - t0:.0f}s", flush=True)
    A, Pl = per_fold(res, "adapt", ADAPT), per_fold(res, "plain", PLAIN)
    Pc, Pk = per_fold(res, "peaks", PEAKS), per_fold(res, "peaks_km", PEAKS)
    Ov = per_fold(res, "ovals", OVALS)
    Pu = per_fold(res, "pull", PULL)
    out = []
    for r in res:
        if r["role"] != "score" or r["row"] not in A:
            continue
        fa, sa, va = A[r["row"]]
        _, spl, vp = Pl[r["row"]]
        out.append(dict({k: r[k] for k in ("row", "kind", "fam", "src", "emb", "seed")}, fold=fa, simple=va, simple_setting=sa,
                        plain=vp, plain_setting=spl, peaks=Pc[r["row"]][2], peaks_setting=Pc[r["row"]][1],
                        peaks_km=Pk[r["row"]][2], peaks_km_setting=Pk[r["row"]][1], ovals=Ov[r["row"]][2], ovals_setting=Ov[r["row"]][1],
                        pull=Pu[r["row"]][2], pull_setting=Pu[r["row"]][1], pull_tuned=r["pull_tuned"], pull_tuned_setting=r["pull_tuned_setting"], simple_oracle=float(r["adapt"].max()), hdbscan=r["hdbscan"]))
    json.dump(out, open(os.path.join(RES, f"simple{SUF}.json"), "w"))
    rw = [o for o in out if o["kind"] == "real-whole"]
    sy = [o for o in out if o["kind"] == "synthetic"]
    for name, L in (("real-whole", rw), ("synthetic", sy)):
        if L:
            print(f"{name} ({len(L)}): adaptive rule {np.mean([o['simple'] for o in L]):.3f}, plain DBSCAN "
                  f"{np.mean([o['plain'] for o in L]):.3f}, peaks {np.mean([o['peaks'] for o in L]):.3f}, peaks+k-means "
                  f"{np.mean([o['peaks_km'] for o in L]):.3f}, oval peaks {np.mean([o['ovals'] for o in L]):.3f}, pull peaks {np.mean([o['pull'] for o in L]):.3f}, pull self-tuned {np.mean([o['pull_tuned'] for o in L]):.3f}, HDBSCAN {np.mean([o['hdbscan'] for o in L]):.3f}", flush=True)
    print("SIMPLE DONE", flush=True)


# ---------------------------------------------------------------- stage 2: targets, transformer features, heads

def local_feats(S, n):
    L = np.log(np.stack([kcol(S, k) for k in LOCAL_K], 1) + 1e-9)
    return np.concatenate([L - L.mean(0), np.full((len(S), 1), math.log(n) / 7)], 1).astype(np.float32)


def targets(D, S, y):
    """window [lo, hi] for log(radius / 7th-neighbour distance): lo = longest edge at the point in its group's minimum
    spanning tree (needed to keep the group connected), hi = distance to the nearest point of any other group (or,
    for a noise point, to its nearest neighbour). NaN = no bound."""
    from scipy.sparse.csgraph import minimum_spanning_tree

    n = len(y)
    lo, hi = np.full(n, np.nan), np.full(n, np.nan)
    ref = kcol(S, KREF) + 1e-9
    for g in np.unique(y[y >= 0]):
        idx = np.where(y == g)[0]
        if len(idx) > 1:
            T = minimum_spanning_tree(D[np.ix_(idx, idx)]).toarray()
            T = np.maximum(T, T.T)
            lo[idx] = T.max(1)
        other = y != g
        if other.any():
            hi[idx] = D[np.ix_(idx, np.where(other)[0])].min(1)
    nz = np.where(y < 0)[0]
    if len(nz):
        hi[nz] = S[nz, 1]
    return (np.log(lo / ref)).astype(np.float32), (np.log(hi / ref)).astype(np.float32)


def job_meta(it):
    try:
        got = P.materialize(it)
        if got is None:
            return None
        _, _, xs, ys = got
        D, S = dists(xs)
        lo, hi = targets(D, S, ys)
        return dict(score_meta(it), n=len(xs), feat=local_feats(S, len(xs)), lo=lo, hi=hi)
    except Exception as e:  # noqa: BLE001
        print("skip", it.get("src", it.get("set")), repr(e)[:160], flush=True)
        return None


def cache():
    import torch
    from hd import DMAX
    from train_convention import load_conv

    os.makedirs(DATA, exist_ok=True)
    its = P.items()
    t0 = time.time()
    with Pool(ncpu()) as pool:
        meta = pool.map(job_meta, its, chunksize=4)
    keep = [j for j, m in enumerate(meta) if m is not None]
    print(f"targets for {len(keep)} problems ({time.time() - t0:.0f}s)", flush=True)
    m = load_conv(os.path.join(LTC, "proto", P.pick.SHAPES_CK), "cuda").eval()
    H = np.lib.format.open_memmap(os.path.join(DATA, f"h{SUF}.npy"), mode="w+", dtype=np.float16, shape=(len(keep), P.NS, 384))
    out = []
    for slot, j in enumerate(keep):
        _, _, xs, _ = P.materialize(its[j])
        t = np.zeros((1, len(xs), DMAX), np.float32)
        z = (xs - xs.mean(0)) / (xs.std() + 1e-9)          # exactly as the picker feeds SHAPES (picker/pick.py GPU._t)
        t[0, :, :min(DMAX, xs.shape[1])] = z[:, :DMAX]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            h = m.encode(torch.from_numpy(t).cuda(), torch.ones(1, len(xs), device="cuda"))
        H[slot, :len(xs)] = h[0].float().cpu().numpy().astype(np.float16)
        meta[j]["slot"] = slot
        out.append(meta[j])
        if (slot + 1) % 2000 == 0:
            print(f"  features {slot + 1}/{len(keep)} ({time.time() - t0:.0f}s)", flush=True)
    H.flush()
    pickle.dump(out, open(os.path.join(DATA, f"meta{SUF}.pkl"), "wb"))
    lo = np.concatenate([o["lo"] for o in out])
    hi = np.concatenate([o["hi"] for o in out])
    ok = ~np.isnan(lo) & ~np.isnan(hi)
    print(f"points with both bounds: {ok.mean():.2f}; open window (lo < hi): {(lo[ok] < hi[ok]).mean():.2f}; "
          f"median window [{np.median(lo[ok]):+.2f}, {np.median(hi[ok]):+.2f}] (log multiplier on the 7th-neighbour distance)", flush=True)
    print("CACHE DONE", flush=True)


def head_cls():
    import torch.nn as nn

    class Head(nn.Module):
        def __init__(self, use_h, F):
            super().__init__()
            self.use_h = use_h
            self.net = nn.Sequential(nn.Linear((384 if use_h else 0) + F, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 1))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)              # starts at radius = 7th-neighbour distance

        def forward(self, h, f):
            import torch

            z = torch.cat([h, f], -1) if self.use_h else f
            return self.net(z).squeeze(-1)

    return Head


def batch(ms, H, dev, use_h):
    import torch

    n = max(m["n"] for m in ms)
    B, F = len(ms), ms[0]["feat"].shape[1]
    h = np.zeros((B, n, 384), np.float32)
    f = np.zeros((B, n, F), np.float32)
    lo, hi, mask = np.full((B, n), np.nan, np.float32), np.full((B, n), np.nan, np.float32), np.zeros((B, n), bool)
    for b, m in enumerate(ms):
        if use_h:
            h[b, :m["n"]] = H[m["slot"], :m["n"]]
        f[b, :m["n"]], lo[b, :m["n"]], hi[b, :m["n"]], mask[b, :m["n"]] = m["feat"], m["lo"], m["hi"], True
    T = lambda a: torch.from_numpy(a).to(dev)  # noqa: E731
    return T(h), T(f), T(lo), T(hi), T(mask)


def loss_fn(r, lo, hi, mask):
    import torch

    hl, hh = ~torch.isnan(lo) & mask, ~torch.isnan(hi) & mask
    lo0, hi0 = torch.nan_to_num(lo), torch.nan_to_num(hi)
    openw = hl & hh & (lo0 < hi0)
    shut = hl & hh & ~(lo0 < hi0)
    only_lo, only_hi = hl & ~hh, hh & ~hl
    l = (torch.relu(lo0 + DELTA - r) + torch.relu(r - hi0 + DELTA)) * openw
    l = l + 0.3 * (r - (lo0 + hi0) / 2).abs() * shut        # no radius works for this point: aim between the two
    l = l + torch.relu(lo0 + DELTA - r) * only_lo + torch.relu(r - hi0 + DELTA) * only_hi
    return l.sum() / mask.sum()


def job_eval(a):
    """(meta, predicted log multipliers or None for the rule, list of m) -> ARI per m on the full problem"""
    m, r, mlist = a
    it = {k: m[k] for k in ("role", "kind", "fam", "row", "src", "emb", "seed", "set", "j") if m.get(k) is not None}
    got = P.materialize(it)
    x, y, xs, _ = got
    D, S = dists(xs)
    sp = Spreader(x, xs)
    eps = np.exp(np.asarray(r, np.float64)) * kcol(S, KREF)
    labs = [link_groups(D, eps, mm) for mm in mlist]
    return [ari(y, sp(lb)) for lb in labs], [int(len(set(lb[lb >= 0].tolist()))) for lb in labs]


def train():
    import torch

    meta = pickle.load(open(os.path.join(DATA, f"meta{SUF}.pkl"), "rb"))
    H = np.load(os.path.join(DATA, f"h{SUF}.npy"), mmap_mode="r")
    fo = P.fold_of()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    steps = 60 if SMOKE else int(os.environ.get("STEPS", "4000"))
    Head = head_cls()
    out = []
    pool = Pool(ncpu())
    for fold in range(5):
        tr = [m for m in meta if m["role"] == "train" and fo.get(m["fam"], -1) != fold]
        te = [m for m in meta if m["role"] == "score" and fo.get(m["fam"], -1) == fold]
        leak = {m["fam"] for m in tr} & {m["fam"] for m in te}
        print(f"fold {fold}: {len(tr)} practice, {len(te)} scored; shared families (must be none): {sorted(leak)}", flush=True)
        assert not leak
        if not tr or not te:
            continue
        rs = np.random.default_rng([fold, 1])
        pick_tr = [tr[i] for i in rs.choice(len(tr), min(400, len(tr)), replace=False)]   # for choosing m
        for arm, use_h in (("local", False), ("transformer", True)):
            torch.manual_seed(fold)
            net = Head(use_h, tr[0]["feat"].shape[1]).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
            r, t0, ema = np.random.default_rng(fold), time.time(), None
            for s in range(steps):
                for g in opt.param_groups:
                    g["lr"] = 1e-3 * min(1, s / 200) * (0.5 * (1 + math.cos(math.pi * s / steps)) * 0.95 + 0.05)
                h, f, lo, hi, mask = batch([tr[i] for i in r.integers(0, len(tr), 32)], H, dev, use_h)
                loss = loss_fn(net(h, f), lo, hi, mask)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
                if (s + 1) % 1000 == 0:
                    print(f"  fold {fold} {arm} step {s + 1} loss {ema:.4f} ({time.time() - t0:.0f}s)", flush=True)
            net.eval()

            def predict(ms):
                P_ = []
                with torch.no_grad():
                    for m in ms:
                        h, f, _, _, _ = batch([m], H, dev, use_h)
                        P_.append(net(h, f)[0].cpu().numpy())
                return P_

            got = pool.map(job_eval, [(m, p, MS) for m, p in zip(pick_tr, predict(pick_tr))], chunksize=4)
            mi = int(np.mean([g[0] for g in got], 0).argmax())
            got = pool.map(job_eval, [(m, p, [MS[mi]]) for m, p in zip(te, predict(te))], chunksize=4)
            for m, (a, k) in zip(te, got):
                out.append(dict({q: m[q] for q in ("row", "kind", "fam", "src", "emb", "seed")}, fold=fold, arm=arm, m=MS[mi], ari=a[0], groups=k[0]))
            rw = [o for o in out if o["fold"] == fold and o["arm"] == arm and o["kind"] == "real-whole"]
            sy = [o for o in out if o["fold"] == fold and o["arm"] == arm and o["kind"] == "synthetic"]
            print(f"fold {fold} {arm} done (m={MS[mi]}): real-whole {np.mean([o['ari'] for o in rw]) if rw else float('nan'):.3f} ({len(rw)}), "
                  f"synthetic {np.mean([o['ari'] for o in sy]) if sy else float('nan'):.3f} ({len(sy)})", flush=True)
        os.makedirs(RES, exist_ok=True)
        json.dump(out, open(os.path.join(RES, f"learned{SUF}.json"), "w"))
    print("TRAIN DONE", flush=True)


if __name__ == "__main__":
    {"simple": simple, "cache": cache, "train": train}[sys.argv[1]]()
