"""Learned combine for bean pieces (runs on the box).

Bean-shape peaks at a small size cut each true group into pieces. A small transformer reads every piece (its bean
and blob features) together, with each nearby pair's blob features as an attention bias, and says for each nearby
pair whether the two pieces belong to the same true group. Pieces are then combined.

  python train.py data/synth_*.jsonl --bench data/bench.json --out out/

Selection (piece size, combine rule, threshold) uses held-out MADE-UP sets only. The 56 classic benchmarks are the
test and are touched once, at the end. Rule written before the run: the learned combine wins if its mean benchmark
ARI beats the best bean baseline (plain, tuned, Asher combine, first settle) with a paired-bootstrap 95% interval
above 0.
"""
import argparse, glob, json, math, os, random, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+"); ap.add_argument("--bench", required=True); ap.add_argument("--out", default="out")
ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--d", type=int, default=64); ap.add_argument("--layers", type=int, default=3)
ap.add_argument("--seeds", type=int, default=2); ap.add_argument("--smoke", action="store_true")
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
LOG = open(f"{A.out}/train_log.txt", "a")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

def ari(a, b):
    a = np.asarray(a); b = np.asarray(b); n = len(a)
    if n < 2: return 0.0
    _, ai = np.unique(a, return_inverse=True); _, bi = np.unique(b, return_inverse=True)
    M = np.zeros((ai.max() + 1, bi.max() + 1)); np.add.at(M, (ai, bi), 1)
    c2 = lambda x: x * (x - 1) / 2
    s, sa, sb = c2(M).sum(), c2(M.sum(1)).sum(), c2(M.sum(0)).sum()
    e = sa * sb / c2(n); mx = (sa + sb) / 2
    return 0.0 if mx == e else float((s - e) / (mx - e))

def load(r):
    tok = np.array(r["tok"], np.float32); pr = np.array(r["pairs"], np.float32).reshape(-1, 2 + 15 if not r["pairs"] else len(r["pairs"][0]))
    return {"name": r["name"], "c": r["c"], "tok": tok, "pi": pr[:, :2].astype(np.int64), "pf": pr[:, 2:], "y": np.array(r["y"], np.float32),
            "piece": np.array(r["piece"]), "L": np.array(r["L"]), "oracle": r["oracle"], "T": r["T"]}

t0 = time.time(); recs = []
for f in sorted(sum([glob.glob(x) for x in A.files], [])):
    for line in open(f):
        recs.append(load(json.loads(line)))
        if A.smoke and len(recs) >= 300: break
recs = [r for r in recs if len(r["y"]) > 0]
sid = lambda r: int(r["name"][1:])
val = [r for r in recs if sid(r) % 10 == 0]; tr = [r for r in recs if sid(r) % 10 != 0]
B = json.load(open(A.bench)); bench = [[load(x) for x in b["recs"]] for b in B]
log(f"loaded {len(tr)} train / {len(val)} val records, {len(B)} benchmark sets, {time.time()-t0:.0f}s")
FT, FP = tr[0]["tok"].shape[1], tr[0]["pf"].shape[1]
allt = np.concatenate([r["tok"] for r in tr]); allp = np.concatenate([r["pf"] for r in tr])
NORM = {"tm": allt.mean(0), "ts": allt.std(0) + 1e-6, "pm": allp.mean(0), "ps": allp.std(0) + 1e-6}

class Net(nn.Module):
    # plain pieces written out by hand (no nn.Transformer) so the page can run the same maths in JavaScript
    def __init__(s, d, H, nl, ctx):
        super().__init__(); s.d, s.H, s.ctx = d, H, ctx
        s.emb = nn.Linear(FT, d); s.pb = nn.Linear(FP, H); s.far = nn.Parameter(torch.zeros(H))
        s.blocks = nn.ModuleList([nn.ModuleDict({"ln1": nn.LayerNorm(d), "qkv": nn.Linear(d, 3 * d), "o": nn.Linear(d, d),
                                                 "ln2": nn.LayerNorm(d), "f1": nn.Linear(d, 2 * d), "f2": nn.Linear(2 * d, d)}) for _ in range(nl)])
        s.lnf = nn.LayerNorm(d)
        s.head = nn.Sequential(nn.Linear(3 * d + FP, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, tok, mask, pi, pf, pb_idx):
        # tok [b,T,FT] mask [b,T]; pi [P,2] piece ids within the batch's set; pf [P,FP]; pb_idx [P] which set
        b, T, _ = tok.shape; h = s.emb(tok)
        if not s.ctx:   # plain deep network: the same stacked layers, each piece on its own (no attention)
            for blk in s.blocks: h = h + blk["f2"](Fn.relu(blk["f1"](blk["ln2"](h))))
        else:
            bias = s.far.view(1, s.H, 1, 1).expand(b, s.H, T, T).clone()
            pbv = s.pb(pf)                                            # [P,H]
            bias[pb_idx, :, pi[:, 0], pi[:, 1]] = pbv; bias[pb_idx, :, pi[:, 1], pi[:, 0]] = pbv
            bias = bias.masked_fill(~mask[:, None, None, :], -1e9)
            dh = s.d // s.H
            for blk in s.blocks:
                x = blk["ln1"](h); q, k, v = blk["qkv"](x).split(s.d, -1)
                q, k, v = [z.view(b, T, s.H, dh).transpose(1, 2) for z in (q, k, v)]
                att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(dh) + bias, -1)
                h = h + blk["o"]((att @ v).transpose(1, 2).reshape(b, T, s.d))
                h = h + blk["f2"](Fn.relu(blk["f1"](blk["ln2"](h))))
        h = s.lnf(h); hi, hj = h[pb_idx, pi[:, 0]], h[pb_idx, pi[:, 1]]
        return s.head(torch.cat([hi + hj, hi * hj, (hi - hj).abs(), pf], -1)).squeeze(-1)

def batch(rs):
    T = max(r["T"] for r in rs); b = len(rs)
    tok = np.zeros((b, T, FT), np.float32); mask = np.zeros((b, T), bool)
    for i, r in enumerate(rs): tok[i, :r["T"]] = (r["tok"] - NORM["tm"]) / NORM["ts"]; mask[i, :r["T"]] = True
    pi = np.concatenate([r["pi"] for r in rs]); pf = np.concatenate([(r["pf"] - NORM["pm"]) / NORM["ps"] for r in rs])
    idx = np.concatenate([np.full(len(r["y"]), i) for i, r in enumerate(rs)]); y = np.concatenate([r["y"] for r in rs])
    T_ = lambda x, dt=None: torch.tensor(x, device=dev) if dt is None else torch.tensor(x, device=dev, dtype=dt)
    return T_(tok), T_(mask), T_(pi), T_(pf), T_(idx), T_(y)

def predict(net, rs):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(rs), 64):
            ch = rs[i:i + 64]; tok, mask, pi, pf, idx, _ = batch(ch); p = torch.sigmoid(net(tok, mask, pi, pf, idx)).cpu().numpy()
            k = 0
            for r in ch: out.append(p[k:k + len(r["y"])]); k += len(r["y"])
    return out

def merge(T, pi, prob, thr, how):
    par = list(range(T))
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    if how == "uf":
        for (t, u), p in zip(pi, prob):
            if p > thr: par[find(t)] = find(u)
        return [find(x) for x in range(T)]
    E = {}
    for (t, u), p in zip(pi, prob): E[(min(t, u), max(t, u))] = [float(p), 1]
    while True:
        best, bv = None, thr
        for key, v in E.items():
            m = v[0] / v[1]
            if m > bv: bv, best = m, key
        if best is None: break
        a, b = best; par[b] = a; N = {}
        for (x, y), v in E.items():
            x = a if x == b else x; y = a if y == b else y
            if x == y: continue
            k2 = (min(x, y), max(x, y)); o = N.get(k2); N[k2] = [o[0] + v[0], o[1] + v[1]] if o else list(v)
        E = N
    return [find(x) for x in range(T)]

def score(r, prob, thr, how):
    g = merge(r["T"], r["pi"], prob, thr, how); return ari(r["L"], np.array(g)[r["piece"]])

def train(ctx, seed):
    torch.manual_seed(seed); random.seed(seed)
    net = Net(A.d, 4, A.layers, ctx).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    steps = A.epochs * math.ceil(len(tr) / 32); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    order = sorted(range(len(tr)), key=lambda i: tr[i]["T"])   # similar sizes together = less padding
    for ep in range(A.epochs):
        net.train(); chunks = [order[i:i + 32] for i in range(0, len(order), 32)]; random.shuffle(chunks); tot = 0
        for ch in chunks:
            tok, mask, pi, pf, idx, y = batch([tr[i] for i in ch])
            loss = Fn.binary_cross_entropy_with_logits(net(tok, mask, pi, pf, idx), y)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); tot += loss.item()
        pv = predict(net, val); acc = np.mean(np.concatenate([(p > .5) == (r["y"] > .5) for p, r in zip(pv, val)]))
        log(f"{'transformer' if ctx else 'deep-net'} seed {seed} epoch {ep+1}: loss {tot/len(chunks):.4f} val pair accuracy {acc:.4f}")
    return net

SIZES = sorted({r["c"] for r in val}); RULES = [(h, t) for h in ("uf", "avg") for t in (.3, .4, .5, .6, .7)]
SEL = [i for i, r in enumerate(val) if sid(r) < 4000]   # 400 held-out made-up sets for choosing (keeps it quick)
def choose(pv):
    # pick piece size + combine rule + threshold on the held-out MADE-UP sets
    best = None
    for c in SIZES:
        idx = [i for i in SEL if val[i]["c"] == c]
        for h, t in RULES:
            m = np.mean([score(val[i], pv[i], t, h) for i in idx])
            if best is None or m > best[0]: best = (m, c, h, t)
    return best

res = {"bench_names": [b["name"] for b in B], "base": {k: [b["base"][k] for b in B] for k in B[0]["base"]}, "models": {}}
ci = lambda d: [float(np.mean(d)), *[float(x) for x in np.percentile([np.mean(np.random.default_rng(s).choice(d, len(d))) for s in range(4000)], [2.5, 97.5])]]
nets = {}
for ctx in (True, False):
    for seed in range(A.seeds):
        name = f"{'transformer' if ctx else 'deep-net'}_s{seed}"; net = train(ctx, seed)
        pv = predict(net, val); m, c, h, t = choose(pv)
        si = SIZES.index(c); brs = [b[si] for b in bench]; pb = predict(net, brs)
        sc = [score(r, p, t, h) for r, p in zip(brs, pb)]
        res["models"][name] = {"val_ari": m, "size": c, "rule": h, "thr": t, "bench": sc, "bench_mean": float(np.mean(sc)),
                               "oracle_at_size": [r["oracle"] for r in brs], "pieces_at_size": [ari(r["L"], r["piece"]) for r in brs]}
        log(f"{name}: chose size {c} rule {h} thr {t} (made-up val ARI {m:.3f}) -> BENCHMARK mean ARI {np.mean(sc):.3f} (oracle at that size {np.mean([r['oracle'] for r in brs]):.3f})")
        nets[name] = net
        if A.smoke: break
    if A.smoke: break

# compare (each model's seeds averaged per set)
def avg(prefix):
    ks = [k for k in res["models"] if k.startswith(prefix)]; return np.mean([res["models"][k]["bench"] for k in ks], 0) if ks else None
T_ = avg("transformer"); N_ = avg("deep-net"); bases = {k: np.array(v) for k, v in res["base"].items()}
bestb = max(bases, key=lambda k: bases[k].mean())
summ = {"transformer": float(T_.mean()), **{k: float(v.mean()) for k, v in bases.items()}, "best_bean_baseline": bestb,
        "transformer_minus_best": ci(T_ - bases[bestb]), "transformer_minus_plain": ci(T_ - bases["plain"])}
if N_ is not None: summ["deep_net"] = float(N_.mean()); summ["transformer_minus_deep_net"] = ci(T_ - N_)
summ["verdict"] = "WIN" if summ["transformer_minus_best"][1] > 0 else "NO WIN"
res["summary"] = summ; log("SUMMARY " + json.dumps(summ))
json.dump(res, open(f"{A.out}/results.json", "w"))

# export the first transformer for the page: weights + normalisation + chosen size/rule/threshold
k0 = [k for k in nets if k.startswith("transformer")][0]; m0 = res["models"][k0]
W = {k: v.detach().cpu().numpy().round(5).tolist() for k, v in nets[k0].state_dict().items()}
json.dump({"d": A.d, "H": 4, "layers": A.layers, "FT": FT, "FP": FP, "norm": {k: v.round(5).tolist() for k, v in NORM.items()},
           "size": m0["size"], "rule": m0["rule"], "thr": m0["thr"], "W": W}, open(f"{A.out}/combine_weights.json", "w"))
log("MERGE DONE")
