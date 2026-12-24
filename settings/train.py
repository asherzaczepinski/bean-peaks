"""Settings finder for bean peaks (runs on the box).

A small transformer reads every point of a dataset (12 numbers each: where it sits, how far its neighbours are, how
stretched its neighbourhood is) and predicts, for each of the 420 bean-peaks settings in GRID (study.js), the score
(ARI) that setting would get. The page then runs bean peaks with the setting it predicts best.

  python train.py "data/synth_*.jsonl" --bench data/bench.json --out out/

Made-up sets only for training; sets with seed % 10 == 0 are held out and choose between the models (seed, plain or
averaged over rotations). The 24 ordinary-clustering benchmarks are the test and are looked at once, at the end.
Rule written before the run: the finder wins if its mean benchmark ARI beats BOTH Asher's default setting and the
single best fixed setting (best average on the training sets), with paired-bootstrap 95% intervals above 0.
A deep net of the same size without attention (each point on its own, then pooled) is trained the same way, to see
whether looking at the points together matters.
"""
import argparse, base64, glob, json, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+"); ap.add_argument("--bench", required=True); ap.add_argument("--out", default="out")
ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--d", type=int, default=64); ap.add_argument("--layers", type=int, default=3)
ap.add_argument("--seeds", type=int, default=2); ap.add_argument("--smoke", action="store_true")
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
LOG = open(f"{A.out}/train_log.txt", "a")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

def load(r):
    return {"name": r["name"], "x": np.array(r["feat"], np.float32), "y": np.array(r["aris"], np.float32),
            "sg": r.get("sgpick"), "tuned": r.get("tuned"), "k": r["k"]}

t0 = time.time(); recs = []
for f in sorted(sum([glob.glob(x) for x in A.files], [])):
    for line in open(f):
        recs.append(load(json.loads(line)))
        if A.smoke and len(recs) >= 400: break
sid = lambda r: int(r["name"][1:])
val = [r for r in recs if sid(r) % 10 == 0]; tr = [r for r in recs if sid(r) % 10 != 0]
bench = [load(b) for b in json.load(open(A.bench))]
G, NF = len(tr[0]["y"]), tr[0]["x"].shape[1]
log(f"loaded {len(tr)} train / {len(val)} held-out made-up sets, {len(bench)} benchmark sets, {G} settings, {time.time()-t0:.0f}s, {dev}")

allx = np.concatenate([r["x"] for r in tr])
tm, ts = allx.mean(0), allx.std(0) + 1e-6
tm[:2] = 0; ts[:2] = ts[:2].mean()   # x and y share one scale so turning the cloud stays a turn
Y = np.stack([r["y"] for r in tr]); BESTFIXED = int(Y.mean(0).argmax())

class Net(nn.Module):
    # written out by hand (no nn.Transformer) so the page can run the same maths in JavaScript
    def __init__(s, d, H, nl, ctx):
        super().__init__(); s.d, s.H, s.ctx = d, H, ctx
        s.emb = nn.Linear(NF, d)
        s.ln1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(nl)]); s.qkv = nn.ModuleList([nn.Linear(d, 3 * d) for _ in range(nl)])
        s.o = nn.ModuleList([nn.Linear(d, d) for _ in range(nl)]); s.ln2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(nl)])
        s.f1 = nn.ModuleList([nn.Linear(d, 2 * d) for _ in range(nl)]); s.f2 = nn.ModuleList([nn.Linear(2 * d, d) for _ in range(nl)])
        s.lnf = nn.LayerNorm(d); s.h1 = nn.Linear(2 * d, 2 * d); s.h2 = nn.Linear(2 * d, G)
    def forward(s, x, m):   # x (B, N, NF) already normalised, m (B, N) True = real point
        B, N, _ = x.shape; h = s.emb(x); dh = s.d // s.H
        for l in range(len(s.f1)):
            if s.ctx:
                q, k, v = s.qkv[l](s.ln1[l](h)).split(s.d, -1)
                q, k, v = [t.view(B, N, s.H, dh).transpose(1, 2) for t in (q, k, v)]
                a = (q @ k.transpose(-1, -2)) / math.sqrt(dh)
                a = a.masked_fill(~m[:, None, None, :], -1e9).softmax(-1)
                h = h + s.o[l]((a @ v).transpose(1, 2).reshape(B, N, s.d))
            h = h + s.f2[l](Fn.gelu(s.f1[l](s.ln2[l](h)), approximate="tanh"))
        h = s.lnf(h); mf = m.float()[..., None]
        mean = (h * mf).sum(1) / mf.sum(1).clamp(min=1); mx = h.masked_fill(~m[..., None], -1e9).max(1).values
        return s.h2(Fn.gelu(s.h1(torch.cat([mean, mx], -1)), approximate="tanh"))   # logits; sigmoid = predicted ARI

def batch(rs, rot=None):
    N = max(len(r["x"]) for r in rs); x = np.zeros((len(rs), N, NF), np.float32); m = np.zeros((len(rs), N), bool)
    for i, r in enumerate(rs):
        f = r["x"].copy()
        if rot is not None:
            th, fl = rot[i] if isinstance(rot, list) else rot
            c, s_ = math.cos(th), math.sin(th); X, Yc = f[:, 0].copy(), f[:, 1] * (-1 if fl else 1)
            f[:, 0], f[:, 1] = c * X - s_ * Yc, s_ * X + c * Yc
        x[i, :len(f)] = (f - tm) / ts; m[i, :len(f)] = True
    return torch.tensor(x, device=dev), torch.tensor(m, device=dev)

def predict(net, rs, tta):
    net.eval(); out = []
    rots = [(k * math.pi / 2, fl) for k in range(4) for fl in (0, 1)] if tta else [(0.0, 0)]
    with torch.no_grad():
        for i in range(0, len(rs), 64):
            chunk = rs[i:i + 64]; p = 0
            for rt in rots:
                x, m = batch(chunk, rt); p = p + torch.sigmoid(net(x, m)).cpu().numpy()
            out.append(p / len(rots))
    return np.concatenate(out)

def score(rs, pred): return np.array([r["y"][int(p.argmax())] for r, p in zip(rs, pred)])

def train(ctx, seed):
    torch.manual_seed(seed); rnd = np.random.default_rng(seed)
    net = Net(A.d, 4, A.layers, ctx).to(dev); BS = 32; steps = A.epochs * math.ceil(len(tr) / BS)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=.1)
    for ep in range(A.epochs):
        net.train(); idx = rnd.permutation(len(tr)); tot = 0
        for b in range(0, len(idx), BS):
            rs = [tr[i] for i in idx[b:b + BS]]
            x, m = batch(rs, [(rnd.uniform(0, 2 * math.pi), int(rnd.integers(2))) for _ in rs])
            y = torch.tensor(np.stack([r["y"] for r in rs]), device=dev); z = net(x, m)
            # predict every setting's score, and put the most weight on getting the top settings in the right order
            loss = Fn.mse_loss(torch.sigmoid(z), y) + .05 * Fn.kl_div(z.log_softmax(-1), (y / .05).softmax(-1), reduction="batchmean")
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); tot += loss.item() * len(rs)
        if ep % 4 == 3 or ep == A.epochs - 1:
            log(f"  {'transformer' if ctx else 'deep net'} seed {seed} epoch {ep+1}: loss {tot/len(tr):.4f}, held-out made-up ARI {score(val, predict(net, val, False)).mean():.3f}")
    return net

def boot(d, n=10000):
    rnd = np.random.default_rng(0); ms = d[rnd.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))

# the default setting's index: k 30, round 1 (stretch on), size 1.5, reach 1, min size 1 -> stored by gen.js as GRID order
GRID = [(k, st, c, rc, ms) for k in (5, 8, 15, 30, 50) for st in (0, 1) for c in (.5, .7, 1, 1.5, 2, 3, 4.5) for rc in (.6, 1, 1.6) for ms in (1, 6)]
assert len(GRID) == G, (len(GRID), G)
DEFIDX = GRID.index((30, 1, 1.5, 1, 1))

models = {}
for ctx in (True, False):
    for seed in range(A.seeds):
        net = train(ctx, seed)
        for tta in (False, True):
            v = score(val, predict(net, val, tta)).mean()
            models[(ctx, seed, tta)] = (net, v)
            log(f"{'transformer' if ctx else 'deep net'} seed {seed} {'8 turns' if tta else 'plain'}: held-out made-up ARI {v:.3f}")

pick = lambda ctx: max(((k, v) for k, v in models.items() if k[0] == ctx), key=lambda kv: kv[1][1])
(trk, (trnet, trv)), (dnk, (dnnet, dnv)) = pick(True), pick(False)
log(f"chosen on held-out made-up sets: transformer seed {trk[1]} tta {trk[2]} ({trv:.3f}), deep net seed {dnk[1]} tta {dnk[2]} ({dnv:.3f})")

def table(rs, label):
    P_tr, P_dn = predict(trnet, rs, trk[2]), predict(dnnet, rs, dnk[2])
    S = {"transformer": score(rs, P_tr), "deep net": score(rs, P_dn),
         "default (k30, size 1.5)": np.array([r["y"][DEFIDX] for r in rs]),
         "best fixed setting": np.array([r["y"][BESTFIXED] for r in rs]),
         "self-grade picks": np.array([r["y"][r["sg"]] for r in rs]) if rs[0]["sg"] is not None else None,
         "playground tuner": np.array([r["tuned"] for r in rs]) if rs[0]["tuned"] is not None else None,
         "oracle (best setting per set)": np.array([r["y"].max() for r in rs])}
    S = {k: v for k, v in S.items() if v is not None}
    log(f"\n== {label} ({len(rs)} sets) mean ARI"); [log(f"  {k:32s} {v.mean():.3f}") for k, v in S.items()]
    diffs = {}
    for k in ("default (k30, size 1.5)", "best fixed setting", "deep net", "self-grade picks", "playground tuner"):
        if k in S:
            m, lo, hi = boot(S["transformer"] - S[k]); diffs[k] = [m, lo, hi]
            log(f"  transformer - {k:24s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  wins on {(S['transformer'] > S[k] + 1e-9).sum()}, loses on {(S['transformer'] < S[k] - 1e-9).sum()}")
    return S, diffs, P_tr

Sv, Dv, _ = table(val, "held-out made-up sets")
Sb, Db, Pb = table(bench, "TEST: 24 ordinary-clustering benchmarks")
win = Db["default (k30, size 1.5)"][1] > 0 and Db["best fixed setting"][1] > 0
log(f"\nSUMMARY transformer {Sb['transformer'].mean():.3f} | deep net {Sb['deep net'].mean():.3f} | default {Sb['default (k30, size 1.5)'].mean():.3f} | "
    f"best fixed {Sb['best fixed setting'].mean():.3f} | oracle {Sb['oracle (best setting per set)'].mean():.3f} | verdict {'WIN' if win else 'NO WIN'}")

def enc(t): return [list(t.shape), base64.b64encode(t.detach().cpu().float().numpy().astype("<f4").tobytes()).decode()]
W = {k: enc(v) for k, v in trnet.state_dict().items()}
probe = [{"name": r["name"], "pred": [round(float(x), 6) for x in predict(trnet, [r], False)[0][:12]]} for r in bench[:3]]
json.dump({"d": A.d, "H": 4, "nl": A.layers, "G": G, "nf": NF, "tta": trk[2], "tm": tm.tolist(), "ts": ts.tolist(), "w": W, "probe": probe,
           "bestfixed": BESTFIXED, "defidx": DEFIDX}, open(f"{A.out}/settings_weights.json", "w"))
json.dump({"val": {k: float(v.mean()) for k, v in Sv.items()}, "val_diffs": Dv,
           "bench": {k: float(v.mean()) for k, v in Sb.items()}, "bench_diffs": Db, "verdict": "WIN" if win else "NO WIN",
           "per_set": [{"name": r["name"], **{k: float(v[i]) for k, v in Sb.items()}, "pick": int(Pb[i].argmax()),
                        "top5": [int(j) for j in np.argsort(-Pb[i])[:5]]} for i, r in enumerate(bench)],
           "bestfixed": BESTFIXED, "chosen": {"transformer": list(trk), "deep net": list(dnk)},
           "all_models": {f"{'tr' if k[0] else 'dn'} seed{k[1]} tta{int(k[2])}": float(v[1]) for k, v in models.items()}},
          open(f"{A.out}/results.json", "w"), indent=1)
log("SETTINGS DONE")
