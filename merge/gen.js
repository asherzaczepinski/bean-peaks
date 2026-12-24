// Makes practice data for the learned combine, on the box.
//   node gen.js synth <seed0> <count> <out.jsonl>   made-up 2-D sets -> bean pieces + blob features + labels
//   node gen.js bench <out.json>                    the 56 classic 2-D benchmarks (TEST ONLY) + bean baselines
const fs = require("fs"), path = require("path");
const p = require("./play.js"), {pieceFeatures} = require("./features.js");
const SIZES = [.3, .45, .6, .8, 1.0], K = 30, BEND = 1;

function makeSet(r){
  // a random mix of shapes: blobs (round or stretched), rings/arcs, bent curves, straight bars, filled patches,
  // spirals; sometimes many small blobs; sometimes a little background noise (each noise point its own label).
  if(r.u() < .2){ const g = ["blobs","moons","rings","uneven","stretched","touching"][Math.floor(r.u()*6)]; return p.GEN[g](r); }
  const many = r.u() < .2, nc = many ? 10 + Math.floor(r.u()*30) : 1 + Math.floor(r.u()*r.u()*10) + 1;
  const N = 150 + Math.floor(r.u()*250), w = [...Array(nc)].map(() => .3 + r.u()), ws = w.reduce((a,b) => a+b, 0);
  const P = [], L = [];
  for(let k=0;k<nc;k++){
    const m = Math.max(6, Math.round(N*w[k]/ws)), cx = r.u(), cy = r.u(), kind = many ? 0 : Math.floor(r.u()*6);
    const ang = r.u()*Math.PI, ca = Math.cos(ang), sa = Math.sin(ang), th = .004 + r.u()*.025;
    const sd = many ? .01 + r.u()*.03 : .02 + r.u()*.1, an = 1 + r.u()*r.u()*6;
    const R = .08 + r.u()*.35, span = (.4 + r.u()*1.6)*Math.PI, a0 = r.u()*6.28, len = .2 + r.u()*.7;
    const amp = (r.u()-.5)*.4, fr = 1 + r.u()*2.5, turns = .8 + r.u()*1.5;
    for(let i=0;i<m;i++){
      let x, y;
      if(kind === 0){ const u = r.n()*sd*Math.sqrt(an), v = r.n()*sd/Math.sqrt(an); x = cx + u*ca - v*sa; y = cy + u*sa + v*ca; }
      else if(kind === 1){ const a = a0 + span*r.u(); x = cx + R*Math.cos(a) + r.n()*th; y = cy + R*Math.sin(a) + r.n()*th; }
      else if(kind === 2){ const t = r.u()-.5, u = t*len, v = amp*Math.sin(fr*Math.PI*t) + r.n()*th; x = cx + u*ca - v*sa; y = cy + u*sa + v*ca; }
      else if(kind === 3){ const u = (r.u()-.5)*len, v = r.n()*th; x = cx + u*ca - v*sa; y = cy + u*sa + v*ca; }
      else if(kind === 4){ const u = (r.u()-.5)*len*.6, v = (r.u()-.5)*len*.6/an; x = cx + u*ca - v*sa; y = cy + u*sa + v*ca; }
      else { const t = r.u(), a = a0 + turns*6.28*t, rr = .03 + R*t; x = cx + rr*Math.cos(a) + r.n()*th; y = cy + rr*Math.sin(a) + r.n()*th; }
      P.push([x, y]); L.push(k);
    }
  }
  if(r.u() < .3){ const nn = Math.floor(N*r.u()*.05); for(let i=0;i<nn;i++){ P.push([r.u()*1.2-.1, r.u()*1.2-.1]); L.push(1000 + i); } }
  // fit into the [0.05, 0.95] box, keeping the aspect ratio (as the page does)
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity; P.forEach(q => { x0 = Math.min(x0,q[0]); x1 = Math.max(x1,q[0]); y0 = Math.min(y0,q[1]); y1 = Math.max(y1,q[1]); });
  const sc = .9 / Math.max(x1-x0, y1-y0, 1e-9), ox = .05 + (.9 - (x1-x0)*sc)/2, oy = .05 + (.9 - (y1-y0)*sc)/2;
  return [P.map(q => [ox + (q[0]-x0)*sc, oy + (q[1]-y0)*sc]), L];
}

function record(P, L, c, name){
  const lab = p.beanPeaks(P, K, c, BEND), pv = p.getPV(), pf = pieceFeatures(P, lab, pv.F, pv.cov, c);
  // each piece's majority true label: two pieces should combine when they share it
  const maj = [...Array(pf.T)].map(() => new Map()); pf.L.forEach((t,i) => maj[t].set(L[i], (maj[t].get(L[i])||0) + 1));
  const ml = maj.map(m => [...m.entries()].sort((a,b) => b[1]-a[1])[0][0]);
  const y = pf.pairs.map(q => +(ml[q.t] === ml[q.u]));
  const oracle = p.ari(L, pf.L.map(t => ml[t]));   // best possible score if every combine decision were right
  return {name, c, n: P.length, T: pf.T, tok: pf.tok.map(v => v.map(x => +x.toFixed(4))), pairs: pf.pairs.map(q => [q.t, q.u, ...q.f.map(x => +x.toFixed(4))]),
    y, piece: pf.L, L, pieces_ari: +p.ari(L, pf.L).toFixed(4), oracle: +oracle.toFixed(4)};
}

const [mode, a1, a2, a3] = process.argv.slice(2);
if(mode === "synth"){
  const seed0 = +a1, cnt = +a2, out = fs.openSync(a3, "w");
  for(let s=seed0; s<seed0+cnt; s++){
    const r = p.rng(1000003*s + 7), [P, L] = makeSet(r);
    for(const c of SIZES) fs.writeSync(out, JSON.stringify(record(P, L, c, "s" + s)) + "\n");
  }
  fs.closeSync(out);
} else if(mode === "raw"){   // raw points of the held-out made-up sets used for choosing settings (seed % 10 == 0, < 4000)
  const out = fs.openSync(a1, "w");
  for(let s=0; s<4000; s+=10){ const [P, L] = makeSet(p.rng(1000003*s + 7)); fs.writeSync(out, JSON.stringify({name: "s" + s, P, L}) + "\n"); }
  fs.closeSync(out);
} else if(mode === "bench"){
  const B = JSON.parse(fs.readFileSync(path.join(__dirname, "bench.json"))).slice(0, +(process.env.BENCH_N || 1e9)), res = [];
  B.forEach(b => {
    const recs = SIZES.map(c => record(b.P, b.L, c, b.name));
    // bean-only baselines: plain bean peaks at the page defaults, bean tuned by self-grade, Asher method with its
    // self-grade combine, Asher first settle
    const plain = p.ari(b.L, p.beanPeaks(b.P, 30, 1.5, 1));
    const tuned = p.ari(b.L, p.runOn("bean", b.P, p.tuneSettings("bean", b.P, {k:30, c:1.5, bend:1}).settings));
    const asher = p.ari(b.L, p.asherMethod(b.P, 30, 1, .2, false, true));
    const settle = p.ari(b.L, p.asherSettle(b.P, 30, 1, 0, 2));
    res.push({name: b.name, recs, base: {plain, tuned, asher_combine: asher, settle}});
    process.stderr.write(`${b.name} plain ${plain.toFixed(3)} tuned ${tuned.toFixed(3)} asher ${asher.toFixed(3)} settle ${settle.toFixed(3)} | pieces ${recs.map(x => x.T).join("/")} oracle ${recs.map(x => x.oracle.toFixed(2)).join("/")}\n`);
  });
  fs.writeFileSync(a1, JSON.stringify(res));
}
