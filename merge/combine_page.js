// In-page learned combine: the same maths as train.py's Net, in plain JavaScript. COMBINE = {d,H,layers,FT,FP,norm,
// size,rule,thr,W} from combine_weights.json (W: name -> base64 float32 + shape). Needs pieceFeatures/mergePieces.
function cwUnpack(W){
  const out = {};
  for(const [k, v] of Object.entries(W)){ const bin = atob(v.b), u = new Uint8Array(bin.length); for(let i=0;i<bin.length;i++) u[i] = bin.charCodeAt(i); out[k] = {a: new Float32Array(u.buffer), s: v.s}; }
  return out;
}
function cwLin(x, w, b){   // x: rows of length IN; w: [OUT, IN]
  const OUT = w.s[0], IN = w.s[1];
  return x.map(r => { const o = new Float32Array(OUT); for(let i=0;i<OUT;i++){ let s = b ? b.a[i] : 0; const off = i*IN; for(let j=0;j<IN;j++) s += w.a[off+j]*r[j]; o[i] = s; } return o; });
}
function cwLN(x, w, b){ return x.map(r => { const n = r.length; let m = 0; for(const v of r) m += v; m /= n; let s = 0; for(const v of r) s += (v-m)**2; s = 1/Math.sqrt(s/n + 1e-5);
  const o = new Float32Array(n); for(let i=0;i<n;i++) o[i] = (r[i]-m)*s*w.a[i] + b.a[i]; return o; }); }
function combineProbs(C, tok, pairs){
  const W = C.Wu || (C.Wu = cwUnpack(C.W)), d = C.d, H = C.H, dh = d/H, T = tok.length, nm = C.norm;
  const x0 = tok.map(r => r.map((v,i) => (v - nm.tm[i]) / nm.ts[i])), pf = pairs.map(p => p.f.map((v,i) => (v - nm.pm[i]) / nm.ps[i]));
  let h = cwLin(x0, W["emb.weight"], W["emb.bias"]);
  const bias = []; for(let a=0;a<H;a++){ const m = []; for(let t=0;t<T;t++) m.push(new Float32Array(T).fill(W["far"].a[a])); bias.push(m); }
  const pb = cwLin(pf, W["pb.weight"], W["pb.bias"]);
  pairs.forEach((p,k) => { for(let a=0;a<H;a++){ bias[a][p.t][p.u] = pb[k][a]; bias[a][p.u][p.t] = pb[k][a]; } });
  for(let l=0;l<C.layers;l++){
    const g = n => W[`blocks.${l}.${n}`], x = cwLN(h, g("ln1.weight"), g("ln1.bias")), qkv = cwLin(x, g("qkv.weight"), g("qkv.bias"));
    const att = h.map(() => new Float32Array(d));
    for(let a=0;a<H;a++) for(let t=0;t<T;t++){
      const sc = new Float32Array(T); let mx = -Infinity;
      for(let u=0;u<T;u++){ let s = 0; for(let e=0;e<dh;e++) s += qkv[t][a*dh+e]*qkv[u][d + a*dh+e]; s = s/Math.sqrt(dh) + bias[a][t][u]; sc[u] = s; if(s > mx) mx = s; }
      let z = 0; for(let u=0;u<T;u++){ sc[u] = Math.exp(sc[u]-mx); z += sc[u]; }
      for(let u=0;u<T;u++){ const w = sc[u]/z; for(let e=0;e<dh;e++) att[t][a*dh+e] += w*qkv[u][2*d + a*dh+e]; }
    }
    const o = cwLin(att, g("o.weight"), g("o.bias")); h = h.map((r,t) => r.map((v,i) => v + o[t][i]));
    const f = cwLin(cwLin(cwLN(h, g("ln2.weight"), g("ln2.bias")), g("f1.weight"), g("f1.bias")).map(r => r.map(v => Math.max(0,v))), g("f2.weight"), g("f2.bias"));
    h = h.map((r,t) => r.map((v,i) => v + f[t][i]));
  }
  h = cwLN(h, W["lnf.weight"], W["lnf.bias"]);
  const z = pairs.map((p,k) => { const a = h[p.t], b = h[p.u], v = []; for(let i=0;i<d;i++) v.push(a[i]+b[i]); for(let i=0;i<d;i++) v.push(a[i]*b[i]); for(let i=0;i<d;i++) v.push(Math.abs(a[i]-b[i])); return v.concat(pf[k]); });
  const relu = M => M.map(r => r.map(v => Math.max(0,v)));
  const out = cwLin(relu(cwLin(relu(cwLin(z, W["head.0.weight"], W["head.0.bias"])), W["head.2.weight"], W["head.2.bias"])), W["head.4.weight"], W["head.4.bias"]);
  return out.map(r => 1/(1 + Math.exp(-r[0])));
}
function learnedCombine(P, C){
  // bean-shape peaks at the trained small size -> pieces -> the transformer's combine probabilities -> combine
  PEAKVIEW = null; const lab = beanPeaks(P, 30, C.size, 1), pv = PEAKVIEW, pf = pieceFeatures(P, lab, pv.F, pv.cov, C.size);
  const prob = pf.pairs.length ? combineProbs(C, pf.tok, pf.pairs) : [];
  const g = mergePieces(pf.T, pf.pairs, prob, C.thr, C.rule);
  const L = pf.L.map(t => g[t]), ids = [...new Set(L)], re = new Map(ids.map((v,i) => [v,i]));
  LEARNED = {pieces: pf.T, groups: ids.length, combined: prob.filter(p => p > C.thr).length, pairs: pf.pairs.length};
  PEAKVIEW = pv; return L.map(v => re.get(v));
}
