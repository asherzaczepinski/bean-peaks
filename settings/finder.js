// The settings finder in the browser: the same transformer as train.py, run in plain JavaScript.
// finderScores(P, W) -> predicted score (ARI) of every GRID setting for the points P.
const {pointFeatures} = require("./study.js");   // node-only

function fwUnpack(J){
  const W = {}; for(const [k, [shape, b64]] of Object.entries(J.w)){
    const bin = typeof atob === "function" ? atob(b64) : Buffer.from(b64, "base64").toString("binary"), u = new Uint8Array(bin.length);
    for(let i=0;i<bin.length;i++) u[i] = bin.charCodeAt(i);
    W[k] = {shape, a: new Float32Array(u.buffer)}; }
  return W;
}
function fwLin(X, W, name){   // X: rows of Float32Array; weight [out, in] + bias [out]
  const w = W[name + ".weight"], b = W[name + ".bias"], [o, n] = w.shape, wa = w.a, ba = b.a;
  return X.map(x => { const y = new Float32Array(o); for(let r=0;r<o;r++){ let s = ba[r]; const off = r*n; for(let c=0;c<n;c++) s += wa[off + c]*x[c]; y[r] = s; } return y; });
}
function fwLN(X, W, name){
  const g = W[name + ".weight"].a, b = W[name + ".bias"].a;
  return X.map(x => { const n = x.length; let m = 0; for(const v of x) m += v; m /= n; let s = 0; for(const v of x) s += (v - m)**2; s = 1/Math.sqrt(s/n + 1e-5);
    const y = new Float32Array(n); for(let i=0;i<n;i++) y[i] = (x[i] - m)*s*g[i] + b[i]; return y; });
}
const fwGelu = X => X.map(x => x.map(v => .5*v*(1 + Math.tanh(.7978845608*(v + .044715*v*v*v)))));
function fwForward(J, W, F){
  const d = J.d, H = J.H, dh = d/H, N = F.length;
  let h = fwLin(F.map(f => Float32Array.from(f.map((v, i) => (v - J.tm[i])/J.ts[i]))), W, "emb");
  for(let l=0;l<J.nl;l++){
    const qkv = fwLin(fwLN(h, W, "ln1." + l), W, "qkv." + l), att = h.map(() => new Float32Array(d)), sc = new Float32Array(N);
    for(let hd=0;hd<H;hd++){ const q0 = hd*dh, k0 = d + hd*dh, v0 = 2*d + hd*dh;
      for(let i=0;i<N;i++){ let mx = -Infinity; const qi = qkv[i];
        for(let j=0;j<N;j++){ let s = 0; const kj = qkv[j]; for(let c=0;c<dh;c++) s += qi[q0 + c]*kj[k0 + c]; s /= Math.sqrt(dh); sc[j] = s; if(s > mx) mx = s; }
        let z = 0; for(let j=0;j<N;j++){ sc[j] = Math.exp(sc[j] - mx); z += sc[j]; }
        const out = att[i]; for(let j=0;j<N;j++){ const p = sc[j]/z, vj = qkv[j]; for(let c=0;c<dh;c++) out[q0 + c] += p*vj[v0 + c]; } } }
    const o = fwLin(att, W, "o." + l); h = h.map((x, i) => x.map((v, c) => v + o[i][c]));
    const f = fwLin(fwGelu(fwLin(fwLN(h, W, "ln2." + l), W, "f1." + l)), W, "f2." + l); h = h.map((x, i) => x.map((v, c) => v + f[i][c]));
  }
  h = fwLN(h, W, "lnf"); const pool = new Float32Array(2*d);
  for(let c=0;c<d;c++){ let s = 0, mx = -Infinity; for(let i=0;i<N;i++){ s += h[i][c]; if(h[i][c] > mx) mx = h[i][c]; } pool[c] = s/N; pool[d + c] = mx; }
  const z = fwLin(fwGelu(fwLin([pool], W, "h1")), W, "h2")[0];
  return Array.from(z, v => 1/(1 + Math.exp(-v)));
}
let FWC = null;
function finderScores(P, J, turns){
  if(!FWC) FWC = fwUnpack(J);
  const F0 = pointFeatures(P), rots = (turns ?? J.tta) ? [0, 1, 2, 3].flatMap(k => [[k*Math.PI/2, 0], [k*Math.PI/2, 1]]) : [[0, 0]];
  const acc = new Array(J.G).fill(0);
  rots.forEach(([th, fl]) => { const c = Math.cos(th), s = Math.sin(th);
    const F = F0.map(f => { const x = f[0], y = fl ? -f[1] : f[1], g = f.slice(); g[0] = c*x - s*y; g[1] = s*x + c*y; return g; });
    fwForward(J, FWC, F).forEach((v, i) => acc[i] += v/rots.length); });
  return acc;
}
module.exports = {finderScores, fwUnpack, fwForward};   // node-only
