// Pieces + blob features for the learned combine (shared by gen.js on the box and, later, the Cluster Lab page).
// Bean-shape peaks at a SMALL size cuts every true group into pieces. Each piece becomes one token; each pair of
// nearby pieces gets pair features describing how their blobs meet (gap, density valley, blob overlap, bean tips).
const MAXT = 128, NEAR = 10;
const d2 = (a,b) => (a[0]-b[0])**2 + (a[1]-b[1])**2;

function pieceFeatures(P, L0, F, cov, c){
  const n = P.length;
  // relabel pieces 0..T-1; absorb the smallest pieces into their nearest neighbour piece while there are > MAXT
  let L = L0.slice();
  const D = P.map(a => P.map(b => Math.sqrt(d2(a,b))));
  for(;;){
    const sz = new Map(); L.forEach(v => sz.set(v, (sz.get(v)||0) + 1));
    if(sz.size <= MAXT) break;
    let small = null; sz.forEach((v,k) => { if(small === null || v < sz.get(small)) small = k; });
    let bi = -1, bd = Infinity; for(let i=0;i<n;i++) if(L[i] === small) for(let j=0;j<n;j++) if(L[j] !== small && D[i][j] < bd){ bd = D[i][j]; bi = L[j]; }
    L = L.map(v => v === small ? bi : v);
  }
  const ids = [...new Set(L)], gi = new Map(); ids.forEach((g,t) => gi.set(g,t)); L = L.map(v => gi.get(v));
  const T = ids.length, mem = ids.map(() => []); L.forEach((t,i) => mem[t].push(i));
  const r7 = D.map(row => { const s = row.slice().sort((a,b) => a-b); return s[Math.min(7, n-1)] + 1e-9; });
  const s = r7.slice().sort((a,b) => a-b)[Math.floor(n/2)];          // unit length: median 7th-neighbour distance
  const cmax = Math.max(...cov);
  // ---- token features ----
  const tok = mem.map(m => {
    const k = m.length; let mx = 0, my = 0; m.forEach(i => { mx += P[i][0]; my += P[i][1]; }); mx /= k; my /= k;
    let sxx = 0, sxy = 0, syy = 0; m.forEach(i => { const dx = P[i][0]-mx, dy = P[i][1]-my; sxx += dx*dx; sxy += dx*dy; syy += dy*dy; });
    sxx /= k; sxy /= k; syy /= k;
    const tr = sxx + syy, det = sxx*syy - sxy*sxy, disc = Math.sqrt(Math.max(0, tr*tr/4 - det));
    const l1 = tr/2 + disc, l2 = Math.max(0, tr/2 - disc), an = (l1 - l2) / (l1 + l2 + 1e-12);
    const th2 = Math.atan2(2*sxy, sxx - syy);
    let bc = 0, bs = 0, bend = 0, al = 0, cv = 0, cvm = 0, rr = 0;
    m.forEach(i => { const f = F[i], t2 = 2*Math.atan2(f.ex[1], f.ex[0]); bc += Math.cos(t2); bs += Math.sin(t2);
      bend += Math.abs(f.a)*s; al += Math.log(f.al); cv += cov[i]; cvm = Math.max(cvm, cov[i]); rr += Math.log(r7[i]/s); });
    return [Math.log(k), k/n, (mx-.5)/.45, (my-.5)/.45, .5*Math.log(l1/(s*s) + 1e-6), .5*Math.log(l2/(s*s) + 1e-6),
      an*Math.cos(th2), an*Math.sin(th2), bc/k, bs/k, Math.min(bend/k, 5), al/k, cv/k/cmax, cvm/cmax, rr/k,
      Math.log(n)/6, T/50, c];
  });
  // ---- candidate pairs: each piece's NEAR nearest pieces by closest-point distance ----
  const near = []; for(let t=0;t<T;t++){ near.push(new Float64Array(T).fill(Infinity)); }
  const cp = {};   // closest point pair per (t,u)
  for(let i=0;i<n;i++) for(let j=i+1;j<n;j++){ const a = L[i], b = L[j]; if(a === b) continue;
    const t = Math.min(a,b), u = Math.max(a,b); if(D[i][j] < near[t][u]){ near[t][u] = near[u][t] = D[i][j]; cp[t*T+u] = a < b ? [i,j] : [j,i]; } }
  const cand = new Set();
  for(let t=0;t<T;t++){ const o = [...Array(T).keys()].filter(u => u !== t).sort((a,b) => near[t][a] - near[t][b]).slice(0, NEAR);
    o.forEach((u,rk) => cand.add(Math.min(t,u)*T + Math.max(t,u))); }
  const rank = (t,u) => { let r = 0; for(let v=0;v<T;v++) if(v !== t && near[t][v] < near[t][u]) r++; return r; };
  // bean coverage at any location (how many beans cover it): the density the peaks use
  const covAt = (x,y) => { let c2 = 0; for(let j=0;j<n;j++){ const f = F[j], dx = x-f.x, dy = y-f.y, u = dx*f.ex[0]+dy*f.ex[1], w = dx*f.ey[0]+dy*f.ey[1];
    if(Math.hypot(u/f.al, (w - f.a*u*u)/f.be) <= f.R) c2++; } return c2; };
  // blob field of a piece at a location (same bean-shaped kernel as the page's group blobs)
  const rB = r7.map(v => 1.5*v);   // groupBlobs uses 1.5 x 7th-neighbour distance
  const field = (t,x,y) => { let v = 0; for(const j of mem[t]){ const f = F[j], r = rB[j], dx = x-P[j][0], dy = y-P[j][1];
    const u = dx*f.ex[0]+dy*f.ex[1], w = dx*f.ey[0]+dy*f.ey[1], bw = w - f.a*u*u, q = (u/(f.al*2.6*r))**2 + 2.2*(bw/(f.be*r))**2;
    if(q < 9) v += Math.exp(-q); } return v; };
  const core = mem.map((m,t) => { const v = m.map(i => field(t, P[i][0], P[i][1])).sort((a,b) => a-b); return v[Math.floor(v.length/2)] || 1; });
  const pairs = [];
  for(const key of cand){
    const t = Math.floor(key / T), u = key % T, [i,j] = cp[key], pi = P[i], pj = P[j];
    const dmin = near[t][u]; let ux = pj[0]-pi[0], uy = pj[1]-pi[1]; const ln = Math.hypot(ux,uy) + 1e-12; ux /= ln; uy /= ln;
    const ct = tok[t], cu = tok[u];
    let cxd = 0; { let ax=0,ay=0,bx=0,by=0; mem[t].forEach(q => { ax += P[q][0]; ay += P[q][1]; }); mem[u].forEach(q => { bx += P[q][0]; by += P[q][1]; });
      cxd = Math.hypot(ax/mem[t].length - bx/mem[u].length, ay/mem[t].length - by/mem[u].length); }
    let valley = Infinity; for(const a of [.25,.5,.75]) valley = Math.min(valley, covAt(pi[0] + a*(pj[0]-pi[0]), pi[1] + a*(pj[1]-pi[1])));
    const edge = Math.min(cov[i], cov[j]) + 1;
    // blob overlap: piece u's blob measured at piece t's 5 points nearest to u (and the other way round)
    const over = (a,b,ref) => { const pts = mem[a].slice().sort((x,y) => d2(P[x],P[ref]) - d2(P[y],P[ref])).slice(0,5);
      return Math.max(...pts.map(q => field(b, P[q][0], P[q][1]) / core[b])); };
    const o1 = over(t,u,j), o2 = over(u,t,i);
    const tipI = Math.abs(F[i].ex[0]*ux + F[i].ex[1]*uy), tipJ = Math.abs(F[j].ex[0]*ux + F[j].ex[1]*uy), agree = Math.abs(F[i].ex[0]*F[j].ex[0] + F[i].ex[1]*F[j].ex[1]);
    pairs.push({t, u, f: [Math.log(dmin/s + 1e-3), Math.log(cxd/s + 1e-3), dmin/(.5*(r7[i]+r7[j])), (valley+1)/edge, Math.log((valley+1)/(.5*(ct[12]+cu[12])*cmax + 1)),
      Math.log1p(Math.min(o1,o2)), Math.log1p(Math.max(o1,o2)), Math.min(tipI,tipJ), Math.max(tipI,tipJ), agree,
      Math.abs(ct[0]-cu[0]), Math.abs(Math.log(r7[i]/r7[j])), 1/(1+rank(t,u)) + 1/(1+rank(u,t)), Math.abs(1/(1+rank(t,u)) - 1/(1+rank(u,t))),
      (cov[i]+cov[j])/(2*cmax)]});
  }
  return {L, T, tok, pairs};
}

// merge pieces from pair probabilities. "uf": union pairs with p > thr. "avg": greedy average linkage over candidate
// pairs (merge the two clusters with the highest mean p while it is above thr).
function mergePieces(T, pairs, prob, thr, how){
  const par = [...Array(T).keys()], find = x => { while(par[x] !== x){ par[x] = par[par[x]]; x = par[x]; } return x; };
  if(how === "uf"){ pairs.forEach((p,k) => { if(prob[k] > thr){ par[find(p.t)] = find(p.u); } }); return [...Array(T).keys()].map(find); }
  let E = new Map(); pairs.forEach((p,k) => { const a = Math.min(p.t,p.u), b = Math.max(p.t,p.u); E.set(a*1e6+b, [prob[k], 1]); });
  for(;;){
    let best = null, bv = thr; E.forEach((v,key) => { const m = v[0]/v[1]; if(m > bv){ bv = m; best = key; } });
    if(best === null) break;
    const a = Math.floor(best/1e6), b = best % 1e6; par[b] = a; const N = new Map();
    E.forEach((v,key) => { let x = Math.floor(key/1e6), y = key % 1e6; x = x === b ? a : x; y = y === b ? a : y; if(x === y) return;
      const k2 = Math.min(x,y)*1e6 + Math.max(x,y), o = N.get(k2); N.set(k2, o ? [o[0]+v[0], o[1]+v[1]] : v.slice()); });
    E = N;
  }
  return [...Array(T).keys()].map(find);
}
module.exports = {pieceFeatures, mergePieces, MAXT};
