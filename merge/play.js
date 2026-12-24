// AUTO-COPIED from Cluster Lab template.html by sync_play.py - do not edit here
const PAL = ["#2563eb","#e4572e","#0d9488","#d99a1e","#8b5cf6","#db2777","#0ea5e9","#65a30d","#b45309","#4f46e5","#dc2626","#059669","#c026d3","#64748b","#ca8a04","#0891b2","#9333ea","#16a34a","#ea580c","#be123c"];
const d2 = (a,b) => (a[0]-b[0])**2 + (a[1]-b[1])**2;
const GEN = {
  blobs: r => { const P = [], L = []; const C = [[.25,.3],[.7,.25],[.5,.72],[.82,.7]]; C.forEach((c,k) => { for(let i=0;i<90;i++){ P.push([c[0]+r.n()*.07, c[1]+r.n()*.07]); L.push(k); } }); return [P,L]; },
  moons: r => { const P = [], L = []; for(let i=0;i<180;i++){ const a = Math.PI*r.u(), b = Math.PI*r.u(); P.push([.38+.25*Math.cos(a)+r.n()*.03, .56-.25*Math.sin(a)+r.n()*.03]); L.push(0); P.push([.63-.25*Math.cos(b)+r.n()*.03, .44+.25*Math.sin(b)+r.n()*.03]); L.push(1); } return [P,L]; },
  rings: r => { const P = [], L = []; for(let i=0;i<360;i++){ const k = i%2, a = 2*Math.PI*r.u(), R = k ? .38 : .14; P.push([.5+R*Math.cos(a)+r.n()*.025, .5+R*Math.sin(a)+r.n()*.025]); L.push(k); } return [P,L]; },
  uneven: r => { const P = [], L = []; for(let i=0;i<220;i++){ P.push([.35+r.n()*.13, .5+r.n()*.13]); L.push(0); } for(let i=0;i<60;i++){ P.push([.78+r.n()*.03, .3+r.n()*.03]); L.push(1); } for(let i=0;i<60;i++){ P.push([.8+r.n()*.03, .72+r.n()*.03]); L.push(2); } return [P,L]; },
  stretched: r => { const P = [], L = []; for(let k=0;k<3;k++) for(let i=0;i<110;i++){ const t = r.u(); P.push([.15+.7*t+r.n()*.015, .25+k*.22+.25*t+r.n()*.025]); L.push(k); } return [P,L]; },
  touching: r => { const P = [], L = []; for(let i=0;i<150;i++){ P.push([.38+r.n()*.08, .5+r.n()*.08]); L.push(0); P.push([.62+r.n()*.08, .5+r.n()*.08]); L.push(1); } return [P,L]; },
};
const TUNE = {   // which sliders the tuner may move, and its step size
  pull: [["k",5,3,60],["c",.25,.5,5],["p",1,1,12],["st",.1,0,1]],
  bean: [["k",5,3,60],["c",.25,.5,5],["bend",.25,0,2]],
};
let PEAKVIEW = null;   // circles + peaks of the last overlap-peaks run, drawn on the answer plot
let ASHER = null;
let SETTLE = null;
let PLATEAU = null;
function rng(seed){ let s = seed >>> 0 || 1; const u = () => { s ^= s << 13; s >>>= 0; s ^= s >> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; }; return {u, n: () => { let a = 0; for(let i=0;i<6;i++) a += u(); return (a - 3) / Math.sqrt(.5); }}; }
function kmeans(P,k,seed=1){
  const r = rng(seed); let best = null;
  for(let rep=0; rep<4; rep++){
    const C = [P[Math.floor(r.u()*P.length)].slice()];
    while(C.length < k){ const ds = P.map(p => Math.min(...C.map(c => d2(p,c)))); let t = r.u()*ds.reduce((a,b)=>a+b,0), i = 0; while(t > ds[i] && i < P.length-1){ t -= ds[i]; i++; } C.push(P[i].slice()); }
    let L = new Array(P.length).fill(0);
    for(let it=0; it<60; it++){
      let ch = false;
      P.forEach((p,i) => { let b = 0, bd = Infinity; C.forEach((c,j) => { const d = d2(p,c); if(d < bd){ bd = d; b = j; } }); if(L[i] !== b){ L[i] = b; ch = true; } });
      const S = C.map(() => [0,0,0]); P.forEach((p,i) => { S[L[i]][0] += p[0]; S[L[i]][1] += p[1]; S[L[i]][2]++; });
      S.forEach((s,j) => { if(s[2]) C[j] = [s[0]/s[2], s[1]/s[2]]; });
      if(!ch && it) break;
    }
    const sse = P.reduce((a,p,i) => a + d2(p, C[L[i]]), 0);
    if(!best || sse < best.sse) best = {sse, L: L.slice()};
  }
  return best.L;
}
function silhouette(P,L){
  const ks = [...new Set(L)]; if(ks.length < 2) return -1; let tot = 0;
  for(let i=0;i<P.length;i++){
    const sum = {}, cnt = {};
    for(let j=0;j<P.length;j++){ if(i===j) continue; const d = Math.sqrt(d2(P[i],P[j])); sum[L[j]] = (sum[L[j]]||0) + d; cnt[L[j]] = (cnt[L[j]]||0) + 1; }
    const a = cnt[L[i]] ? sum[L[i]]/cnt[L[i]] : 0; let b = Infinity;
    for(const k in sum) if(+k !== L[i]) b = Math.min(b, sum[k]/cnt[k]);
    tot += (b - a) / Math.max(a, b, 1e-12);
  }
  return tot / P.length;
}
function bestK(P, fn, lo, hi){ let best = null; for(let k=lo;k<=hi;k++){ const L = fn(k); const s = silhouette(P,L); if(!best || s > best.s) best = {s, L}; } return best.L; }
function beanPeaks(P,k,c,bend){
  // Asher's bean shapes: each point's shape bends with its neighbours. In the point's own frame (main direction u,
  // across w) a curve w = a u^2 is fitted to its k neighbours; the shape is an oval around that curve, so it can
  // follow a ring. bend = 0 gives straight ovals. Density = shapes covering a point; peaks and climbing as ovals.
  const n = P.length, D = P.map(a => P.map(b => Math.sqrt(d2(a,b))));
  const F = [];
  for(let j=0;j<n;j++){
    const nb = [...Array(n).keys()].filter(i => i !== j).sort((a,b) => D[j][a] - D[j][b]).slice(0, Math.min(k, n-1));
    const R = c * D[j][nb[nb.length-1]];
    let sxx = 0, sxy = 0, syy = 0; nb.forEach(i => { const dx = P[i][0]-P[j][0], dy = P[i][1]-P[j][1]; sxx += dx*dx; sxy += dx*dy; syy += dy*dy; });
    const th = .5*Math.atan2(2*sxy, sxx-syy), ex = [Math.cos(th), Math.sin(th)], ey = [-Math.sin(th), Math.cos(th)];
    const U = nb.map(i => (P[i][0]-P[j][0])*ex[0] + (P[i][1]-P[j][1])*ex[1]), W = nb.map(i => (P[i][0]-P[j][0])*ey[0] + (P[i][1]-P[j][1])*ey[1]);
    let s4 = 0, s2w = 0; U.forEach((u,t) => { s4 += u**4; s2w += u*u*W[t]; });
    const a = bend * (s4 > 0 ? s2w/s4 : 0);
    const su = Math.sqrt(U.reduce((x,u) => x+u*u, 0)/U.length) + 1e-9;
    const sw = Math.sqrt(W.reduce((x,w,t) => x+(w - a*U[t]**2)**2, 0)/W.length) + .15*su;
    const al = Math.sqrt(su/sw), be = 1/al;                  // area-preserving stretch along / across the curve
    F.push({x: P[j][0], y: P[j][1], ex, ey, a, al, be, R});
  }
  const bd = (j,i) => { const f = F[j], dx = P[i][0]-f.x, dy = P[i][1]-f.y, u = dx*f.ex[0]+dy*f.ex[1], w = dx*f.ey[0]+dy*f.ey[1];
    return Math.hypot(u/f.al, (w - f.a*u*u)/f.be) / f.R; };                                 // <= 1: i is inside j's bean
  const cov = P.map((_,i) => { let t = 0; for(let j=0;j<n;j++) if(bd(j,i) <= 1) t++; return t; });
  const parent = new Array(n).fill(-1), peak = new Array(n).fill(false);
  for(let i=0;i<n;i++){ let b = -1, bv = Infinity; for(let j=0;j<n;j++){ const hi = cov[j] > cov[i] || (cov[j] === cov[i] && j < i); if(hi){ const v = bd(i,j); if(v < bv){ bv = v; b = j; } } }
    parent[i] = b; peak[i] = b < 0 || bv > 1; }
  const peaks = [...Array(n).keys()].filter(i => peak[i]);
  const poly = F.map(f => { const o = [], L = f.al*f.R, T = f.be*f.R;
    for(let s=0;s<=24;s++){ const u = -L + 2*L*s/24, w = f.a*u*u + T*Math.sqrt(Math.max(0, 1-(u/L)**2)); o.push([f.x + u*f.ex[0] + w*f.ey[0], f.y + u*f.ex[1] + w*f.ey[1]]); }
    for(let s=24;s>=0;s--){ const u = -L + 2*L*s/24, w = f.a*u*u - T*Math.sqrt(Math.max(0, 1-(u/L)**2)); o.push([f.x + u*f.ex[0] + w*f.ey[0], f.y + u*f.ex[1] + w*f.ey[1]]); }
    return o; });
  PEAKVIEW = {pts: poly, peaks, cov, bd, F};
  const order = [...Array(n).keys()].sort((a,b) => cov[b] - cov[a] || a - b), L = new Array(n).fill(-1); let g = 0;
  for(const i of order) L[i] = (peak[i] || L[parent[i]] < 0) ? g++ : L[parent[i]];
  return L;
}
function pullPeaks(P,k,c,q,sh,p,st,lam=1){
  // Asher's pull shapes: every point's k neighbours pull on it, closer ones harder (weight exp(-(d/d_k)^2)).
  // Pull toward direction v = sum of weight * max(0, v . direction to neighbour)^p  (p = how sharp each pull is).
  // The shape reaches R * (floor + (1 - floor) * pull / strongest pull) in each direction (st blends with a circle).
  // Density = how many shapes cover a point; peak = no denser point inside its own shape; climb inside own shape.
  const n = P.length, D = P.map(a => P.map(b => Math.sqrt(d2(a,b)))), FL = .2;
  const NB = [], R = new Array(n);
  for(let j=0;j<n;j++){
    const nb = [...Array(n).keys()].filter(i => i !== j).sort((a,b) => D[j][a] - D[j][b]).slice(0, Math.min(k, n-1));
    const dk = D[j][nb[nb.length-1]] || 1e-9; R[j] = (Array.isArray(c) ? c[j] : c) * dk;
    NB.push(nb.map(i => { const d = D[j][i] || 1e-9; return [(P[i][0]-P[j][0])/d, (P[i][1]-P[j][1])/d, Math.exp(-((d/dk)**2) * sh)]; }));
  }
  const pull = (j,vx,vy) => { let f = 0; for(const [ux,uy,w] of NB[j]){ const c2 = vx*ux + vy*uy; if(c2 > 0) f += w * Math.pow(c2, p); } return f; };
  const MX = NB.map((nb,j) => Math.max(1e-12, ...nb.map(([ux,uy]) => pull(j,ux,uy))));
  const reach = (j,vx,vy) => R[j] * ((1-st) + st * (FL + (1-FL) * Math.min(1, pull(j,vx,vy) / MX[j])));
  const ratio = (j,i) => { const d = D[j][i]; if(d === 0) return 0; return d / reach(j, (P[i][0]-P[j][0])/d, (P[i][1]-P[j][1])/d); };  // < 1: i is inside j's shape
  const cov = P.map((_,i) => { let t = 0; for(let j=0;j<n;j++) if(ratio(j,i) <= 1) t++; return t; });
  const cut = [...cov].sort((a,b) => a-b)[Math.min(n-1, Math.floor(q*n))];
  const parent = new Array(n).fill(-1), peak = new Array(n).fill(false);
  for(let i=0;i<n;i++){ let b = -1, bd = Infinity; for(let j=0;j<n;j++){ const hi = cov[j] > cov[i] || (cov[j] === cov[i] && j < i); if(hi){ const r = ratio(i,j); if(r < bd){ bd = r; b = j; } } }
    parent[i] = b; peak[i] = b < 0 || (bd > lam && cov[i] >= cut); }   // lam > 1: a centre close to a denser one does not count
  const peaks = [...Array(n).keys()].filter(i => peak[i]);
  const poly = P.map((_,j) => { const o = []; for(let a=0;a<48;a++){ const t = a/48*6.2832; o.push(reach(j, Math.cos(t), Math.sin(t))); } return o; });
  PEAKVIEW = {poly, peaks, ratio};
  const order = [...Array(n).keys()].sort((a,b) => cov[b] - cov[a] || a - b), L = new Array(n).fill(-1); let g = 0;
  for(const i of order) L[i] = (peak[i] || L[parent[i]] < 0) ? g++ : L[parent[i]];
  return L;
}
function selfGrade(P,L){
  // Asher's self-grade (no labels): tight groups (small distance to the nearest point of your own group), far from
  // the next group (gap), few groups, and no tiny groups. grade = log(gap / tightness) - 0.5 log(groups) - 2 x tiny share.
  const n = P.length, D = P.map(a => P.map(b => Math.sqrt(d2(a,b)))), sz = {};
  L.forEach(v => { if(v >= 0) sz[v] = (sz[v]||0) + 1; });
  const big = Object.keys(sz).filter(g => sz[g] >= Math.max(3, .03*n)).map(Number), K = big.length;
  const tiny = L.filter(v => v < 0 || !big.includes(v)).length / n;
  if(K < 2) return {grade: -2*tiny, K, tight: null, gap: null, tiny};
  let tight = 0, cnt = 0; for(let i=0;i<n;i++){ if(!big.includes(L[i])) continue; let m = Infinity; for(let j=0;j<n;j++) if(j !== i && L[j] === L[i]) m = Math.min(m, D[i][j]); if(m < Infinity){ tight += m; cnt++; } }
  tight /= Math.max(cnt, 1);
  let gap = 0, wsum = 0; for(const g of big){ let m = Infinity; for(let i=0;i<n;i++) if(L[i] === g) for(let j=0;j<n;j++) if(big.includes(L[j]) && L[j] !== g) m = Math.min(m, D[i][j]); gap += sz[g]*m; wsum += sz[g]; }
  gap /= wsum;
  return {grade: Math.log(gap/(tight+1e-12)) - .5*Math.log(K) - 2*tiny, K, tight, gap, tiny};
}
function tuneSettings(m, P, start){
  // "like training": start from the current sliders; try nudging each one up and down; keep whichever nudge raises the
  // self-grade most; repeat until no nudge helps (or 12 rounds). Uses no labels.
  let cur = {...start}, best = selfGrade(P, runOn(m, P, cur)).grade, path = [best];
  for(let round=0; round<12; round++){
    let bestMove = null;
    for(const [id,step,lo,hi] of TUNE[m]) for(const dir of [-1,1]){
      const v = Math.min(hi, Math.max(lo, +(cur[id] + dir*step).toFixed(3))); if(v === cur[id]) continue;
      const trial = {...cur, [id]: v}, g = selfGrade(P, runOn(m, P, trial)).grade;
      if(g > best + 1e-9 && (!bestMove || g > bestMove.g)) bestMove = {trial, g};
    }
    if(!bestMove) break;
    cur = bestMove.trial; best = bestMove.g; path.push(best);
  }
  return {settings: cur, grade: best, path};
}
function runOn(m, P, o){ return m === "bean" ? beanPeaks(P,o.k,o.c,o.bend) : pullPeaks(P,o.k,o.c,0,o.sh ?? 0,o.p,o.st,o.lam ?? 1); }
function asherMethod(P,k,bend,jumpT=.2,oldDetect=false,combine=false){
  // The Asher method (v2, Dec 23). Grow the bean size 0.5, 0.75, ... At each size count the real groups (>= 3% of the
  // points) and note the biggest group's share. Detector (new, default): good segments hold steady across sizes, so keep
  // the middle size of the longest run where the group count stays the same (2+ groups) - that is the last stable shape
  // before it turns into a blob. Old detector: the first size where the biggest group suddenly grows by jumpT.
  // Combine (off by default): try merging each group with its nearest group and keep a merge only if it raises the
  // self-grade. It rescues rings but also merges real blobs, so it is a switch, not the default.
  const n = P.length, R = [];
  for(let c=.5; c<=5.001; c+=.25){
    const L = beanPeaks(P,k,c,bend), sz = {}; L.forEach(v => sz[v] = (sz[v]||0) + 1);
    const K = Object.values(sz).filter(v => v >= Math.max(3, .03*n)).length;
    R.push({c: +c.toFixed(2), L, K, share: Math.max(...Object.values(sz)) / n, view: PEAKVIEW});
    if(R[R.length-1].share > .999) break;
  }
  let at = R.length - 1;
  if(oldDetect){ for(let i=0;i+1<R.length;i++) if(R[i+1].share - R[i].share >= jumpT){ at = i; break; } }
  else { let best = null, i = 0;
    while(i < R.length){ let j = i; while(j+1 < R.length && R[j+1].K === R[i].K) j++; if(R[i].K >= 2 && (!best || j-i > best[1]-best[0])) best = [i,j]; i = j+1; }
    if(best) at = Math.floor((best[0]+best[1])/2); }
  let L = R[at].L.slice(); const merges = [];
  if(combine){
    const D = P.map(a => P.map(b => Math.sqrt(d2(a,b)))); let grade = selfGrade(P, L).grade;
    for(let round=0; round<30; round++){
      const ids = [...new Set(L)]; if(ids.length < 2) break; let bestTry = null;
      for(const g of ids){ let nb = -1, bd = Infinity;
        for(let i=0;i<n;i++) if(L[i] === g) for(let j=0;j<n;j++) if(L[j] !== g && D[i][j] < bd){ bd = D[i][j]; nb = L[j]; }
        if(nb < 0) continue; const T = L.map(v => v === g ? nb : v), gr = selfGrade(P, T).grade;
        if(gr > grade + 1e-9 && (!bestTry || gr > bestTry.gr)) bestTry = {T, gr, g, nb}; }
      if(!bestTry) break; L = bestTry.T; grade = bestTry.gr; merges.push([bestTry.g, bestTry.nb]);
    }
  }
  PEAKVIEW = R[at].view; ASHER = {saved: R[at].c, groupsBefore: R[at].K, merges: merges.length, counts: R.map(r => r.c + ":" + r.K).join(" ")};
  return L;
}
function asherSettle(P,k,bend,shape,minG){
  // Asher's "first settle": grow the shape size 0.5, 0.75, ... and count the real groups (>= 3% of points) each time.
  // Stop at the FIRST size where either the count evens out (same count at this size and the next) or the count dips
  // (more groups -> fewer -> more again: this size is the bottom of the dip). Keep that size's groups.
  // shape 0 = beans, 1 = pull shapes, 2 = circles. minG: ignore settles with fewer groups than this.
  const n = P.length, R = [];
  for(let c=.5; c<=5.001; c+=.25){
    const L = shape === 1 ? pullPeaks(P,k,c,0,0,2,1,1) : shape === 2 ? pullPeaks(P,k,c,0,0,2,0,1) : beanPeaks(P,k,c,bend);
    const sz = {}; L.forEach(v => sz[v] = (sz[v]||0) + 1);
    R.push({c: +c.toFixed(2), L, K: Object.values(sz).filter(v => v >= Math.max(3, .03*n)).length, view: PEAKVIEW});
    if(R[R.length-1].K <= 1 && R.length > 2) break;
  }
  let at = -1, why = "never settled: kept the last size with 2+ groups";
  for(let i=0;i<R.length;i++){
    if(R[i].K < minG) continue;
    if(i+1 < R.length && R[i+1].K === R[i].K){ at = i; why = "evened out"; break; }
    if(i > 0 && i+1 < R.length && R[i-1].K > R[i].K && R[i+1].K > R[i].K){ at = i; why = "dip (more → fewer → more)"; break; }
  }
  if(at < 0){ at = R.length - 1; while(at > 0 && R[at].K < Math.max(2, minG)) at--; }
  PEAKVIEW = R[at].view; SETTLE = {size: R[at].c, K: R[at].K, why, counts: R.map(r => r.c + ":" + r.K).join(" ")};
  return R[at].L;
}
function groupBlobs(P,L,F,W){
  // Asher's group blobs: every point of a group spreads a soft "presence" over a small area sized by its distance to
  // its 7th neighbour. With beans (F given) that area has the point's bean shape - turned and bent like its bean. It
  // fades out mostly through the bean's short ends: long and soft along the bean's direction (a predicted continuation
  // of where the group was heading), tighter along the bean's long sides. Without beans it is round.
  // Solid colour where the presence is at least half of the group's typical level at its own points; outside that it
  // fades. Returns a W x W RGBA image of the picture.
  const n = P.length, img = new Uint8ClampedArray(W*W*4), ids = [...new Set(L.filter(v => v >= 0))], gi = {};
  ids.forEach((g,t) => gi[g] = t);
  const r7 = P.map((p,i) => { const d = P.map(q => Math.sqrt(d2(p,q))).sort((a,b) => a-b); return 1.5*d[Math.min(7, n-1)] + 1e-9; });
  const hex = c => [parseInt(c.slice(1,3),16), parseInt(c.slice(3,5),16), parseInt(c.slice(5,7),16)];
  const K = ids.length, field = new Float32Array(W*W*K);
  for(let j=0;j<n;j++){
    if(L[j] < 0) continue; const t = gi[L[j]], px = P[j][0], py = P[j][1], f = F ? F[j] : null, r = r7[j];
    const al = f ? f.al : 1, be = f ? f.be : 1, reach = 3*Math.max(al*2.6, be)*r;
    const x0 = Math.max(0, Math.floor((px-reach)*W)), x1 = Math.min(W-1, Math.ceil((px+reach)*W));
    const y0 = Math.max(0, Math.floor((py-reach)*W)), y1 = Math.min(W-1, Math.ceil((py+reach)*W));
    for(let yy=y0; yy<=y1; yy++) for(let xx=x0; xx<=x1; xx++){
      const dx = (xx+.5)/W - px, dy = (yy+.5)/W - py; let q;
      if(f){ const u = dx*f.ex[0] + dy*f.ex[1], w = dx*f.ey[0] + dy*f.ey[1], bendW = w - f.a*u*u;
        q = (u/(al*2.6*r))**2 + 2.2*(bendW/(be*r))**2; }   // long soft fade out of the tips, tighter along the long sides
      else q = (dx*dx + dy*dy) / (r*r);
      if(q < 9) field[(yy*W + xx)*K + t] += Math.exp(-q);
    }
  }
  // each group's typical presence at its own points
  const core = new Float32Array(K), cnt = new Float32Array(K), vals = ids.map(() => []);
  for(let j=0;j<n;j++){ if(L[j] < 0) continue; const xx = Math.min(W-1, Math.floor(P[j][0]*W)), yy = Math.min(W-1, Math.floor(P[j][1]*W)); vals[gi[L[j]]].push(field[(yy*W + xx)*K + gi[L[j]]]); }
  vals.forEach((v,t) => { v.sort((a,b) => a-b); core[t] = v.length ? v[Math.floor(v.length/2)] : 1; });
  for(let p=0;p<W*W;p++){
    let best = -1, bv = 0; for(let t=0;t<K;t++){ const v = field[p*K + t] / (.5*core[t] || 1); if(v > bv){ bv = v; best = t; } }
    if(best < 0 || bv < .03) continue;
    const [r,g,b] = hex(PAL[ids[best] % PAL.length]), a = bv >= 1 ? .42 : .42*Math.pow(bv, 1.3);
    img[p*4] = r; img[p*4+1] = g; img[p*4+2] = b; img[p*4+3] = Math.round(a*255);
  }
  return img;
}
function ari(a,b){
  const n = a.length; if(n < 2) return 0; const key = new Map(), ra = new Map(), rb = new Map();
  for(let i=0;i<n;i++){ const k = a[i]+"|"+b[i]; key.set(k,(key.get(k)||0)+1); ra.set(a[i],(ra.get(a[i])||0)+1); rb.set(b[i],(rb.get(b[i])||0)+1); }
  const c2 = x => x*(x-1)/2; let s = 0, sa = 0, sb = 0; key.forEach(v => s += c2(v)); ra.forEach(v => sa += c2(v)); rb.forEach(v => sb += c2(v));
  const e = sa*sb/c2(n), mx = (sa+sb)/2; return mx === e ? 0 : (s - e)/(mx - e);
}
function gmm(P,k){
  const n = P.length; let L = kmeans(P,k,3);
  let mu = [], cov = [], w = [];
  const fit = R => { mu = []; cov = []; w = [];
    for(let j=0;j<k;j++){ let s=0,mx=0,my=0; for(let i=0;i<n;i++){ s+=R[i][j]; mx+=R[i][j]*P[i][0]; my+=R[i][j]*P[i][1]; } s = Math.max(s,1e-9); mx/=s; my/=s;
      let a=0,b=0,c=0; for(let i=0;i<n;i++){ const dx=P[i][0]-mx, dy=P[i][1]-my; a+=R[i][j]*dx*dx; b+=R[i][j]*dx*dy; c+=R[i][j]*dy*dy; }
      mu.push([mx,my]); cov.push([a/s+1e-5, b/s, c/s+1e-5]); w.push(s/n); } };
  const logp = (p,j) => { const [a,b,c] = cov[j], det = a*c-b*b, dx = p[0]-mu[j][0], dy = p[1]-mu[j][1]; return Math.log(w[j]+1e-12) - Math.log(2*Math.PI) - .5*Math.log(det) - .5*(c*dx*dx - 2*b*dx*dy + a*dy*dy)/det; };
  let R = P.map((_,i) => { const r = new Array(k).fill(0); r[L[i]] = 1; return r; }); fit(R); let ll = 0;
  for(let it=0; it<80; it++){
    ll = 0; R = P.map(p => { const lp = []; for(let j=0;j<k;j++) lp.push(logp(p,j)); const m = Math.max(...lp); const e = lp.map(x => Math.exp(x-m)); const s = e.reduce((a,b)=>a+b,0); ll += m + Math.log(s); return e.map(x => x/s); });
    fit(R);
  }
  return {L: R.map(r => r.indexOf(Math.max(...r))), bic: -2*ll + (6*k-1)*Math.log(n)};
}
function dbscan(P,eps,min){
  const n = P.length, L = new Array(n).fill(-2), e2 = eps*eps; let c = 0;
  const nb = i => { const o = []; for(let j=0;j<n;j++) if(d2(P[i],P[j]) <= e2) o.push(j); return o; };
  for(let i=0;i<n;i++){ if(L[i] !== -2) continue; const N = nb(i); if(N.length < min){ L[i] = -1; continue; }
    L[i] = c; const q = N.slice();
    while(q.length){ const j = q.pop(); if(L[j] === -1) L[j] = c; if(L[j] !== -2) continue; L[j] = c; const M2 = nb(j); if(M2.length >= min) q.push(...M2); }
    c++; }
  return L;
}
function adaptiveDbscan(P,k,c,m){
  // Asher's idea: radius_i = c * distance to the k-th nearest neighbour; link i-j only if d <= min(radius_i, radius_j)
  const n = P.length, D = P.map(p => P.map(q => Math.sqrt(d2(p,q))));
  const eps = D.map(r => { const s = Float64Array.from(r).sort(); return c * s[Math.min(k, n-1)]; });
  const nb = D.map((r,i) => { const o = []; for(let j=0;j<n;j++) if(j !== i && r[j] <= Math.min(eps[i], eps[j])) o.push(j); return o; });
  const core = nb.map(o => o.length >= m), L = new Array(n).fill(-1); let g = 0;
  for(let i=0;i<n;i++){ if(!core[i] || L[i] >= 0) continue; L[i] = g; const q = [i];
    while(q.length){ const a = q.pop(); for(const b of nb[a]){ if(L[b] >= 0) continue; L[b] = g; if(core[b]) q.push(b); } } g++; }
  return L;
}
function overlapPeaks(P,k,c,q,useKm,st=0){
  // Asher's idea: every point gets a shape: size = c * distance to its k-th neighbour; shape = an oval stretched the
  // way its k neighbours spread (their 2x2 spread matrix, made area-preserving; st = 0 circle .. 1 full oval).
  // Density = how many shapes cover a point; peak = no denser point inside its own shape; climb to the nearest denser point.
  const n = P.length, D = P.map(p => P.map(r => Math.sqrt(d2(p,r))));
  const R = new Array(n), INV = new Array(n), SH = new Array(n);
  for(let j=0;j<n;j++){
    const nb = [...Array(n).keys()].filter(i => i !== j).sort((a,b) => D[j][a] - D[j][b]).slice(0, Math.min(k, n-1));
    R[j] = c * D[j][nb[nb.length-1]];
    const pts = [j, ...nb]; let mx = 0, my = 0; pts.forEach(i => { mx += P[i][0]; my += P[i][1]; }); mx /= pts.length; my /= pts.length;
    let a = 0, b = 0, cc = 0; pts.forEach(i => { const dx = P[i][0]-mx, dy = P[i][1]-my; a += dx*dx; b += dx*dy; cc += dy*dy; });
    const reg = .05*(a+cc)/2 + 1e-12; a += reg; cc += reg;
    let det = a*cc - b*b; const sq = Math.sqrt(Math.max(det, 1e-24)); a /= sq; b /= sq; cc /= sq;          // shape only (area 1)
    a = (1-st) + st*a; b = st*b; cc = (1-st) + st*cc;
    det = a*cc - b*b; const s2 = Math.sqrt(det); a /= s2; b /= s2; cc /= s2;
    INV[j] = [cc, -b, a];                                                                                    // inverse (det 1)
    const tr = (a+cc)/2, dd = Math.sqrt(((a-cc)/2)**2 + b*b);
    SH[j] = {rx: R[j]*Math.sqrt(tr+dd), ry: R[j]*Math.sqrt(Math.max(tr-dd,1e-9)), th: .5*Math.atan2(2*b, a-cc)};
  }
  const md = (j,i) => { const dx = P[i][0]-P[j][0], dy = P[i][1]-P[j][1], v = INV[j]; return v[0]*dx*dx + 2*v[1]*dx*dy + v[2]*dy*dy; };  // squared, in j's oval
  const cov = P.map((_,i) => { let t = 0; for(let j=0;j<n;j++) if(md(j,i) <= R[j]*R[j]) t++; return t; });
  const cut = [...cov].sort((a,b) => a-b)[Math.min(n-1, Math.floor(q*n))];
  const parent = new Array(n).fill(-1), peak = new Array(n).fill(false);
  for(let i=0;i<n;i++){ let b = -1, bd = Infinity; for(let j=0;j<n;j++){ const hi = cov[j] > cov[i] || (cov[j] === cov[i] && j < i); if(hi){ const d = md(i,j); if(d < bd){ bd = d; b = j; } } }
    parent[i] = b; peak[i] = b < 0 || (bd > R[i]*R[i] && cov[i] >= cut); }
  const peaks = [...Array(n).keys()].filter(i => peak[i]);
  PEAKVIEW = {shapes: SH, peaks};
  if(useKm){
    if(peaks.length < 2) return new Array(n).fill(0);
    let C = peaks.map(i => P[i].slice()), L = new Array(n).fill(0);
    for(let it=0; it<60; it++){ L = P.map(p => { let b = 0, bd = Infinity; C.forEach((cc,j) => { const d = d2(p,cc); if(d < bd){ bd = d; b = j; } }); return b; });
      const S = C.map(() => [0,0,0]); P.forEach((p,i) => { S[L[i]][0] += p[0]; S[L[i]][1] += p[1]; S[L[i]][2]++; }); S.forEach((s,j) => { if(s[2]) C[j] = [s[0]/s[2], s[1]/s[2]]; }); }
    return L;
  }
  const order = [...Array(n).keys()].sort((a,b) => cov[b] - cov[a] || a - b), L = new Array(n).fill(-1); let g = 0;
  for(const i of order) L[i] = (peak[i] || L[parent[i]] < 0) ? g++ : L[parent[i]];
  return L;
}
function linkageCuts(P,method,kLo){
  // one pass down to kLo groups; snapshot the labels at every K from max(12, kLo) down to kLo
  const n = P.length; let D = []; for(let i=0;i<n;i++){ D.push(new Float64Array(n)); for(let j=0;j<n;j++) D[i][j] = method === "ward" ? d2(P[i],P[j]) : Math.sqrt(d2(P[i],P[j])); }
  const size = new Array(n).fill(1), alive = new Array(n).fill(true), par = [...Array(n).keys()], cuts = {};
  const root = i => { while(par[i] !== i) i = par[i]; return i; };
  const snap = () => { const ids = {}; return P.map((_,i) => { const r = root(i); if(!(r in ids)) ids[r] = Object.keys(ids).length; return ids[r]; }); };
  const top = Math.max(12, kLo);
  let groups = n; if(groups <= top) cuts[groups] = snap();
  while(groups > kLo){
    let bi = -1, bj = -1, bd = Infinity;
    for(let i=0;i<n;i++) if(alive[i]){ const Di = D[i]; for(let j=i+1;j<n;j++) if(alive[j] && Di[j] < bd){ bd = Di[j]; bi = i; bj = j; } }
    for(let m=0;m<n;m++){ if(!alive[m] || m === bi || m === bj) continue;
      let v; const a = size[bi], b = size[bj], c = size[m];
      if(method === "single") v = Math.min(D[bi][m], D[bj][m]);
      else if(method === "average") v = (a*D[bi][m] + b*D[bj][m]) / (a+b);
      else v = ((a+c)*D[bi][m] + (b+c)*D[bj][m] - c*bd) / (a+b+c);
      D[bi][m] = D[m][bi] = v; }
    size[bi] += size[bj]; alive[bj] = false; par[bj] = bi; groups--;
    if(groups <= top) cuts[groups] = snap();
  }
  return cuts;
}
function linkage(P,k,method){ return linkageCuts(P,method,Math.max(1,Math.min(k,P.length)))[Math.min(k,P.length)]; }
function wardAuto(P){ const cuts = linkageCuts(P,"ward",2); let best = null; for(let k=2;k<=10;k++){ if(!cuts[k]) continue; const s = silhouette(P,cuts[k]); if(!best || s > best.s) best = {s, L:cuts[k]}; } return best ? best.L : cuts[2]; }
function knn(P,nn){ const n = P.length, W = []; for(let i=0;i<n;i++) W.push(new Float64Array(n)); for(let i=0;i<n;i++){ const o = [...Array(n).keys()].filter(j => j!==i).sort((a,b) => d2(P[i],P[a]) - d2(P[i],P[b])).slice(0,nn); o.forEach(j => { W[i][j] = 1; W[j][i] = 1; }); } return W; }
function spectral(P,k,nn,auto){
  // top eigenvectors of the normalised neighbour graph: square (I + D^-1/2 W D^-1/2)/2 five times (power 32), then subspace iteration
  const n = P.length, W = knn(P,nn), dg = W.map(r => 1/Math.sqrt(r.reduce((a,b)=>a+b,0)+1e-12));
  let A = new Float64Array(n*n);
  for(let i=0;i<n;i++) for(let j=0;j<n;j++) A[i*n+j] = (W[i][j]*dg[i]*dg[j] + (i===j ? 1 : 0)) / 2;
  const A1 = A.slice();
  const mul = (X,Y) => { const Z = new Float64Array(n*n); for(let i=0;i<n;i++){ const zi = i*n; for(let t=0;t<n;t++){ const x = X[zi+t]; if(x === 0) continue; const yt = t*n; for(let j=0;j<n;j++) Z[zi+j] += x*Y[yt+j]; } } return Z; };
  for(let p=0;p<5;p++) A = mul(A,A);
  const kk = auto ? 12 : k, r = rng(5);
  let V = Array.from({length:kk}, () => Float64Array.from({length:n}, () => r.n()));
  const mv = (X,v) => { const o = new Float64Array(n); for(let i=0;i<n;i++){ let s = 0; const zi = i*n; for(let j=0;j<n;j++) s += X[zi+j]*v[j]; o[i] = s; } return o; };
  const orth = () => { for(let a=0;a<kk;a++){ for(let b=0;b<a;b++){ let dt = 0; for(let i=0;i<n;i++) dt += V[a][i]*V[b][i]; for(let i=0;i<n;i++) V[a][i] -= dt*V[b][i]; } let nr = 0; for(let i=0;i<n;i++) nr += V[a][i]*V[a][i]; nr = Math.sqrt(nr) || 1; for(let i=0;i<n;i++) V[a][i] /= nr; } };
  orth();
  for(let it=0; it<40; it++){ V = V.map(v => mv(A,v)); orth(); }
  const ev = V.map(v => { const o = mv(A1,v); let s = 0; for(let i=0;i<n;i++) s += o[i]*v[i]; return 2*s - 1; });   // eigenvalues of D^-1/2 W D^-1/2
  if(auto){ let bk = 2, bg = -1; for(let j=2;j<=Math.min(10,kk-1);j++){ const g = ev[j-1] - ev[j]; if(g > bg){ bg = g; bk = j; } } k = bk; }
  const U = P.map((_,i) => { const u = V.slice(0,k).map(v => v[i]); const nr = Math.sqrt(u.reduce((s,x)=>s+x*x,0)) || 1; return u.map(x => x/nr); });
  // k-means in k dims, k-means++ starts, best of 4
  const dd = (a,b) => a.reduce((s,x,t) => s + (x-b[t])**2, 0), r2 = rng(9); let best = null;
  for(let rep=0; rep<4; rep++){
    const C = [U[Math.floor(r2.u()*n)].slice()];
    while(C.length < k){ const ds = U.map(u => Math.min(...C.map(c => dd(u,c)))); let t = r2.u()*ds.reduce((a,b)=>a+b,0), i = 0; while(t > ds[i] && i < n-1){ t -= ds[i]; i++; } C.push(U[i].slice()); }
    let L = new Array(n).fill(0);
    for(let it=0; it<50; it++){ L = U.map(u => { let b = 0, bd = Infinity; C.forEach((c,j) => { const d = dd(u,c); if(d < bd){ bd = d; b = j; } }); return b; });
      for(let j=0;j<k;j++){ const m = U.filter((_,i) => L[i] === j); if(m.length) C[j] = C[j].map((_,t) => m.reduce((s,u) => s+u[t], 0)/m.length); } }
    const sse = U.reduce((a,u,i) => a + dd(u, C[L[i]]), 0);
    if(!best || sse < best.sse) best = {sse, L};
  }
  return best.L;
}
function louvain(P,nn){
  const W0 = knn(P,nn); let n = P.length;
  let adj = W0.map(r => { const m = new Map(); r.forEach((v,j) => { if(v) m.set(j, v); }); return m; });
  let member = [...Array(n).keys()];
  for(let level=0; level<6; level++){
    const deg = adj.map(m => [...m.values()].reduce((a,b)=>a+b,0)), m2 = deg.reduce((a,b)=>a+b,0);
    const com = [...Array(n).keys()], tot = deg.slice(); let moved = true, any = false, guard = 0;
    while(moved && guard++ < 20){ moved = false;
      for(let i=0;i<n;i++){ const ci = com[i]; tot[ci] -= deg[i]; const kin = new Map(); adj[i].forEach((w,j) => { if(j !== i) kin.set(com[j], (kin.get(com[j])||0) + w); });
        let best = ci, bg = (kin.get(ci)||0) - tot[ci]*deg[i]/m2;
        kin.forEach((w,c) => { const g = w - tot[c]*deg[i]/m2; if(g > bg + 1e-12){ bg = g; best = c; } });
        com[i] = best; tot[best] += deg[i]; if(best !== ci){ moved = true; any = true; } } }
    const ids = {}; const cid = com.map(c => (c in ids) ? ids[c] : (ids[c] = Object.keys(ids).length));
    member = member.map(c => cid[c]);
    if(!any) break;
    const nn2 = Object.keys(ids).length, na = Array.from({length:nn2}, () => new Map());
    adj.forEach((m,i) => m.forEach((w,j) => { const a = cid[i], b = cid[j]; na[a].set(b, (na[a].get(b)||0) + w); }));
    adj = na; n = nn2;
  }
  return member;
}
function meanshift(P,bw){
  const M2 = P.map(p => p.slice()), h2 = bw*bw;
  for(let it=0; it<40; it++) for(let i=0;i<M2.length;i++){ let sx=0, sy=0, sw=0; for(const q of P){ const w = Math.exp(-d2(M2[i],q)/(2*h2)); sx += w*q[0]; sy += w*q[1]; sw += w; } M2[i] = [sx/sw, sy/sw]; }
  const peaks = [], L = M2.map(m => { let j = peaks.findIndex(p => d2(p,m) < (bw/2)**2); if(j < 0){ peaks.push(m); j = peaks.length-1; } return j; });
  return L;
}
function plateauPull(P){
  // No-training auto settings: neighbours k = 1.5 x sqrt(points); then sweep the shape size and keep the size in the
  // middle of the longest stretch where the number of real groups (>= 2% of points) does not change. Groups that
  // survive many sizes are real (the same idea HDBSCAN uses).
  const n = P.length, k = Math.max(5, Math.min(n-1, Math.round(1.5*Math.sqrt(n)))), cs = [], counts = [], labs = [];
  for(let c=1; c<=4.001; c+=.25){ const L = pullPeaks(P,k,c,0,0,2,1,1); const sz = {}; L.forEach(v => sz[v] = (sz[v]||0) + 1);
    cs.push(c); labs.push(L); counts.push(Object.values(sz).filter(v => v >= Math.max(3, .02*n)).length); }
  let best = [0,0], i = 0;
  while(i < cs.length){ let j = i; while(j+1 < cs.length && counts[j+1] === counts[i]) j++; if(counts[i] >= 2 && j-i > best[1]-best[0]) best = [i,j]; i = j+1; }
  const pick = Math.floor((best[0]+best[1])/2);
  const L = pullPeaks(P,k,cs[pick],0,0,2,1,1);
  PLATEAU = {k, c: cs[pick], counts};
  return L;
}
module.exports = {rng, kmeans, silhouette, bestK, beanPeaks, pullPeaks, selfGrade, tuneSettings, runOn, asherMethod, asherSettle, groupBlobs, ari, gmm, dbscan, adaptiveDbscan, overlapPeaks, linkageCuts, linkage, wardAuto, knn, spectral, louvain, meanshift, plateauPull, d2, GEN, TUNE, PEAKVIEW, ASHER, SETTLE, PLATEAU, getPV: () => PEAKVIEW, getAsher: () => ASHER, getSettle: () => SETTLE};
