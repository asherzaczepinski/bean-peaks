// Bean peaks as the Bean Peaks site runs it, plus what the settings finder needs. One copy, used by the site
// (beansite/build.py embeds this file) and by the box (settings/gen.js), so both run the same maths.
const {rng, ari} = require("../merge/play.js");   // node-only


function beanStudy(P, o){
  const n = P.length, D = P.map(a => P.map(b => Math.hypot(a[0]-b[0], a[1]-b[1]))), F = [], NB = [];
  for(let j=0;j<n;j++){
    const nb = [...Array(n).keys()].filter(i => i !== j).sort((a,b) => D[j][a] - D[j][b]).slice(0, Math.min(o.k, n-1)); NB.push(nb);
    const base = o.rule === "mean" ? 1.4*nb.reduce((s,i) => s + D[j][i], 0)/nb.length : D[j][nb[nb.length-1]], R = o.c*base;
    let sxx = 0, sxy = 0, syy = 0; nb.forEach(i => { const dx = P[i][0]-P[j][0], dy = P[i][1]-P[j][1]; sxx += dx*dx; sxy += dx*dy; syy += dy*dy; });
    const th = .5*Math.atan2(2*sxy, sxx-syy), ex = [Math.cos(th), Math.sin(th)], ey = [-Math.sin(th), Math.cos(th)];
    const U = nb.map(i => (P[i][0]-P[j][0])*ex[0] + (P[i][1]-P[j][1])*ex[1]), W = nb.map(i => (P[i][0]-P[j][0])*ey[0] + (P[i][1]-P[j][1])*ey[1]);
    let s4 = 0, s2w = 0; U.forEach((u,t) => { s4 += u**4; s2w += u*u*W[t]; });
    const a = o.bend*(s4 > 0 ? s2w/s4 : 0), su = Math.sqrt(U.reduce((x,u) => x + u*u, 0)/U.length) + 1e-9;
    const sw = Math.sqrt(W.reduce((x,w,t) => x + (w - a*U[t]**2)**2, 0)/W.length) + o.floor*su;
    const al = Math.pow(su/sw, .5*o.stretch), be = 1/al;
    F.push({x: P[j][0], y: P[j][1], ex, ey, a, al, be, R, su, sw});
  }
  const bd = (j,i) => { const f = F[j], dx = P[i][0]-f.x, dy = P[i][1]-f.y, u = dx*f.ex[0]+dy*f.ex[1], w = dx*f.ey[0]+dy*f.ey[1];
    return Math.hypot(u/f.al, (w - f.a*u*u)/f.be)/f.R; };
  const cov = P.map((_,i) => { let t = 0; for(let j=0;j<n;j++){ const v = bd(j,i); if(o.dens === "soft"){ if(v < 1.5) t += Math.exp(-2*v*v); } else if(v <= 1) t++; } return t; });
  const parent = new Array(n).fill(-1), peak = new Array(n).fill(false);
  for(let i=0;i<n;i++){ let b = -1, bv = Infinity; for(let j=0;j<n;j++){ const hi = cov[j] > cov[i] || (cov[j] === cov[i] && j < i); if(hi){ const v = bd(i,j); if(v < bv){ bv = v; b = j; } } }
    parent[i] = b; peak[i] = b < 0 || bv > o.reach; }
  const order = [...Array(n).keys()].sort((a,b) => cov[b] - cov[a] || a - b), L = new Array(n).fill(-1); let g = 0;
  for(const i of order) L[i] = (peak[i] || L[parent[i]] < 0) ? g++ : L[parent[i]];
  if(o.minsize > 1){   // small groups join the group of their nearest point in a big group
    const sz = {}; L.forEach(v => sz[v] = (sz[v]||0) + 1);
    const big = i => sz[L[i]] >= o.minsize, L2 = L.slice();
    if(Object.values(sz).some(v => v >= o.minsize)) for(let i=0;i<n;i++) if(!big(i)){ let b = -1, bdd = Infinity; for(let j=0;j<n;j++) if(big(j) && D[i][j] < bdd){ bdd = D[i][j]; b = j; } L2[i] = L[b]; }
    const ids = new Map(); for(let i=0;i<n;i++){ if(!ids.has(L2[i])) ids.set(L2[i], ids.size); L2[i] = ids.get(L2[i]); } L.splice(0, n, ...L2);
  }
  const poly = F.map(f => { const o2 = [], Lh = f.al*f.R, T = f.be*f.R;
    for(let s=0;s<=24;s++){ const u = -Lh + 2*Lh*s/24, w = f.a*u*u + T*Math.sqrt(Math.max(0, 1-(u/Lh)**2)); o2.push([f.x + u*f.ex[0] + w*f.ey[0], f.y + u*f.ex[1] + w*f.ey[1]]); }
    for(let s=24;s>=0;s--){ const u = -Lh + 2*Lh*s/24, w = f.a*u*u - T*Math.sqrt(Math.max(0, 1-(u/Lh)**2)); o2.push([f.x + u*f.ex[0] + w*f.ey[0], f.y + u*f.ex[1] + w*f.ey[1]]); }
    return o2; });
  return {L, F, NB, cov, parent, peak, peaks: [...Array(n).keys()].filter(i => peak[i]), poly, D};
}

// Size sweeper: the bean shapes depend only on k, bend, stretch and thickness; the size c just rescales every bean.
// So measure everything once, then the groups for any size come fast (for the size slider). Same answer as beanStudy.
function makeSweeper(P, o){
  const n = P.length, D = P.map(a => P.map(b => Math.hypot(a[0]-b[0], a[1]-b[1]))), F = [], B = [...Array(n)].map(() => new Float64Array(n));
  // "clump" rule (Asher, Dec 24): one size for every bean, measured where the points are packed tightest: the typical
  // distance to the m-th neighbour among the densest pct% of points
  const dm = D.map(r => r.slice().sort((x, y) => x - y)[Math.min(o.clumpK || 7, n-1)]).sort((x, y) => x - y);
  const top = dm.slice(0, Math.max(1, Math.ceil(n*(o.clumpPct || 25)/100))), clumpS = top[top.length >> 1];
  for(let j=0;j<n;j++){
    const nb = [...Array(n).keys()].filter(i => i !== j).sort((a,b) => D[j][a] - D[j][b]).slice(0, Math.min(o.k, n-1));
    const base = o.rule === "clump" ? clumpS : D[j][nb[nb.length-1]];
    let sxx = 0, sxy = 0, syy = 0; nb.forEach(i => { const dx = P[i][0]-P[j][0], dy = P[i][1]-P[j][1]; sxx += dx*dx; sxy += dx*dy; syy += dy*dy; });
    const th = .5*Math.atan2(2*sxy, sxx-syy), ex = [Math.cos(th), Math.sin(th)], ey = [-Math.sin(th), Math.cos(th)];
    const U = nb.map(i => (P[i][0]-P[j][0])*ex[0] + (P[i][1]-P[j][1])*ex[1]), W = nb.map(i => (P[i][0]-P[j][0])*ey[0] + (P[i][1]-P[j][1])*ey[1]);
    let s4 = 0, s2w = 0; U.forEach((u,t) => { s4 += u**4; s2w += u*u*W[t]; });
    const a = o.bend*(s4 > 0 ? s2w/s4 : 0), su = Math.sqrt(U.reduce((x,u) => x + u*u, 0)/U.length) + 1e-9;
    const sw = Math.sqrt(W.reduce((x,w,t) => x + (w - a*U[t]**2)**2, 0)/W.length) + o.floor*su;
    const al = Math.pow(su/sw, .5*o.stretch), be = 1/al;
    F.push({x: P[j][0], y: P[j][1], ex, ey, a, al, be, base, su, sw});
    for(let i=0;i<n;i++){ const dx = P[i][0]-P[j][0], dy = P[i][1]-P[j][1], u = dx*ex[0]+dy*ex[1], w = dx*ey[0]+dy*ey[1]; B[j][i] = Math.hypot(u/al, (w - a*u*u)/be)/base; }
  }
  const sweep = (c, coreFrac) => {
    const cov = new Array(n).fill(0); for(let j=0;j<n;j++){ const r = B[j]; for(let i=0;i<n;i++) if(r[i]/c <= 1) cov[i]++; }
    const parent = new Array(n).fill(-1), peak = new Array(n).fill(false);
    for(let i=0;i<n;i++){ const r = B[i]; let b = -1, bv = Infinity; for(let j=0;j<n;j++) if(cov[j] > cov[i] || (cov[j] === cov[i] && j < i)){ const v = r[j]/c; if(v < bv){ bv = v; b = j; } }
      parent[i] = b; peak[i] = b < 0 || bv > o.reach; }
    const order = [...Array(n).keys()].sort((a,b) => cov[b] - cov[a] || a - b); let L = new Array(n).fill(-1), g = 0, core = null;
    if(coreFrac > 0){
      // dense bean cores (Asher, Dec 24): instead of one peak point per group, the centre is the whole dense top of the
      // hill. A point is core if it is at least coreFrac as dense as the densest point inside its bean; core points
      // inside each other's beans link into one core region. Every other point climbs as before and joins the first
      // core region it reaches.
      core = new Array(n).fill(false);
      for(let i=0;i<n;i++){ let mx = cov[i]; const r = B[i]; for(let j=0;j<n;j++) if(r[j]/c <= 1 && cov[j] > mx) mx = cov[j]; core[i] = peak[i] || cov[i] >= coreFrac*mx; }
      const cp = [...Array(n).keys()], cf = x => { while(cp[x] !== x){ cp[x] = cp[cp[x]]; x = cp[x]; } return x; };
      for(let i=0;i<n;i++) if(core[i]) for(let j=i+1;j<n;j++) if(core[j] && (B[i][j]/c <= 1 || B[j][i]/c <= 1)) cp[cf(i)] = cf(j);
      const ids = new Map(), up = i => { let x = i, guard = 0; while(!core[x] && parent[x] >= 0 && guard++ < n) x = parent[x]; return x; };
      for(let i=0;i<n;i++){ const r = cf(up(i)); if(!ids.has(r)) ids.set(r, ids.size); L[i] = ids.get(r); }
    } else for(const i of order) L[i] = (peak[i] || L[parent[i]] < 0) ? g++ : L[parent[i]];
    if(o.minsize > 1) L = joinSmall(L, D, o.minsize);
    return {L, F: F.map(f => ({...f, R: c*f.base})), cov, core, peaks: [...Array(n).keys()].filter(i => peak[i])};
  };
  sweep.clumpS = clumpS; sweep.D = D; return sweep;
}

// Grow with a gap stop (Asher, Dec 24): let the size grow step by step. Whenever growing would join two groups,
// measure the spacing between them (closest points) against the smaller group's width (across its narrow direction).
// If the gap is bigger than ratio x that width, those two never join; everything else keeps growing.
// Returns the groups at every size in `sizes` (ascending), so one pass gives the whole curve.
function growLabels(P, sw, sizes, ratio, cross, ends){
  const n = P.length, D = sw.D, par = [...Array(n).keys()], find = x => { while(par[x] !== x){ par[x] = par[par[x]]; x = par[x]; } return x; };
  const r7 = D.map(r => r.slice().sort((a, b) => a - b)[Math.min(7, n-1)]);
  const width = members => {   // full width across the narrow direction (4 sd), at least two local spacings
    const m = members.length; let mx = 0, my = 0; members.forEach(i => { mx += P[i][0]; my += P[i][1]; }); mx /= m; my /= m;
    let a = 0, b = 0, c = 0; members.forEach(i => { const dx = P[i][0]-mx, dy = P[i][1]-my; a += dx*dx; b += dx*dy; c += dy*dy; }); a /= m; b /= m; c /= m;
    const lmin = (a + c)/2 - Math.sqrt(((a - c)/2)**2 + b*b), sp = members.map(i => r7[i]).sort((x, y) => x - y)[m >> 1];
    return Math.max(4*Math.sqrt(Math.max(0, lmin)), 2*sp); };
  // "no reaching across" (Asher, Dec 24): a merged group may not have a straight line between two of its points that
  // cuts through another group. Checked on up to 10 x 10 sample lines between the two groups; a line cuts through a
  // group (3+ points) when 2+ of its points lie within half their local spacing of the line's middle 90%.
  // only for far-off joins: groups that are next to each other (gap within 2 local spacings) are never checked
  const spacing = m => m.map(i => r7[i]).sort((x, y) => x - y)[m.length >> 1];
  const cutsThrough = (ma, mb, ra, rb) => {
    const sample = m => m.length <= 10 ? m : [...Array(10)].map((_, q) => m[Math.floor(q*m.length/10)]);
    const csz = new Map(); for(let i=0;i<n;i++){ const r = find(i); csz.set(r, (csz.get(r) || 0) + 1); }
    const others = []; for(let i=0;i<n;i++){ const r = find(i); if(r !== ra && r !== rb && csz.get(r) >= 3) others.push(i); }
    if(!others.length) return false;
    for(const i of sample(ma)) for(const j of sample(mb)){
      const ax = P[i][0], ay = P[i][1], dx = P[j][0]-ax, dy = P[j][1]-ay, L2 = dx*dx + dy*dy; if(L2 === 0) continue;
      const hit = new Map();
      for(const q of others){ const t = ((P[q][0]-ax)*dx + (P[q][1]-ay)*dy)/L2; if(t < .05 || t > .95) continue;
        const ex = ax + t*dx - P[q][0], ey = ay + t*dy - P[q][1];
        if(ex*ex + ey*ey <= (.5*r7[q])**2){ const r = find(q), h = (hit.get(r) || 0) + 1; if(h >= 2) return true; hit.set(r, h); } } }
    return false; };
  // end to end (Asher, Dec 24): a group's centre line is a gentle curve w = a u^2 + b u + c along its main direction.
  // Carry that same curve on past each end, at the group's own thickness (plus a little slack that grows with
  // distance). Two stretched groups may join only if each one's continuation reaches the other (they face each other
  // along the curve). A round group has no ends: it can be joined by a stretched group whose end points at it.
  const shapeOf = m => {
    const k = m.length; if(k < 8) return null;
    let mx = 0, my = 0; m.forEach(i => { mx += P[i][0]; my += P[i][1]; }); mx /= k; my /= k;
    let sa = 0, sb = 0, sc = 0; m.forEach(i => { const dx = P[i][0]-mx, dy = P[i][1]-my; sa += dx*dx; sb += dx*dy; sc += dy*dy; });
    const th = .5*Math.atan2(2*sb, sa - sc), ex = [Math.cos(th), Math.sin(th)], ey = [-Math.sin(th), Math.cos(th)];
    const U = m.map(i => (P[i][0]-mx)*ex[0] + (P[i][1]-my)*ex[1]), W = m.map(i => (P[i][0]-mx)*ey[0] + (P[i][1]-my)*ey[1]);
    // least squares w = a u^2 + b u + c
    let S = [0,0,0,0,0], T = [0,0,0]; U.forEach((u, q) => { const w = W[q]; S[0] += 1; S[1] += u; S[2] += u*u; S[3] += u*u*u; S[4] += u*u*u*u; T[0] += w; T[1] += u*w; T[2] += u*u*w; });
    const M = [[S[4],S[3],S[2]],[S[3],S[2],S[1]],[S[2],S[1],S[0]]], det = A => A[0][0]*(A[1][1]*A[2][2]-A[1][2]*A[2][1]) - A[0][1]*(A[1][0]*A[2][2]-A[1][2]*A[2][0]) + A[0][2]*(A[1][0]*A[2][1]-A[1][1]*A[2][0]);
    const D0 = det(M); if(Math.abs(D0) < 1e-18) return null;
    const col = (A, j, v) => A.map((r, i) => r.map((x, jj) => jj === j ? v[i] : x)), rhs = [T[2], T[1], T[0]];
    const ca = det(col(M, 0, rhs))/D0, cb = det(col(M, 1, rhs))/D0, cc = det(col(M, 2, rhs))/D0;
    const res = Math.sqrt(U.reduce((s2, u, q) => s2 + (W[q] - (ca*u*u + cb*u + cc))**2, 0)/k), su = Math.sqrt(U.reduce((s2, u) => s2 + u*u, 0)/k);
    const us = U.slice().sort((x, y) => x - y), lo = us[Math.floor(.05*(k-1))], hi = us[Math.ceil(.95*(k-1))];
    const sp = spacing(m), half = Math.max(2*res, sp);
    return {mx, my, ex, ey, ca, cb, cc, lo, hi, half, len: hi - lo, round: su < 1.8*Math.max(res, 1e-9)*1.0 || (hi - lo) < 3*half};
  };
  const inContinuation = (sh, q) => {   // is point q inside the curve carried on past one of sh's ends?
    const dx = P[q][0]-sh.mx, dy = P[q][1]-sh.my, u = dx*sh.ex[0] + dy*sh.ex[1], w = dx*sh.ey[0] + dy*sh.ey[1];
    const past = u > sh.hi ? u - sh.hi : u < sh.lo ? sh.lo - u : -1; if(past < 0 || past > 1.5*sh.len) return false;
    return Math.abs(w - (sh.ca*u*u + sh.cb*u + sh.cc)) <= sh.half + .75*r7[q]; };   // no angle slack: the curve must touch the point's area
  const reaches = (sh, other) => other.some(j => inContinuation(sh, j));   // the continued curve intersects the other group
  // a group's area = a disc of 0.75 x local spacing around each of its points; overlapping areas may always join
  const overlap = (ma, mb) => ma.some(i => mb.some(j => D[i][j] <= .75*(r7[i] + r7[j])));
  const endToEnd = (ma, mb) => {
    if(overlap(ma, mb)) return true;
    const A = shapeOf(ma), B = shapeOf(mb), ta = A && !A.round, tb = B && !B.round;
    if(!ta && !tb) return true;   // two round groups: no ends to line up, the gap stop decides
    if(ta && tb) return reaches(A, mb) && reaches(B, ma);
    return ta ? reaches(A, mb) : reaches(B, ma); };
  const first = sw(sizes[0]).L, rep = {}; first.forEach((g, i) => { if(rep[g] == null) rep[g] = i; else par[find(i)] = find(rep[g]); });
  const blocked = new Set(), out = [];
  for(const c of sizes){
    const L = sw(c).L, byNew = new Map();
    for(let i=0;i<n;i++){ const r = find(i); if(!byNew.has(L[i])) byNew.set(L[i], new Map()); const mm = byNew.get(L[i]); if(!mm.has(r)) mm.set(r, []); mm.get(r).push(i); }
    for(const mm of byNew.values()){ if(mm.size < 2) continue;
      const comps = [...mm.entries()], pairs = [];
      for(let a=0;a<comps.length;a++) for(let b=a+1;b<comps.length;b++){ let g = Infinity; for(const i of comps[a][1]) for(const j of comps[b][1]) if(D[i][j] < g) g = D[i][j]; pairs.push([g, comps[a][0], comps[b][0]]); }
      pairs.sort((x, y) => x[0] - y[0]);
      for(const [g, A, B] of pairs){ const ra = find(A), rb = find(B); if(ra === rb) continue; const key = Math.min(ra, rb) + "|" + Math.max(ra, rb); if(blocked.has(key)) continue;
        const ma = [], mb = []; for(let i=0;i<n;i++){ const r = find(i); if(r === ra) ma.push(i); else if(r === rb) mb.push(i); }
        if(g <= ratio*Math.min(width(ma), width(mb)) && !(cross && g > 2*Math.min(spacing(ma), spacing(mb)) && cutsThrough(ma, mb, ra, rb)) && !(ends && (ends === "all" || g > 2*Math.min(spacing(ma), spacing(mb))) && !endToEnd(ma, mb))) par[ra] = rb; else blocked.add(key); } }
    const ids = new Map(); out.push(P.map((_, i) => { const r = find(i); if(!ids.has(r)) ids.set(r, ids.size); return ids.get(r); }));
  }
  return out;
}

// Which answer to trust, without the true groups (Asher, Dec 24): DBCV (Moulavi et al. 2014), the density-based
// validity score. Each group's "sparseness" = the longest link inside it (minimum spanning tree on mutual
// reachability distance, ignoring the tips); its "separation" = the shortest link to any other group. Score per group
// (sep - sparse)/max(sep, sparse), averaged by size, from -1 to 1. Groups under 4 points count as noise (score 0).
// One group has no borders to check, so it gets -1: "everything is one group" is never trusted over a real split.
function dbcvScore(D, L, kc = 7){
  const n = L.length, by = new Map(); L.forEach((g, i) => { if(!by.has(g)) by.set(g, []); by.get(g).push(i); });
  const groups = [...by.values()].filter(m => m.length >= 4); if(groups.length < 2) return -1;
  const core = new Float64Array(n), inner = new Uint8Array(n), sparse = [];
  for(const m of groups){
    for(const i of m){ const d = m.filter(j => j !== i).map(j => D[i][j]).sort((x, y) => x - y); core[i] = d[Math.min(kc, d.length) - 1]; }
    const k = m.length, inT = new Uint8Array(k), best = new Float64Array(k).fill(Infinity), from = new Int32Array(k).fill(-1), deg = new Int32Array(k), E = []; best[0] = 0;
    for(let t=0;t<k;t++){ let u = -1, bv = Infinity; for(let q=0;q<k;q++) if(!inT[q] && best[q] < bv){ bv = best[q]; u = q; }
      inT[u] = 1; if(from[u] >= 0){ E.push([from[u], u, bv]); deg[from[u]]++; deg[u]++; }
      for(let q=0;q<k;q++) if(!inT[q]){ const a = m[u], b = m[q], w = Math.max(D[a][b], core[a], core[b]); if(w < best[q]){ best[q] = w; from[q] = u; } } }
    let mx = 0; for(const [a, b, w] of E) if(deg[a] > 1 && deg[b] > 1 && w > mx) mx = w;
    if(mx === 0) for(const [, , w] of E) mx = Math.max(mx, w);
    m.forEach((i, q) => inner[i] = deg[q] > 1 ? 1 : 0); sparse.push(mx); }
  let tot = 0;
  groups.forEach((m, gi) => { let sep = Infinity; const mi = m.filter(i => inner[i]), use = mi.length ? mi : m;
    groups.forEach((o, gj) => { if(gj === gi) return; const oi = o.filter(i => inner[i]), ou = oi.length ? oi : o;
      for(const a of use) for(const b of ou){ const w = Math.max(D[a][b], core[a], core[b]); if(w < sep) sep = w; } });
    tot += m.length*(sep - sparse[gi])/Math.max(sep, sparse[gi]); });
  return tot/n; }

// Asher's chooser (Dec 24): judge two answers by density, uniqueness of shape and the amount of density on the border.
// Cut the data into the pieces both answers agree on. For every two touching pieces (their points are near
// neighbours), measure
//   border:  for each point on the border, (distance to its 2nd nearest point on its own side / to its 2nd
//            nearest point across)^2, i.e. density across the border vs on its own side, median over the
//            points right at the border (closer half on each side); low = a real gap
//   density: the jump in density right at the border, border points on one side vs the other (a dense clump
//            beside a thin one = two groups; a blob that just thins out towards its edge has no jump, so it is one)
//   shape:   whether they are two different shapes: both stretched but pointing different ways, or side by side
//            (together they are much thicker than either one alone); one shape cut in two scores 0
// split evidence = 1 - (1 - gap)(1 - density)(1 - shape), gap = 1 - border (any one of the three can say "split").
// Across the shape (Asher, Dec 24): fit each piece's whole shape as a gentle curve and carry it on out of its two
// short ends (the matching curve, about straight ahead). If each of two stretched pieces sits in the other's
// continuation, directly opposite end to end (or a short piece sits straight ahead of a stretched one), it is one shape cut in two: the evidence says join (unless the border
// is nearly empty, border density under 0.1). Round pieces have no short ends to carry on, so they skip this.
// Each answer either keeps the two pieces apart or joins them; it scores when its choice agrees with the evidence,
// weighted by how many neighbour links cross that border and how sure the evidence is. Score = share it got right.
function shapeDensityPick(P, D, La, Lb, o = {}){
  const n = P.length, K = Math.min(o.k || 10, n - 1), tau = o.tau == null ? .5 : o.tau;
  const nb = D.map((r, i) => [...r.keys()].filter(j => j !== i).sort((x, y) => r[x] - r[y]).slice(0, K));
  const r7 = D.map((r, i) => r[nb[i][Math.min(6, K - 1)]]), dens = r7.map(x => 1/(x*x + 1e-12));   // 2-D density ~ 1 / (7th neighbour distance)^2
  const ids = new Map(), piece = P.map((_, i) => { const key = La[i] + "|" + Lb[i]; if(!ids.has(key)) ids.set(key, ids.size); return ids.get(key); });
  const mem = [...Array(ids.size)].map(() => []); piece.forEach((q, i) => mem[q].push(i));
  const med = a => { const b = a.slice().sort((x, y) => x - y); return b[b.length >> 1]; };
  const pca = m => { let mx = 0, my = 0; m.forEach(i => { mx += P[i][0]; my += P[i][1]; }); mx /= m.length; my /= m.length;
    let a = 0, b = 0, c = 0; m.forEach(i => { const dx = P[i][0]-mx, dy = P[i][1]-my; a += dx*dx; b += dx*dy; c += dy*dy; }); a /= m.length; b /= m.length; c /= m.length;
    const h = Math.sqrt(((a - c)/2)**2 + b*b), l1 = (a + c)/2 + h, l2 = Math.max((a + c)/2 - h, 1e-12);
    return {th: .5*Math.atan2(2*b, a - c), long: Math.sqrt(l1), thin: Math.sqrt(l2)}; };
  const pinfo = mem.map(m => ({d: med(m.map(i => dens[i])), sh: m.length >= 8 ? pca(m) : null}));
  // a piece's whole shape as a gentle curve w = a u^2 + b u + c along its long direction, with its thickness and ends
  const curveOf = m => { const k = m.length; if(k < 8) return null; const sh = pca(m); let mx = 0, my = 0; m.forEach(i => { mx += P[i][0]; my += P[i][1]; }); mx /= k; my /= k;
    const ex = [Math.cos(sh.th), Math.sin(sh.th)], ey = [-ex[1], ex[0]], U = m.map(i => (P[i][0]-mx)*ex[0] + (P[i][1]-my)*ex[1]), W = m.map(i => (P[i][0]-mx)*ey[0] + (P[i][1]-my)*ey[1]);
    const S = [0,0,0,0,0], T = [0,0,0]; U.forEach((u, q) => { const w = W[q]; S[0]++; S[1] += u; S[2] += u*u; S[3] += u**3; S[4] += u**4; T[0] += w; T[1] += u*w; T[2] += u*u*w; });
    const M = [[S[4],S[3],S[2]],[S[3],S[2],S[1]],[S[2],S[1],S[0]]], det = A => A[0][0]*(A[1][1]*A[2][2]-A[1][2]*A[2][1]) - A[0][1]*(A[1][0]*A[2][2]-A[1][2]*A[2][0]) + A[0][2]*(A[1][0]*A[2][1]-A[1][1]*A[2][0]);
    const D0 = det(M); if(Math.abs(D0) < 1e-18) return null; const col = (A, j, v) => A.map((r, i) => r.map((x, jj) => jj === j ? v[i] : x)), rhs = [T[2], T[1], T[0]];
    const ca = det(col(M, 0, rhs))/D0, cb = det(col(M, 1, rhs))/D0, cc = det(col(M, 2, rhs))/D0;
    const res = Math.sqrt(U.reduce((s2, u, q) => s2 + (W[q] - (ca*u*u + cb*u + cc))**2, 0)/k), us = U.slice().sort((x, y) => x - y);
    const lo = us[Math.floor(.05*(k-1))], hi = us[Math.ceil(.95*(k-1))], half = Math.max(2*res, med(m.map(i => r7[i])));
    return {mx, my, ex, ey, ca, cb, cc, lo, hi, half, len: hi - lo, round: hi - lo < 3*half}; };
  // blob to blob: carry this blob's band (its curve, its thickness, a little slack that grows with distance) on out of
  // its two short ends, up to its own length again; does that extension run into the other blob's body (the other
  // blob's own band between its ends)? 1 = yes. Sampled along the band's middle and both edges.
  const inBody = (cv, x, y) => { const dx = x - cv.mx, dy = y - cv.my, u = dx*cv.ex[0] + dy*cv.ex[1], w = dx*cv.ey[0] + dy*cv.ey[1];
    return u >= cv.lo && u <= cv.hi && Math.abs(w - (cv.ca*u*u + cv.cb*u + cv.cc)) <= cv.half; };
  const facing = (cv, ob) => { const at = u => [cv.mx + u*cv.ex[0] + (cv.ca*u*u + cv.cb*u + cv.cc)*cv.ey[0], cv.my + u*cv.ex[1] + (cv.ca*u*u + cv.cb*u + cv.cc)*cv.ey[1]];
    for(const end of [1, -1]) for(let t = 1; t <= 16; t++){ const past = cv.len*t/16, u = end > 0 ? cv.hi + past : cv.lo - past, [x, y] = at(u), wd = cv.half + .25*past;
      for(const off of [0, 1, -1]) if(inBody(ob, x + off*wd*cv.ey[0], y + off*wd*cv.ey[1])) return 1; }
    return 0; };
  const links = new Map();   // touching pieces: neighbour links that cross, and the border points on each side
  for(let i=0;i<n;i++) for(const j of nb[i]){ const a = piece[i], b = piece[j]; if(a === b) continue;
    const key = Math.min(a, b) + "|" + Math.max(a, b); if(!links.has(key)) links.set(key, {a: Math.min(a, b), b: Math.max(a, b), w: 0, pts: new Set(), side: [new Set(), new Set()]});
    const L = links.get(key); L.w++; L.pts.add(i); L.pts.add(j); L.side[a === L.a ? 0 : 1].add(i); L.side[b === L.a ? 0 : 1].add(j); }
  let ga = 0, gb = 0, tot = 0; const pairs = [];
  for(const L of links.values()){
    const A = pinfo[L.a], B = pinfo[L.b], splitA = La[mem[L.a][0]] !== La[mem[L.b][0]], splitB = Lb[mem[L.a][0]] !== Lb[mem[L.b][0]];
    if(splitA === splitB) continue;   // both answers agree here: nothing to choose
    const second = (i, m) => { let a = Infinity, b = Infinity; for(const q of m){ if(q === i) continue; const d = D[i][q]; if(d < a){ b = a; a = d; } else if(d < b) b = d; } return b; };
    // only the points right at the border: on each side, the closer half (by distance to the other piece)
    const atB = (pts, own, oth) => { const r = [...pts].map(i => [second(i, oth), second(i, own)]).sort((x, y) => x[0] - y[0]); return r.slice(0, Math.max(1, Math.ceil(r.length/2))).map(([a, b]) => (b/a)**2); };
    const border = Math.min(1, med(atB(L.side[0], mem[L.a], mem[L.b]).concat(atB(L.side[1], mem[L.b], mem[L.a])))), gap = 1 - border;
    const ba = med([...L.side[0]].map(i => dens[i])), bb = med([...L.side[1]].map(i => dens[i])), dd = L.side[0].size >= 3 && L.side[1].size >= 3 ? 1 - Math.min(ba, bb)/Math.max(ba, bb) : 0;
    let shape = 0;
    if(A.sh && B.sh){ const U = pca([...mem[L.a], ...mem[L.b]]), side = Math.max(0, Math.min(1, U.thin/Math.max(A.sh.thin, B.sh.thin) - 1));
      const ang = A.sh.long > 2*A.sh.thin && B.sh.long > 2*B.sh.thin ? Math.abs(Math.sin(A.sh.th - B.sh.th)) : 0; shape = Math.max(side, ang); }
    let line = 0;
    if(pinfo[L.a].cv === undefined) pinfo[L.a].cv = curveOf(mem[L.a]);
    if(pinfo[L.b].cv === undefined) pinfo[L.b].cv = curveOf(mem[L.b]);
    const ca = pinfo[L.a].cv, cb = pinfo[L.b].cv;
    const ta = ca && !ca.round, tb = cb && !cb.round;
    if(ta && tb){ const fa = facing(ca, cb), fb = facing(cb, ca); L.alm = Math.min(fa, fb); line = fa && fb ? 1 : 0; }
    else if(ta && cb){ L.alm = facing(ca, cb); line = L.alm; } else if(tb && ca){ L.alm = facing(cb, ca); line = L.alm; }   // a short blob straight ahead of a stretched one
    const ev = line && border >= .1 ? 0 : 1 - (1 - gap)*(1 - dd)*(1 - shape), w = L.w*Math.abs(ev - tau);
    const wantSplit = ev > tau; tot += w; if(splitA === wantSplit) ga += w; else gb += w;
    pairs.push({border, dd, shape, line, alm: L.alm, stm: L.stm, ev, w: L.w, splitA}); }
  return {sa: tot ? ga/tot : .5, sb: tot ? gb/tot : .5, pairs};
}

// Bean blobs (Asher, Dec 24): start from many small blobs (bean peaks at a small size, clump spacing), then treat every blob as
// one big bean of its own (its long direction, its bend as a gentle curve, its length between its ends, its
// thickness). Two blobs touch when one's bean, grown by one local spacing, reaches a point of the other. Each round,
// of all touching pairs, join the one whose joined bean changes the shape least:
//   thickness: the joined bean's thickness / the thicker part's (1 = one shape carrying on; side by side = much more)
//   dip:       a waist where they meet: the slice at the join is emptier or narrower than slices on both sides
//   change = thickness x (1 + dip)
// and keep going until nothing touches. Every round is kept, so you can watch it; the first round whose best join
// already changes the shape by more than o.limit is where it stops.
function beanOfBlob(P, m, sp){
  const k = m.length; let mx = 0, my = 0; m.forEach(i => { mx += P[i][0]; my += P[i][1]; }); mx /= k; my /= k;
  if(k < 5) return {mx, my, ex: [1, 0], ey: [0, 1], ca: 0, cb: 0, cc: 0, lo: 0, hi: 0, half: sp, len: 0};
  let a = 0, b = 0, c = 0; m.forEach(i => { const dx = P[i][0]-mx, dy = P[i][1]-my; a += dx*dx; b += dx*dy; c += dy*dy; });
  const th = .5*Math.atan2(2*b, a - c), ex = [Math.cos(th), Math.sin(th)], ey = [-ex[1], ex[0]];
  const U = m.map(i => (P[i][0]-mx)*ex[0] + (P[i][1]-my)*ex[1]), W = m.map(i => (P[i][0]-mx)*ey[0] + (P[i][1]-my)*ey[1]);
  const S = [0,0,0,0,0], T = [0,0,0]; U.forEach((u, q) => { const w = W[q]; S[0]++; S[1] += u; S[2] += u*u; S[3] += u**3; S[4] += u**4; T[0] += w; T[1] += u*w; T[2] += u*u*w; });
  const M = [[S[4],S[3],S[2]],[S[3],S[2],S[1]],[S[2],S[1],S[0]]], det = A => A[0][0]*(A[1][1]*A[2][2]-A[1][2]*A[2][1]) - A[0][1]*(A[1][0]*A[2][2]-A[1][2]*A[2][0]) + A[0][2]*(A[1][0]*A[2][1]-A[1][1]*A[2][0]);
  const D0 = det(M), col = (A, j, v) => A.map((r, i) => r.map((x, jj) => jj === j ? v[i] : x)), rhs = [T[2], T[1], T[0]];
  const [ca, cb, cc] = Math.abs(D0) < 1e-18 ? [0, 0, W.reduce((x, y) => x + y, 0)/k] : [0, 1, 2].map(j => det(col(M, j, rhs))/D0);
  const res = Math.sqrt(U.reduce((s2, u, q) => s2 + (W[q] - (ca*u*u + cb*u + cc))**2, 0)/k), us = U.slice().sort((x, y) => x - y);
  const lo = us[Math.floor(.05*(k-1))], hi = us[Math.ceil(.95*(k-1))];
  return {mx, my, ex, ey, ca, cb, cc, lo, hi, half: Math.max(2*res, sp), len: hi - lo, U, W}; }
function blobGrow(P, o = {}){
  const n = P.length, sw = makeSweeper(P, {k: o.k || 30, bend: 1, stretch: 1, floor: .15, reach: 1, minsize: 4, rule: o.rule || "clump", clumpPct: 25, clumpK: 7}), D = sw.D;
  const r7 = D.map(r => r.slice().sort((a, b) => a - b)[Math.min(7, n-1)]), med = a => { const b = a.slice().sort((x, y) => x - y); return b[b.length >> 1]; };
  const L0 = o.L0 || sw(o.start || .5, 0).L, mem = new Map(); L0.forEach((g, i) => { if(!mem.has(g)) mem.set(g, []); mem.get(g).push(i); });
  const spOf = m => med(m.map(i => r7[i])), bean = new Map(); for(const [g, m] of mem) bean.set(g, beanOfBlob(P, m, spOf(m)));
  const inBean = (bn, x, y, g) => { const dx = x - bn.mx, dy = y - bn.my, u = dx*bn.ex[0] + dy*bn.ex[1], w = dx*bn.ey[0] + dy*bn.ey[1];
    const past = Math.max(0, bn.lo - u, u - bn.hi), off = Math.abs(w - (bn.ca*u*u + bn.cb*u + bn.cc)), r = bn.half + g;
    return past*past + off*off <= r*r || (past === 0 && off <= r); };
  const touch = (a, b) => { const ma = mem.get(a), mb = mem.get(b), A = bean.get(a), B = bean.get(b), g = Math.min(spOf(ma), spOf(mb));
    return mb.some(i => inBean(A, P[i][0], P[i][1], g)) || ma.some(i => inBean(B, P[i][0], P[i][1], g)); };
  const score = (a, b) => { const ma = mem.get(a), mb = mem.get(b), m = ma.concat(mb), sp = spOf(m), J = beanOfBlob(P, m, sp), A = bean.get(a), B = bean.get(b);
    const thick = J.half/Math.max(A.half, B.half);
    // the join: where the two blobs' closest points meet, along the joined bean
    let bi = -1, bj = -1, bd = Infinity; for(const i of ma) for(const j of mb) if(D[i][j] < bd){ bd = D[i][j]; bi = i; bj = j; }
    // waist: slice the joined bean along its length; in each slice measure how many points and how wide they spread.
    // If the slice where the blobs meet is thinner or emptier than the widest/fullest slices on BOTH sides of it,
    // that is a waist: two shapes stuck together. One line carrying on, or one round blob made of pieces, has none.
    let dip = 0; if(J.U){ const uj = ((P[bi][0] + P[bj][0])/2 - J.mx)*J.ex[0] + ((P[bi][1] + P[bj][1])/2 - J.my)*J.ex[1], h = Math.max(sp, (J.hi - J.lo)/12);
      const R = J.U.map((u, q) => J.W[q] - (J.ca*u*u + J.cb*u + J.cc));
      const slice = u0 => { const r = []; J.U.forEach((u, q) => { if(Math.abs(u - u0) <= h/2) r.push(R[q]); });
        if(r.length < 3) return {c: r.length, w: 0}; const mu = r.reduce((x, y) => x + y, 0)/r.length; return {c: r.length, w: 2*Math.sqrt(r.reduce((x, y) => x + (y - mu)**2, 0)/r.length)}; };
      const at = slice(uj); let cl = 0, cr = 0, wl = 0, wr = 0;
      for(let u = J.lo; u <= J.hi; u += h/2){ if(Math.abs(u - uj) < h) continue; const q = slice(u); if(u < uj){ cl = Math.max(cl, q.c); wl = Math.max(wl, q.w); } else { cr = Math.max(cr, q.c); wr = Math.max(wr, q.w); } }
      const cdip = Math.min(cl, cr) > 0 ? 1 - at.c/Math.min(cl, cr) : 0, wdip = Math.min(wl, wr) > 0 ? 1 - at.w/Math.min(wl, wr) : 0;
      dip = Math.max(0, Math.min(1, Math.max(cdip, wdip))); }
    return {change: thick*(1 + dip), thick, dip}; };
  const cur = () => { const ids = new Map(), L = new Array(n); for(const [g, m] of mem){ ids.set(g, ids.size); for(const i of m) L[i] = ids.get(g); } return L; };
  const pairs = new Map(), key = (a, b) => a < b ? a + "|" + b : b + "|" + a;
  const dok = (a, b) => !o.dens || densityJoin(P, mem.get(a), mem.get(b), med(mem.get(a).concat(mem.get(b)).map(i => r7[i]))/2).change <= o.dens;
  const consider = a => { for(const b of mem.keys()) if(b !== a && touch(a, b) && dok(a, b)) pairs.set(key(a, b), {a: Math.min(a, b), b: Math.max(a, b), ...score(a, b)}); };
  for(const a of mem.keys()) for(const b of mem.keys()) if(a < b && touch(a, b) && dok(a, b)) pairs.set(key(a, b), {a, b, ...score(a, b)});
  const steps = [{L: cur(), change: 0, thick: 1, dip: 0, pair: null}], limit = o.limit || 1.5; let stop = -1;
  while(pairs.size){
    let best = null; for(const p of pairs.values()) if(!best || p.change < best.change) best = p;
    if(stop < 0 && best.change > limit) stop = steps.length - 1;
    const {a, b} = best, sizes = [mem.get(a).length, mem.get(b).length]; mem.set(a, mem.get(a).concat(mem.get(b))); mem.delete(b); bean.set(a, beanOfBlob(P, mem.get(a), spOf(mem.get(a)))); bean.delete(b);
    for(const k of [...pairs.keys()]){ const p = pairs.get(k); if(p.a === a || p.b === a || p.a === b || p.b === b) pairs.delete(k); }
    consider(a);
    steps.push({L: cur(), change: best.change, thick: best.thick, dip: best.dip, pair: [best.a, best.b], sizes}); }
  if(stop < 0) stop = steps.length - 1;
  return {steps, stop, D}; }

// Density check for a join (Asher, Dec 24): density = points / area, area = the group's outline (convex hull)
// padded by half a local spacing. If joining makes the area grow much faster than the points (an empty gap
// between them, or a dense clump joining a thin spread), the joined group is much less dense than one of the two.
// The join is refused when either group's density would change by more than `lim` times (either way).
// Area: the outline (default), or the ground the points cover ("cover"; tried, scored worse: 0.50 vs 0.60).
function hullArea(P, m, r){
  const pts = m.map(i => P[i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]); if(pts.length < 3) return Math.PI*r*r*pts.length;
  const cr = (o, a, b) => (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0]), lo = [], up = [];
  for(const p of pts){ while(lo.length >= 2 && cr(lo[lo.length-2], lo[lo.length-1], p) <= 0) lo.pop(); lo.push(p); }
  for(let q = pts.length - 1; q >= 0; q--){ const p = pts[q]; while(up.length >= 2 && cr(up[up.length-2], up[up.length-1], p) <= 0) up.pop(); up.push(p); }
  const h = lo.slice(0, -1).concat(up.slice(0, -1)); let A = 0, per = 0;
  for(let q=0;q<h.length;q++){ const a = h[q], b = h[(q + 1) % h.length]; A += a[0]*b[1] - b[0]*a[1]; per += Math.hypot(b[0]-a[0], b[1]-a[1]); }
  return Math.abs(A)/2 + per*r + Math.PI*r*r; }
// covered area: the ground within radius R of the group's points (a grid of R/3 cells), so a curved or hollow group
// is not charged for its empty inside the way an outline would charge it
function coverArea(P, m, R){ const c = R/3, cells = new Set(), k = Math.ceil(R/c);
  for(const i of m){ const gx = Math.floor(P[i][0]/c), gy = Math.floor(P[i][1]/c);
    for(let dx=-k;dx<=k;dx++) for(let dy=-k;dy<=k;dy++){ const cx = (gx + dx + .5)*c, cy = (gy + dy + .5)*c; if(Math.hypot(cx - P[i][0], cy - P[i][1]) <= R) cells.add((gx + dx)*100003 + (gy + dy)); } }
  return cells.size*c*c; }
function densityJoin(P, ma, mb, r, how){ const area = how === "cover" ? m => coverArea(P, m, 2*r) : m => hullArea(P, m, r);
  const dA = ma.length/area(ma), dB = mb.length/area(mb), m = ma.concat(mb), dJ = m.length/area(m);
  const ch = d => Math.max(d/dJ, dJ/d); return {change: Math.max(ch(dA), ch(dB)), dA, dB, dJ}; }

// Nearest-neighbour beans (Asher, Dec 24): every point first links to its closest neighbour; the little chains
// that makes are the first neighbourhoods. Then, round after round, each neighbourhood is fitted as one bean (its
// direction, bend, length and thickness), grown by `reach` local spacings, and two neighbourhoods join when each
// one's bean reaches a point of the other (o.oneway: either one is enough). All joins of a round happen together;
// it stops when a round joins nothing. Every round is kept.
function nnBeans(P, o = {}){
  const n = P.length, D = o.D || P.map(a => P.map(b => Math.hypot(a[0]-b[0], a[1]-b[1]))), reach = o.reach == null ? 1 : o.reach;
  const r7 = D.map(r => r.slice().sort((a, b) => a - b)[Math.min(7, n-1)]), med = a => { const b = a.slice().sort((x, y) => x - y); return b[b.length >> 1]; };
  const par = [...Array(n).keys()], find = x => { while(par[x] !== x){ par[x] = par[par[x]]; x = par[x]; } return x; };
  // keeping density and direction (Asher, Dec 24, o.keep): a point's density = 1 / (7th neighbour distance)^2, its
  // direction = the long direction of its 10 nearest neighbours. A point links to its closest neighbour whose density
  // is within o.dl times its own and, if its neighbours line up (long/short over 1.5), that lies within 45 degrees of
  // its direction. Neighbourhoods then join only if their densities are within o.dl times and, when both are
  // stretched, they point the same way (within 30 degrees).
  const dl = o.dl || 1.5, dens = r7.map(x => 1/(x*x + 1e-12));
  const dir = P.map((p, i) => { const nb = [...D[i].keys()].filter(j => j !== i).sort((x, y) => D[i][x] - D[i][y]).slice(0, Math.min(10, n-1));
    let a = 0, b = 0, c = 0; nb.forEach(j => { const dx = P[j][0]-p[0], dy = P[j][1]-p[1]; a += dx*dx; b += dx*dy; c += dy*dy; });
    const h = Math.sqrt(((a - c)/2)**2 + b*b), l1 = (a + c)/2 + h, l2 = Math.max((a + c)/2 - h, 1e-12), th = .5*Math.atan2(2*b, a - c);
    return {ex: [Math.cos(th), Math.sin(th)], el: Math.sqrt(l1/l2), nb}; });
  const okLink = (i, j) => { if(Math.max(dens[i]/dens[j], dens[j]/dens[i]) > dl) return false; const d = dir[i];
    if(d.el < 1.5) return true; const ux = (P[j][0]-P[i][0])/D[i][j], uy = (P[j][1]-P[i][1])/D[i][j]; return Math.abs(ux*d.ex[0] + uy*d.ex[1]) >= Math.SQRT1_2; };
  for(let i=0;i<n;i++){ let b = -1, bd = Infinity; for(let j=0;j<n;j++) if(j !== i && D[i][j] < bd && (!o.keep || okLink(i, j))){ bd = D[i][j]; b = j; } if(b >= 0) par[find(i)] = find(b); }
  const labels = () => { const ids = new Map(); return P.map((_, i) => { const r = find(i); if(!ids.has(r)) ids.set(r, ids.size); return ids.get(r); }); };
  const inBean = (bn, x, y, g) => { const dx = x - bn.mx, dy = y - bn.my, u = dx*bn.ex[0] + dy*bn.ex[1], w = dx*bn.ey[0] + dy*bn.ey[1];
    const past = Math.max(0, bn.lo - u, u - bn.hi), off = Math.abs(w - (bn.ca*u*u + bn.cb*u + bn.cc)), r = bn.half + g; return past*past + off*off <= r*r; };
  const steps = [{L: labels(), joins: 0}];
  for(let round = 0; round < (o.rounds || 40); round++){
    const mem = new Map(); for(let i=0;i<n;i++){ const r = find(i); if(!mem.has(r)) mem.set(r, []); mem.get(r).push(i); }
    const ks = [...mem.keys()], bean = new Map(), g = new Map();
    for(const k of ks){ const m = mem.get(k), sp = med(m.map(i => r7[i])); bean.set(k, beanOfBlob(P, m, sp)); g.set(k, reach*sp); }
    const reaches = (a, b) => { const bn = bean.get(a), ga = g.get(a); return mem.get(b).some(i => inBean(bn, P[i][0], P[i][1], ga)); };
    const join = [];
    for(let x=0;x<ks.length;x++) for(let y=x+1;y<ks.length;y++){ const a = ks[x], b = ks[y], ba = bean.get(a), bb = bean.get(b);
      // quick skip: too far apart for either bean to reach
      if(Math.hypot(ba.mx - bb.mx, ba.my - bb.my) > (ba.hi - ba.lo)/2 + (bb.hi - bb.lo)/2 + 2*(ba.half + bb.half) + g.get(a) + g.get(b)) continue;
      const ab = reaches(a, b), ba2 = reaches(b, a); if(!(o.oneway ? ab || ba2 : ab && ba2)) continue;
      if(o.keep){ const da = med(mem.get(a).map(i => dens[i])), db = med(mem.get(b).map(i => dens[i])); if(Math.max(da/db, db/da) > dl) continue;
        const sa = ba.len > 3*ba.half, sb = bb.len > 3*bb.half; if(sa && sb && Math.abs(ba.ex[0]*bb.ex[0] + ba.ex[1]*bb.ex[1]) < Math.cos(Math.PI/6)) continue; }
      join.push([a, b]); }
    if(!join.length) break;
    for(const [a, b] of join) par[find(a)] = find(b);
    steps.push({L: labels(), joins: join.length}); }
  return {steps, stop: steps.length - 1}; }

// Gravity (Asher, Dec 24): start from the groups of the original bean climb. Every group is a body with mass = its
// number of points. Bodies pull on each other (pull = G x other mass / (gap + s)^2, gap = closest points, s = local
// spacing) and slide towards each other; a body only moves when its pull beats a fixed friction (1), so the gravity
// constant G decides how far the pull reaches. Bodies that touch (gap under s) join and move on together.
// Energy: each join releases G m1 m2 (1/s - 1/(r0 + s)), r0 = how far apart the two were in the real data. It stops
// just before the first join whose energy is more than `jump` times every earlier join's: a massive energy jump.
// With o.dens, two bodies whose join would change either one's density by more than o.dens times refuse to join
// and stop pulling on each other (the refusal is re-checked once either of them has joined something else).
// Frames: positions and groups after every move, the energy in play (sum of G m1 m2 / (gap + s)) and any joins.
function gravityGrow(P, L0, o = {}){
  const n = P.length, G = o.G == null ? 1e-3 : o.G, mu = 1, jump = o.jump || 3, maxSteps = o.steps || 250;
  const D = o.D || P.map(a => P.map(b => Math.hypot(a[0]-b[0], a[1]-b[1])));
  const r7 = D.map(r => r.slice().sort((a, b) => a - b)[Math.min(7, n-1)]), sp = r7.slice().sort((a, b) => a - b)[n >> 1];
  const X = P.map(p => [p[0], p[1]]), mem = new Map(); L0.forEach((g, i) => { if(!mem.has(g)) mem.set(g, []); mem.get(g).push(i); });
  const labels = () => { const ids = new Map(), L = new Array(n); for(const [g, m] of mem){ ids.set(g, ids.size); for(const i of m) L[i] = ids.get(g); } return L; };
  const gapNow = (ma, mb) => { let g = Infinity; for(const i of ma) for(const j of mb){ const d = Math.hypot(X[i][0]-X[j][0], X[i][1]-X[j][1]); if(d < g) g = d; } return g; };
  const gap0 = (ma, mb) => { let g = Infinity; for(const i of ma) for(const j of mb) if(D[i][j] < g) g = D[i][j]; return g; };
  const frames = [], merges = [], refused = new Set(), dlim = o.dens || Infinity, pk = (a, b) => a < b ? a + "|" + b : b + "|" + a;
  const snap = (E, join) => frames.push({X: X.map(p => [p[0], p[1]]), L: labels(), E, join, k: mem.size});
  const energyNow = () => { const ks = [...mem.keys()]; let E = 0; for(let a=0;a<ks.length;a++) for(let b=a+1;b<ks.length;b++) E += G*mem.get(ks[a]).length*mem.get(ks[b]).length/(gapNow(mem.get(ks[a]), mem.get(ks[b])) + sp); return E; };
  snap(energyNow(), null);
  for(let step = 0; step < maxSteps && mem.size > 1; step++){
    // joins: any two bodies touching
    let joined = null;
    for(;;){ const ks = [...mem.keys()]; let best = null;
      for(let a=0;a<ks.length;a++) for(let b=a+1;b<ks.length;b++){ if(refused.has(pk(ks[a], ks[b]))) continue; const g = gapNow(mem.get(ks[a]), mem.get(ks[b]));
        if(g <= sp && (!best || g < best[0])){ if(dlim < Infinity && densityJoin(P, mem.get(ks[a]), mem.get(ks[b]), sp/2, o.area).change > dlim){ refused.add(pk(ks[a], ks[b])); continue; } best = [g, ks[a], ks[b]]; } }
      if(!best) break; const ma = mem.get(best[1]), mb = mem.get(best[2]), r0 = gap0(ma, mb), e = G*ma.length*mb.length*(1/sp - 1/(r0 + sp));
      merges.push({e, sizes: [ma.length, mb.length], r0, frame: frames.length}); mem.set(best[1], ma.concat(mb)); mem.delete(best[2]);
      for(const k of [...refused]){ const [x, y] = k.split("|").map(Number); if(x === best[2] || y === best[2] || x === best[1] || y === best[1]) refused.delete(k); } joined = merges[merges.length - 1]; snap(energyNow(), joined); }
    if(mem.size < 2) break;
    // pulls
    const ks = [...mem.keys()], cen = ks.map(k => { const m = mem.get(k); let x = 0, y = 0; m.forEach(i => { x += X[i][0]; y += X[i][1]; }); return [x/m.length, y/m.length]; });
    const gp = ks.map(() => new Array(ks.length).fill(0)); let minGap = Infinity;
    for(let a=0;a<ks.length;a++) for(let b=a+1;b<ks.length;b++){ const g = gapNow(mem.get(ks[a]), mem.get(ks[b])); gp[a][b] = gp[b][a] = g; if(g < minGap) minGap = g; }
    const vel = ks.map((k, a) => { let ax = 0, ay = 0; ks.forEach((k2, b) => { if(b === a || refused.has(pk(k, k2))) return; const dx = cen[b][0]-cen[a][0], dy = cen[b][1]-cen[a][1], d = Math.hypot(dx, dy) || 1e-9, f = G*mem.get(k2).length/(gp[a][b] + sp)**2; ax += f*dx/d; ay += f*dy/d; });
      const f = Math.hypot(ax, ay), v = Math.max(0, f - mu); return f > 0 ? [v*ax/f, v*ay/f] : [0, 0]; });
    const vmax = Math.max(...vel.map(v => Math.hypot(v[0], v[1])));
    if(vmax <= 0) break;   // every pull is below the friction: settled
    const dt = .3*Math.max(minGap - sp, .3*sp)/vmax;
    ks.forEach((k, a) => { for(const i of mem.get(k)){ X[i][0] += vel[a][0]*dt; X[i][1] += vel[a][1]*dt; } });
    snap(energyNow(), null);
  }
  // the stop: just before the first massive energy jump
  let stopJoin = -1, top = 0;
  // only a jump down to o.few groups or fewer counts (Asher, Dec 24: "only if the 3x jump is to 2 or fewer groups");
  // o.few = Infinity gives the plain rule (any massive jump stops it)
  const few = o.few == null ? Infinity : o.few;
  for(let q=0;q<merges.length;q++){ const e = merges[q].e; if(top > 0 && e > jump*top && frames[merges[q].frame].k <= few){ stopJoin = q; break; } top = Math.max(top, e); }
  const stopFrame = stopJoin < 0 ? frames.length - 1 : merges[stopJoin].frame - 1;
  return {frames, merges, stopJoin, stopFrame, sp}; }

// Equilibrium over every size (Asher, Dec 24): try the size slider at every position. Around every point, measure
// how settled the groups are at each size: the share of its 10 nearest neighbours that are together with it (or apart
// from it) the same way at the size just below and just above (1 = nothing nearby is changing = an equilibrium
// there). Sizes after everything has evened out into one group are left out (and sizes where most groups are
// crumbs). Then for every pair of near neighbours, average "are they together?" over the sizes, each size weighted by
// how settled both points were there (squared, so the calm sizes count most). Pairs together more often than not are
// linked; the linked pieces are the groups. Ls = the groups at each size, smallest size first.
// Never one group: if everything links up, the cut-off is raised until at least two groups appear.
// o.K = a given number of groups: cut the all-pairs average into exactly K groups instead (average link).
// o.plain: every size counts the same (plain evidence accumulation, Fred & Jain 2005). On the 24 sets this scores
// about the same as the settledness weighting (0.642 vs 0.582 own rule, 0.657 vs 0.663 with the gap stop).
function equilibriumLabels(P, Ls, D, o = {}){
  const n = P.length, K = Math.min(o.k || 10, n - 1), S = Ls.length;
  const nb = D.map((r, i) => [...r.keys()].filter(j => j !== i).sort((x, y) => r[x] - r[y]).slice(0, K));
  const G = Ls.map(L => new Set(L).size); let last = S - 1; for(let i=0;i<S;i++) if(G[i] <= 1){ last = i - 1; break; }
  const valid = Ls.map((L, i) => i <= last && G[i] >= 2 && G[i] <= n/4);
  const st = Ls.map((L, i) => { if(!valid[i]) return null; const a = Ls[Math.max(0, i-1)], b = Ls[Math.min(S-1, i+1)];
    return P.map((_, p) => { let ok = 0; for(const q of nb[p]){ const s0 = L[p] === L[q]; if((a[p] === a[q]) === s0 && (b[p] === b[q]) === s0) ok++; } return ok/K; }); });
  if(o.only){ const keep = new Set(o.only); for(let i=0;i<S;i++) if(!keep.has(i)) st[i] = null; }   // only these sizes count (for watching it build up)
  const stab = st.map(v => v ? v.reduce((x, y) => x + y, 0)/n : 0);
  const mid = valid.indexOf(true) < 0 ? 0 : Math.round((valid.indexOf(true) + valid.lastIndexOf(true))/2);
  const C = P.map((_, p) => nb[p].map(q => { let num = 0, den = 0;
    for(let i=0;i<S;i++) if(st[i]){ const w = o.plain ? 1 : (st[i][p]*st[i][q])**2; den += w; if(Ls[i][p] === Ls[i][q]) num += w; }
    return den > 0 ? num/den : (Ls[mid][p] === Ls[mid][q] ? 1 : 0); }));
  const group = cut => { const par = [...Array(n).keys()], find = x => { while(par[x] !== x){ par[x] = par[par[x]]; x = par[x]; } return x; };
    for(let p=0;p<n;p++) nb[p].forEach((q, t) => { if(C[p][t] >= cut) par[find(p)] = find(q); });
    const ids = new Map(); return P.map((_, i) => { const r = find(i); if(!ids.has(r)) ids.set(r, ids.size); return ids.get(r); }); };
  // a given number of groups (Asher, Dec 24, o.K): for EVERY pair of points, the (weighted) share of the sizes where
  // they are together; then join the two closest groups again and again (average link on 1 - that share) until
  // exactly K are left
  if(o.K){ const T = []; for(let i=0;i<S;i++) if(st[i]) T.push(i); if(!T.length) T.push(mid);
    const d = [...Array(n)].map(() => new Float64Array(n));
    for(let p=0;p<n;p++) for(let q=p+1;q<n;q++){ let num = 0, den = 0; for(const i of T){ const w = o.plain || !st[i] ? 1 : (st[i][p]*st[i][q])**2; den += w; if(Ls[i][p] === Ls[i][q]) num += w; }
      d[p][q] = d[q][p] = 1 - (den > 0 ? num/den : 0); }
    const alive = [...Array(n).keys()], size = new Array(n).fill(1), lab = [...Array(n).keys()];
    while(alive.length > o.K){ let bv = Infinity, ba = -1, bb = -1;
      for(let x=0;x<alive.length;x++){ const a = alive[x], da = d[a]; for(let y=x+1;y<alive.length;y++){ const b = alive[y]; if(da[b] < bv){ bv = da[b]; ba = a; bb = b; } } }
      for(const c of alive) if(c !== ba && c !== bb){ const v = (size[ba]*d[ba][c] + size[bb]*d[bb][c])/(size[ba] + size[bb]); d[ba][c] = d[c][ba] = v; }
      size[ba] += size[bb]; alive.splice(alive.indexOf(bb), 1); for(let i=0;i<n;i++) if(lab[i] === bb) lab[i] = ba; }
    const ids = new Map(); return {L: lab.map(v => { if(!ids.has(v)) ids.set(v, ids.size); return ids.get(v); }), stab, valid, groups: G, cut: null, raised: false, st}; }
  // never one group (Asher, Dec 24): if everything links up, raise the cut-off until at least two groups appear;
  // if even linking only pairs that are always together gives one group, use the calmest size with 2+ groups
  let cut = o.cut || .5, L = group(cut), raised = false;
  while(new Set(L).size < 2 && cut < 1){ cut = Math.min(1, cut + .05); L = group(cut); raised = true; }
  if(new Set(L).size < 2){ let bi = -1; for(let i=0;i<S;i++) if(G[i] >= 2 && (bi < 0 || stab[i] > stab[bi] || !valid[bi])) if(valid[i] || bi < 0 || !valid[bi]) bi = i; if(bi >= 0) L = Ls[bi].slice(); }
  return {L, stab, valid, groups: G, cut, raised, st}; }

// Short-end wedges (Asher, Dec 24, his drawing): every group is fitted as one bean. Out of each of its two SHORT
// ends comes a wedge: it starts as thick as the bean, follows the bean's own curve onward, and narrows to a point
// after `f` times the bean's length. Two groups join when one's wedge runs into the other's body or the two wedges
// meet. Round groups (length under 3 thicknesses) have no short ends, so no wedges, but wedges can run into them.
// Each round all joins happen together; it stops when a round joins nothing.
function wedgeOf(bn, f){ return bn && bn.U && bn.len >= 3*bn.half ? {bn, Lw: f*bn.len} : null; }
function inWedge(wg, x, y){ const bn = wg.bn, dx = x - bn.mx, dy = y - bn.my, u = dx*bn.ex[0] + dy*bn.ex[1], w = dx*bn.ey[0] + dy*bn.ey[1];
  const past = u > bn.hi ? u - bn.hi : u < bn.lo ? bn.lo - u : -1; if(past <= 0 || past > wg.Lw) return false;
  return Math.abs(w - (bn.ca*u*u + bn.cb*u + bn.cc)) <= bn.half*(1 - past/wg.Lw); }
function wedgeSamples(wg){ const bn = wg.bn, out = [];
  for(const end of [1, -1]) for(let t = 1; t <= 12; t++){ const past = wg.Lw*t/12, u = end > 0 ? bn.hi + past : bn.lo - past, h = bn.half*(1 - past/wg.Lw), c = bn.ca*u*u + bn.cb*u + bn.cc;
    for(const off of [0, .9, -.9]){ const w = c + off*h; out.push([bn.mx + u*bn.ex[0] + w*bn.ey[0], bn.my + u*bn.ex[1] + w*bn.ey[1]]); } }
  return out; }
function wedgeJoin(P, L0, o = {}){
  const n = P.length, D = o.D || P.map(a => P.map(b => Math.hypot(a[0]-b[0], a[1]-b[1]))), f = o.f == null ? .75 : o.f;
  const r7 = D.map(r => r.slice().sort((a, b) => a - b)[Math.min(7, n-1)]), med = a => { const b = a.slice().sort((x, y) => x - y); return b[b.length >> 1]; };
  const par = [...Array(n).keys()], find = x => { while(par[x] !== x){ par[x] = par[par[x]]; x = par[x]; } return x; };
  { const rep = {}; L0.forEach((g, i) => { if(rep[g] == null) rep[g] = i; else par[find(i)] = find(rep[g]); }); }
  const labels = () => { const ids = new Map(); return P.map((_, i) => { const r = find(i); if(!ids.has(r)) ids.set(r, ids.size); return ids.get(r); }); };
  const steps = [{L: labels(), joins: 0}];
  for(let round = 0; round < (o.rounds || 30); round++){
    const mem = new Map(); for(let i=0;i<n;i++){ const r = find(i); if(!mem.has(r)) mem.set(r, []); mem.get(r).push(i); }
    const ks = [...mem.keys()].filter(k => mem.get(k).length >= (o.min || 5)), bean = new Map(), wed = new Map(), smp = new Map();
    for(const k of ks){ const m = mem.get(k), bn = beanOfBlob(P, m, med(m.map(i => r7[i]))); bean.set(k, bn); const wg = wedgeOf(bn, f); wed.set(k, wg); if(wg) smp.set(k, wedgeSamples(wg)); }
    const join = [];
    for(let x=0;x<ks.length;x++) for(let y=x+1;y<ks.length;y++){ const a = ks[x], b = ks[y], wa = wed.get(a), wb = wed.get(b); if(!wa && !wb) continue;
      const hit = (wg, other) => mem.get(other).some(i => inWedge(wg, P[i][0], P[i][1]));
      const wedgesMeet = () => wa && wb && smp.get(a).some(([x2, y2]) => inWedge(wb, x2, y2));
      // facing (default): with two stretched groups, both must point at each other (each wedge reaches the other's
      // body or wedge); a round group can be joined by a wedge running into its body. o.loose: any one is enough.
      const meet = o.loose ? (wa && hit(wa, b)) || (wb && hit(wb, a)) || wedgesMeet()
        : wa && wb ? (wedgesMeet() || hit(wa, b)) && (wedgesMeet() || hit(wb, a)) : wa ? hit(wa, b) : hit(wb, a);
      if(meet) join.push([a, b]); }
    if(!join.length) break;
    for(const [a, b] of join) par[find(a)] = find(b);
    steps.push({L: labels(), joins: join.length}); }
  return {steps, stop: steps.length - 1}; }

// Density ooze (Asher, Dec 24): picture each group's density spreading ("oozing") through its bean. To test a join,
// lay the joined group's points along its bean (the bean's long direction) and smooth them into a density profile.
// Its second derivative finds the valleys: places where density falls then rises again. A valley between the two
// parts that is deeper than the profile's own wobble (z = 1 standard deviation of a count: 1/sqrt(height of the lower
// hill)) means the
// join disturbs the blob too much: two hills, two groups. If the joined profile is one smooth hill (it "settles"),
// they join. Each step joins the touching pair whose joined profile is smoothest; it stops when none passes.
function oozeProfile(P, m, sp){ const bn = beanOfBlob(P, m, sp); if(!bn.U) return null;
  const h = Math.max(sp, (bn.hi - bn.lo)/25), a = bn.lo - 2*h, b = bn.hi + 2*h, N = 64, du = (b - a)/(N - 1), f = new Float64Array(N);
  for(const u of bn.U) for(let q=0;q<N;q++){ const z = (a + q*du - u)/h; if(z > -4 && z < 4) f[q] += Math.exp(-.5*z*z); }
  return {bn, f, a, du, h}; }
function oozeDip(P, ma, mb, sp, o = {}){
  const m = ma.concat(mb), pr = oozeProfile(P, m, sp); if(!pr || ma.length < 4 || mb.length < 4) return {dip: 0, sig: 0, ok: true};
  const {bn, f, a, du} = pr, uOf = i => (P[i][0] - bn.mx)*bn.ex[0] + (P[i][1] - bn.my)*bn.ex[1];
  const med = v => { const s2 = v.slice().sort((x, y) => x - y); return s2[s2.length >> 1]; };
  let ua = med(ma.map(uOf)), ub = med(mb.map(uOf)); if(ua > ub){ const t = ua; ua = ub; ub = t; }
  let worst = 0, sig = 0;
  for(let q=1;q<f.length-1;q++){ const u = a + q*du; if(u <= ua || u >= ub) continue;
    const d2 = f[q-1] - 2*f[q] + f[q+1]; if(!(f[q] <= f[q-1] && f[q] <= f[q+1] && d2 > 0)) continue;   // a valley: slope turns from down to up
    let L = 0, R = 0; for(let t=0;t<q;t++) L = Math.max(L, f[t]); for(let t=q+1;t<f.length;t++) R = Math.max(R, f[t]);
    const M = Math.min(L, R), depth = 1 - f[q]/M, noise = (o.z == null ? 1 : o.z)/Math.sqrt(M + 1);   // count noise: a dip of z standard deviations below the lower hill
    if(depth - noise > worst - sig || worst === 0){ if(depth > worst){ worst = depth; sig = noise; } } }
  const lim = o.dip == null ? .1 : o.dip;
  return {dip: worst, sig, ok: worst <= Math.max(lim, sig)}; }
function densityOoze(P, L0, o = {}){
  const n = P.length, D = o.D || P.map(a => P.map(b => Math.hypot(a[0]-b[0], a[1]-b[1])));
  const r7 = D.map(r => r.slice().sort((a, b) => a - b)[Math.min(7, n-1)]), med = a => { const b = a.slice().sort((x, y) => x - y); return b[b.length >> 1]; };
  const mem = new Map(); L0.forEach((g, i) => { if(!mem.has(g)) mem.set(g, []); mem.get(g).push(i); });
  const cur = () => { const ids = new Map(), L = new Array(n); for(const [g, m] of mem){ ids.set(g, ids.size); for(const i of m) L[i] = ids.get(g); } return L; };
  const gap = (ma, mb) => { let g = Infinity; for(const i of ma) for(const j of mb) if(D[i][j] < g) g = D[i][j]; return g; };
  const steps = [{L: cur(), dip: 0, sig: 0, sizes: null}], cache = new Map(), key = (a, b) => a < b ? a + "|" + b : b + "|" + a;
  for(;;){ let best = null; const ks = [...mem.keys()];
    for(let x=0;x<ks.length;x++) for(let y=x+1;y<ks.length;y++){ const a = ks[x], b = ks[y], k = key(a, b);
      if(!cache.has(k)){ const ma = mem.get(a), mb = mem.get(b), sp = med(ma.concat(mb).map(i => r7[i]));
        cache.set(k, gap(ma, mb) > 2*sp ? null : oozeDip(P, ma, mb, sp, o)); }
      const t = cache.get(k); if(t && t.ok && (!best || t.dip < best.t.dip)) best = {a, b, t}; }
    if(!best) break;
    const sizes = [mem.get(best.a).length, mem.get(best.b).length]; mem.set(best.a, mem.get(best.a).concat(mem.get(best.b))); mem.delete(best.b);
    for(const k of [...cache.keys()]){ const [x, y] = k.split("|").map(Number); if(x === best.a || y === best.a || x === best.b || y === best.b) cache.delete(k); }
    steps.push({L: cur(), dip: best.t.dip, sig: best.t.sig, sizes}); }
  return {steps, stop: steps.length - 1}; }

// Density split (Asher, Dec 24, density helping equilibrium): look inside each finished group the same way: lay it
// along its bean, smooth into a density profile and find the deepest valley (second derivative > 0 at a low point).
// If that valley is deeper than `dip` AND deeper than the count wobble (z / sqrt(lower hill)), the group is two hills:
// cut it at the valley. Repeat on the pieces until nothing has a real valley.
function densitySplit(P, L0, o = {}){
  const n = P.length, D = o.D || P.map(a => P.map(b => Math.hypot(a[0]-b[0], a[1]-b[1]))), dip = o.dip == null ? .3 : o.dip, z = o.z == null ? 2 : o.z, minSize = o.min || 16;
  const r7 = D.map(r => r.slice().sort((a, b) => a - b)[Math.min(7, n-1)]), med = a => { const b = a.slice().sort((x, y) => x - y); return b[b.length >> 1]; };
  const L = L0.slice(); let next = Math.max(...L) + 1, splits = 0; const queue = [...new Set(L)];
  while(queue.length){ const g = queue.pop(), m = []; L.forEach((v, i) => { if(v === g) m.push(i); }); if(m.length < minSize) continue;
    const pr = oozeProfile(P, m, med(m.map(i => r7[i]))); if(!pr) continue; const {bn, f, a, du} = pr;
    let best = null;
    for(let q=1;q<f.length-1;q++){ if(!(f[q] <= f[q-1] && f[q] <= f[q+1] && f[q-1] - 2*f[q] + f[q+1] > 0)) continue;
      let Lm = 0, Rm = 0; for(let t=0;t<q;t++) Lm = Math.max(Lm, f[t]); for(let t=q+1;t<f.length;t++) Rm = Math.max(Rm, f[t]);
      const M = Math.min(Lm, Rm), depth = 1 - f[q]/M; if(depth > dip && depth > z/Math.sqrt(M + 1) && (!best || depth > best.depth)) best = {depth, u: a + q*du}; }
    if(!best) continue;
    const side = m.map(i => ((P[i][0] - bn.mx)*bn.ex[0] + (P[i][1] - bn.my)*bn.ex[1]) > best.u), nA = side.filter(Boolean).length;
    if(nA < 4 || m.length - nA < 4) continue;
    m.forEach((i, t) => { if(side[t]) L[i] = next; }); queue.push(g, next); next++; splits++; }
  const ids = new Map(); return {L: L.map(v => { if(!ids.has(v)) ids.set(v, ids.size); return ids.get(v); }), splits}; }

// Made-up CLUSTERING data only: groups of points (round or stretched clouds, filled patches), no rings or lines.
// Sometimes many small groups, uneven sizes and densities, groups that touch, a little background noise.
function makeBlobs(r){
  const many = r.u() < .25, nc = many ? 10 + Math.floor(r.u()*30) : 2 + Math.floor(r.u()*r.u()*9);
  const N = 150 + Math.floor(r.u()*250), uneven = r.u() < .4;
  const w = [...Array(nc)].map(() => uneven ? Math.exp(r.n()*.8) : .5 + r.u()), ws = w.reduce((a,b) => a+b, 0);
  const P = [], L = [];
  for(let k=0;k<nc;k++){
    const m = Math.max(6, Math.round(N*w[k]/ws)), cx = r.u(), cy = r.u(), patch = r.u() < .25;
    const ang = r.u()*Math.PI, ca = Math.cos(ang), sa = Math.sin(ang), an = 1 + r.u()*r.u()*4;
    const sd = (many ? .01 + r.u()*.035 : .02 + r.u()*.1)*(uneven ? Math.exp(r.n()*.4) : 1);
    for(let i=0;i<m;i++){
      let u, v;
      if(patch){ u = (r.u()-.5)*3.4*sd*Math.sqrt(an); v = (r.u()-.5)*3.4*sd/Math.sqrt(an); }
      else { u = r.n()*sd*Math.sqrt(an); v = r.n()*sd/Math.sqrt(an); }
      P.push([cx + u*ca - v*sa, cy + u*sa + v*ca]); L.push(k);
    }
  }
  if(r.u() < .3){ const nn = Math.floor(P.length*r.u()*.05); for(let i=0;i<nn;i++){ P.push([r.u()*1.2-.1, r.u()*1.2-.1]); L.push(1000 + i); } }
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity; P.forEach(q => { x0 = Math.min(x0,q[0]); x1 = Math.max(x1,q[0]); y0 = Math.min(y0,q[1]); y1 = Math.max(y1,q[1]); });
  const sc = .9 / Math.max(x1-x0, y1-y0, 1e-9), ox = .05 + (.9 - (x1-x0)*sc)/2, oy = .05 + (.9 - (y1-y0)*sc)/2;
  return [P.map(q => [ox + (q[0]-x0)*sc, oy + (q[1]-y0)*sc]), L];
}

// The settings the finder chooses between (420). Everything else stays at Asher's defaults (bend 1, thickness .15,
// kth-neighbour size, plain count).
const GRID = (() => { const g = [];
  for(const k of [5, 8, 15, 30, 50]) for(const stretch of [0, 1]) for(const c of [.5, .7, 1, 1.5, 2, 3, 4.5]) for(const reach of [.6, 1, 1.6]) for(const minsize of [1, 6])
    g.push({k, c, bend: 1, stretch, floor: .15, reach, minsize, rule: "kth", dens: "count"});
  return g; })();

// Groups for every GRID setting at once (same answer as beanStudy, much faster: the bean shape depends only on k and
// stretch, and the size c only rescales each bean).
function gridLabels(P){
  const n = P.length, D = P.map(a => P.map(b => Math.hypot(a[0]-b[0], a[1]-b[1])));
  const ORD = D.map((row, j) => [...Array(n).keys()].filter(i => i !== j).sort((a,b) => row[a] - row[b]));
  const out = new Array(GRID.length); const B = [...Array(n)].map(() => new Float64Array(n));
  const ks = [...new Set(GRID.map(g => g.k))], sts = [...new Set(GRID.map(g => g.stretch))];
  for(const k0 of ks) for(const st of sts){
    for(let j=0;j<n;j++){
      const nb = ORD[j].slice(0, Math.min(k0, n-1)), base = D[j][nb[nb.length-1]];
      let sxx = 0, sxy = 0, syy = 0; nb.forEach(i => { const dx = P[i][0]-P[j][0], dy = P[i][1]-P[j][1]; sxx += dx*dx; sxy += dx*dy; syy += dy*dy; });
      const th = .5*Math.atan2(2*sxy, sxx-syy), ex = [Math.cos(th), Math.sin(th)], ey = [-Math.sin(th), Math.cos(th)];
      const U = nb.map(i => (P[i][0]-P[j][0])*ex[0] + (P[i][1]-P[j][1])*ex[1]), W = nb.map(i => (P[i][0]-P[j][0])*ey[0] + (P[i][1]-P[j][1])*ey[1]);
      let s4 = 0, s2w = 0; U.forEach((u,t) => { s4 += u**4; s2w += u*u*W[t]; });
      const a = s4 > 0 ? s2w/s4 : 0, su = Math.sqrt(U.reduce((x,u) => x + u*u, 0)/U.length) + 1e-9;
      const sw = Math.sqrt(W.reduce((x,w,t) => x + (w - a*U[t]**2)**2, 0)/W.length) + .15*su;
      const al = Math.pow(su/sw, .5*st), be = 1/al;
      for(let i=0;i<n;i++){ const dx = P[i][0]-P[j][0], dy = P[i][1]-P[j][1], u = dx*ex[0]+dy*ex[1], w = dx*ey[0]+dy*ey[1]; B[j][i] = Math.hypot(u/al, (w - a*u*u)/be)/base; }
    }
    for(const c of [...new Set(GRID.map(g => g.c))]){
      const cov = new Array(n).fill(0); for(let j=0;j<n;j++){ const r = B[j]; for(let i=0;i<n;i++) if(r[i]/c <= 1) cov[i]++; }
      const par = new Array(n).fill(-1), bvs = new Array(n).fill(Infinity);
      for(let i=0;i<n;i++){ const r = B[i]; let b = -1, bv = Infinity; for(let j=0;j<n;j++){ if(cov[j] > cov[i] || (cov[j] === cov[i] && j < i)){ const v = r[j]/c; if(v < bv){ bv = v; b = j; } } } par[i] = b; bvs[i] = bv; }
      const order = [...Array(n).keys()].sort((a,b) => cov[b] - cov[a] || a - b);
      GRID.forEach((g, gi) => { if(g.k !== k0 || g.stretch !== st || g.c !== c) return;
        const L = new Array(n).fill(-1); let q = 0;
        for(const i of order) L[i] = (par[i] < 0 || bvs[i] > g.reach || L[par[i]] < 0) ? q++ : L[par[i]];
        out[gi] = g.minsize > 1 ? joinSmall(L, D, g.minsize) : L; });
    }
  }
  return out;
}
function joinSmall(L0, D, ms){
  const n = L0.length, L = L0.slice(), sz = {}; L.forEach(v => sz[v] = (sz[v]||0) + 1);
  const big = i => sz[L[i]] >= ms, L2 = L.slice();
  if(Object.values(sz).some(v => v >= ms)) for(let i=0;i<n;i++) if(!big(i)){ let b = -1, bdd = Infinity; for(let j=0;j<n;j++) if(big(j) && D[i][j] < bdd){ bdd = D[i][j]; b = j; } L2[i] = L[b]; }
  const ids = new Map(); for(let i=0;i<n;i++){ if(!ids.has(L2[i])) ids.set(L2[i], ids.size); L2[i] = ids.get(L2[i]); } return L2;
}

// What the finder sees for each point (12 numbers): where it sits (x, y around the centre, in units of the cloud's
// spread), how far its 1st/2nd/4th/8th/15th/30th/50th neighbours are (log, against the typical 8th-neighbour
// distance), how stretched its neighbourhood is at 8 and 30 neighbours (log), and how many points there are.
const FKS = [1, 2, 4, 8, 15, 30, 50], NF = 12;
function pointFeatures(P){
  const n = P.length, D = P.map(a => P.map(b => Math.hypot(a[0]-b[0], a[1]-b[1])));
  const S = D.map((row, j) => row.map((d, i) => [d, i]).filter(x => x[1] !== j).sort((a,b) => a[0]-b[0]));
  const kd = kk => S.map(s => s[Math.min(kk, n-1) - 1][0]), d8 = kd(8).slice().sort((a,b) => a-b), s8 = d8[n >> 1] + 1e-9;
  const mx = P.reduce((s,p) => s + p[0], 0)/n, my = P.reduce((s,p) => s + p[1], 0)/n;
  const rad = Math.sqrt(P.reduce((s,p) => s + (p[0]-mx)**2 + (p[1]-my)**2, 0)/n) + 1e-9;
  const stretch = (j, kk) => { const nb = S[j].slice(0, Math.min(kk, n-1)); let a = 0, b = 0, c = 0;
    nb.forEach(([, i]) => { const dx = P[i][0]-P[j][0], dy = P[i][1]-P[j][1]; a += dx*dx; b += dx*dy; c += dy*dy; });
    const t = (a + c)/2, d = Math.sqrt(Math.max(0, ((a - c)/2)**2 + b*b)); return .5*Math.log((t + d + 1e-12)/(t - d + 1e-12)); };
  const KD = FKS.map(kd);
  return P.map((p, j) => [(p[0]-mx)/rad, (p[1]-my)/rad, ...KD.map(v => Math.log(v[j]/s8 + 1e-6)), Math.min(stretch(j, 8), 5), Math.min(stretch(j, 30), 5), Math.log(n/300)]);
}

// Oval areas (Asher, Dec 24): every point draws a curved oval to every other point. The oval follows the bend of the
// points between them. A pair is "continuous" if every slice along the oval holds points (at least fill x what the
// two ends' local density predicts for that slice), i.e. no empty stretch between them. Continuous ovals join their
// two points; the joined-up areas are the groups. Points thinner than their neighbourhood ("bridge" points) can be
// left out of the joining and attached at the end, so a thin trail cannot glue two groups.
function ovalAreas(P, o){
  const n = P.length, D = P.map(a => P.map(b => Math.hypot(a[0]-b[0], a[1]-b[1])));
  const srt = D.map(r => r.slice().sort((a,b) => a-b)), r7 = srt.map(r => r[Math.min(7, n-1)] + 1e-9);
  const dens = r7.map(r => 7/(Math.PI*r*r));
  const reachD = o.reach >= 10 ? Infinity : o.reach*Math.max(...r7.map((r, i) => srt[i][Math.min(15, n-1)]));   // pair reach
  const core = dens.map((d, i) => { if(!(o.core > 0)) return true; const nb = srt[i].length; let mx = 0;
    for(let j=0;j<n;j++) if(j !== i && D[i][j] <= srt[i][Math.min(10, n-1)]) mx = Math.max(mx, dens[j]); return d >= o.core*mx; });
  const oval = (i, j, wantPoly) => {
    const d = D[i][j], h = d/2, ux = (P[j][0]-P[i][0])/d, uy = (P[j][1]-P[i][1])/d, mx = (P[i][0]+P[j][0])/2, my = (P[i][1]+P[j][1])/2;
    const rl = Math.min(r7[i], r7[j]), W = Math.max(o.width*h, rl), S = Math.max(1, Math.round(d/rl)), lim = h + W;   // measured at the denser end
    const T = [], Wd = [];
    for(let p=0;p<n;p++){ if(p === i || p === j) continue; const dx = P[p][0]-mx, dy = P[p][1]-my; if(dx*dx + dy*dy > lim*lim) continue;
      const t = (dx*ux + dy*uy)/h; if(t <= -1 || t >= 1) continue; T.push(t); Wd.push(-dx*uy + dy*ux); }
    let num = 0, den = 0; T.forEach((t, k) => { const q = 1 - t*t; if(Math.abs(Wd[k]) <= h){ num += Wd[k]*q; den += q*q; } });
    const b = Math.max(-h, Math.min(h, o.bend*(den > 0 ? num/den : 0)));
    const cnt = new Array(S).fill(0);
    T.forEach((t, k) => { const q = 1 - t*t; if(Math.abs(Wd[k] - b*q) <= W*Math.sqrt(q)) cnt[Math.min(S-1, Math.floor((t + 1)/2*S))]++; });
    // edges: how wide the filled band is at each step along the curve (points within a wide strip around the centre
    // line). A shape may bend and turn, but if the band pinches to a narrow neck in the middle, these are two shapes.
    let pinched = false, pinch = 1;
    if(o.pinch > 0 && S >= 3){ const wide = new Array(S).fill(0), Wb = 3*W;
      for(let p=0;p<n;p++){ const dx = P[p][0]-mx, dy = P[p][1]-my, t = (dx*ux + dy*uy)/h; if(t <= -1 || t >= 1) continue;
        const w = -dx*uy + dy*ux - b*(1 - t*t); if(Math.abs(w) <= Wb){ const s0 = Math.min(S-1, Math.floor((t + 1)/2*S)); wide[s0] = Math.max(wide[s0], Math.abs(w)); } }
      const third = Math.max(1, Math.floor(S/3)), endA = Math.max(...wide.slice(0, third)), endB = Math.max(...wide.slice(S - third)), mid = Math.min(...wide.slice(third, S - third));
      pinch = mid/Math.max(1e-9, Math.min(endA, endB)); pinched = pinch < o.pinch; }
    const F = t => (t*Math.sqrt(Math.max(0, 1 - t*t)) + Math.asin(Math.max(-1, Math.min(1, t))))/2;   // area under sqrt(1-t^2)
    const ref = Math.max(dens[i], dens[j]); let ok = true, worst = Infinity;
    for(let s=0;s<S;s++){ const a = -1 + 2*s/S, c = -1 + 2*(s+1)/S, exp = 2*W*h*(F(c) - F(a))*ref, need = Math.max(1, Math.round(o.fill*exp));   // every slice needs at least one point: no empty stretch
      if(exp > 0) worst = Math.min(worst, cnt[s]/exp); if(cnt[s] < need) ok = false; }
    const filled = ok; if(pinched) ok = false;
    let poly = null;
    if(wantPoly){ poly = []; const pt = (t, side) => { const q = 1 - t*t, w = b*q + side*W*Math.sqrt(Math.max(0, q)); return [mx + ux*t*h - uy*w, my + uy*t*h + ux*w]; };
      for(let k=0;k<=30;k++) poly.push(pt(-1 + 2*k/30, 1)); for(let k=30;k>=0;k--) poly.push(pt(-1 + 2*k/30, -1)); }
    return {ok, filled, pinched, pinch, worst, S, poly};
  };
  const par = [...Array(n).keys()], find = x => { while(par[x] !== x){ par[x] = par[par[x]]; x = par[x]; } return x; };
  const tree = [], order = [];
  for(let i=0;i<n;i++) for(let j=i+1;j<n;j++) if(core[i] && core[j] && D[i][j] <= reachD) order.push([D[i][j], i, j]);
  order.sort((a, b) => a[0] - b[0]);   // short pairs first: the joining ovals drawn are the tightest ones
  let tested = 0, okc = 0;
  for(const [, i, j] of order){ tested++; if(!oval(i, j, false).ok) continue; okc++; const a = find(i), c = find(j); if(a !== c){ par[a] = c; tree.push([i, j]); } }
  let L = P.map((_, i) => find(i)); const ids = new Map(); L = L.map(v => { if(!ids.has(v)) ids.set(v, ids.size); return ids.get(v); });
  // bridge points (not core) join the group of their nearest core point
  if(core.some(c => !c)) L = L.map((v, i) => { if(core[i]) return v; let b = -1, bd = Infinity; for(let j=0;j<n;j++) if(core[j] && D[i][j] < bd){ bd = D[i][j]; b = j; } return b < 0 ? v : L[b]; });
  if(o.minsize > 1) L = joinSmall(L, D, o.minsize);
  return {L, tree, oval, core, tested, okc, D};
}

// Bean + oval (Asher, Dec 24): bean peaks at a small size cuts the data into pieces; two pieces join when the curved
// oval between their peaks is continuous (filled all along, no empty stretch). Joined pieces are the groups.
function beanOval(P, o){
  const b = beanStudy(P, {k: o.k, c: o.size, bend: 1, stretch: 1, floor: .15, reach: 1, minsize: 1, rule: "kth", dens: "count"});
  const ov = ovalAreas(P, {...o, reach: 0, minsize: 1}), n = P.length, T = Math.max(...b.L) + 1;
  const top = new Array(T).fill(-1); for(let i=0;i<n;i++){ const t = b.L[i]; if(top[t] < 0 || b.cov[i] > b.cov[top[t]]) top[t] = i; }
  const sz = new Array(T).fill(0); b.L.forEach(t => sz[t]++);
  const par = [...Array(T).keys()], find = x => { while(par[x] !== x){ par[x] = par[par[x]]; x = par[x]; } return x; }, links = [];
  // pieces that touch (some point of one is near some point of the other): test the oval from each piece's peak to
  // the nearest point of the other piece, so the joins stay local and can follow a shape that bends or zigzags
  const r7 = ov.D.map(r => r.slice().sort((x, y) => x - y)[Math.min(7, n-1)]), near = new Map();
  for(let i=0;i<n;i++) for(let j=i+1;j<n;j++){ const a = b.L[i], c = b.L[j]; if(a === c || ov.D[i][j] > 1.5*Math.max(r7[i], r7[j])) continue;
    const key = Math.min(a, c)*T + Math.max(a, c); near.set(key, Math.min(near.get(key) ?? Infinity, ov.D[i][j])); }
  const closest = (from, piece) => { let bj = -1, bd = Infinity; for(let j=0;j<n;j++) if(b.L[j] === piece && ov.D[from][j] < bd){ bd = ov.D[from][j]; bj = j; } return bj; };
  if(o.join === "peaks"){   // first version: one oval straight from peak to peak, for every pair of pieces
    const pairs = []; for(let a=0;a<T;a++) for(let c=a+1;c<T;c++) pairs.push([ov.D[top[a]][top[c]], a, c]); pairs.sort((x, y) => x[0] - y[0]);
    for(const [, a, c] of pairs) if(ov.oval(top[a], top[c], false).ok){ links.push([top[a], top[c]]); const x = find(a), y = find(c); if(x !== y) par[x] = y; }
  } else
  for(const [key] of [...near.entries()].sort((x, y) => x[1] - y[1])){ const a = Math.floor(key/T), c = key % T;
    const ja = closest(top[a], c), jc = closest(top[c], a);
    if(ov.oval(top[a], ja, false).ok && ov.oval(top[c], jc, false).ok){ links.push([top[a], ja], [top[c], jc]); const x = find(a), y = find(c); if(x !== y) par[x] = y; } }
  let L = b.L.map(t => find(t)); const ids = new Map(); L = L.map(v => { if(!ids.has(v)) ids.set(v, ids.size); return ids.get(v); });
  if(o.minsize > 1) L = joinSmall(L, ov.D, o.minsize);
  return {L, pieces: b.L, peaks: top, links, oval: ov.oval, bean: b, D: ov.D};
}

// A thick zigzag band (one group that keeps switching direction) plus two round groups: the oval demo.
function makeZigzag(r){
  const P = [], L = [], V = [[.08,.75],[.28,.25],[.48,.75],[.68,.25],[.88,.75]], seg = V.length - 1;
  for(let i=0;i<260;i++){ const u = r.u()*seg, k = Math.min(seg-1, Math.floor(u)), f = u - k, a = V[k], b = V[k+1];
    const dx = b[0]-a[0], dy = b[1]-a[1], l = Math.hypot(dx, dy), w = (r.u() - .5)*.07;
    P.push([a[0] + dx*f - dy/l*w, a[1] + dy*f + dx/l*w]); L.push(0); }
  for(const [cx, cy, g] of [[.28,.78,1],[.68,.2,2]]){ for(let i=0;i<60;i++){ P.push([cx + r.n()*.03, cy + r.n()*.03]); L.push(g); } }
  return [P, L];
}

// The classic 2-D benchmark sets that are ordinary clustering (groups of points), not shapes like rings or lines.
const BLOBSETS = ["fcps/engytime","fcps/twodiamonds","fcps/wingnut","graves/dense","other/hdbscan","sipu/aggregation","sipu/flame",
  "wut/mk1","wut/trajectories","wut/x1","wut/x2","wut/x3","wut/z2","wut/z3",
  "sipu/a1","sipu/a2","sipu/a3","sipu/d31","sipu/r15","sipu/s1","sipu/s2","sipu/s3","sipu/s4","sipu/unbalance"];
const DEFIDX = GRID.findIndex(g => g.k === 30 && g.stretch === 1 && g.c === 1.5 && g.reach === 1 && g.minsize === 1);

module.exports = {densitySplit, densityOoze, oozeProfile, oozeDip, wedgeJoin, wedgeOf, inWedge, equilibriumLabels, nnBeans, coverArea, densityJoin, hullArea, gravityGrow, blobGrow, beanOfBlob, shapeDensityPick, dbcvScore, growLabels, makeSweeper, makeZigzag, beanOval, ovalAreas, BLOBSETS, DEFIDX, beanStudy, makeBlobs, GRID, gridLabels, joinSmall, pointFeatures, NF};   // node-only
