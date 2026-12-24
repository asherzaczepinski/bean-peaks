// all 45 sets: the original 24 + 21 fresh, Equilibrium + density cuts vs every method not told the number of groups
const R = require("path").join(__dirname, ".."), p = require(R + "/merge/play.js"), S = require(R + "/settings/study.js");
const C = require(R + "/merge/out/compare.json"), B24 = require(R + "/merge/bench.json").filter(b => S.BLOBSETS.includes(b.name)), F = require(R + "/merge/data/fresh/fresh.json");
const xc = v => .2*Math.pow(40, v), XS = [...Array(40)].map((_, i) => xc(i/39));
const eqd = s => { const sw = S.makeSweeper(s.P, {k: 30, bend: 1, stretch: 1, floor: .15, reach: 1, minsize: 1, rule: "kth"}); return p.ari(s.L, S.densitySplit(s.P, S.equilibriumLabels(s.P, XS.map(c => sw(c, 0).L), sw.D, {plain: true}).L, {D: sw.D, dip: .3, z: 2}).L); };
const M = {"k-means (silhouette K)": P => p.bestK(P, k => p.kmeans(P,k), 2, 10), "GMM (BIC K)": P => { let b = null; for(let k=1;k<=8;k++){ const g = p.gmm(P,k); if(!b || g.bic < b.bic) b = g; } return b.L; },
  "Ward (silhouette K)": P => p.wardAuto(P), "Spectral (eigengap K)": P => p.spectral(P,4,10,true), "Louvain": P => p.louvain(P,10), "Mean shift": P => p.meanshift(P,.08), "DBSCAN (eps .04, min 5)": P => p.dbscan(P,.04,5), "Adaptive DBSCAN": P => p.adaptiveDbscan(P,7,1,2)};
const mine = B24.map(eqd).concat(F.map(eqd)), idx = B24.map(b => C.names.indexOf(b.name)), mean = a => a.reduce((x, y) => x + y, 0)/a.length, rng = p.rng(7);
console.log("Equilibrium + density cuts, all 45 sets:", mean(mine).toFixed(3));
for(const [k, f] of Object.entries(M)){ const v = idx.map(i => C.per[k][i]).concat(F.map(s => p.ari(s.L, f(s.P)))), d = mine.map((x, i) => x - v[i]), bs = [];
  for(let t=0;t<10000;t++){ let s = 0; for(let q=0;q<d.length;q++) s += d[Math.floor(rng.u()*d.length)]; bs.push(s/d.length); } bs.sort((x, y) => x - y);
  console.log("  " + k.padEnd(26), mean(v).toFixed(3), " diff", (mean(d) >= 0 ? "+" : "") + mean(d).toFixed(3), `[${bs[250].toFixed(3)}, ${bs[9750].toFixed(3)}]`, `W-L ${d.filter(x => x > .01).length}-${d.filter(x => x < -.01).length}`, bs[250] > 0 ? "CLEARLY AHEAD" : ""); }
