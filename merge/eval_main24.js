// Equilibrium (plain average) and Equilibrium + density cuts on the main 24 sets, with paired bootstrap vs each method
const R = require("path").join(__dirname, ".."), p = require(R + "/merge/play.js"), S = require(R + "/settings/study.js");
const C = require(R + "/merge/out/compare.json"), B = require(R + "/merge/bench.json").filter(b => S.BLOBSETS.includes(b.name));
const xc = v => .2*Math.pow(40, v), XS = [...Array(40)].map((_, i) => xc(i/39)), mean = a => a.reduce((x, y) => x + y, 0)/a.length, rng = p.rng(7);
const per = B.map(b => { const sw = S.makeSweeper(b.P, {k: 30, bend: 1, stretch: 1, floor: .15, reach: 1, minsize: 1, rule: "kth"}), e = S.equilibriumLabels(b.P, XS.map(c => sw(c, 0).L), sw.D, {plain: true}).L, d = S.densitySplit(b.P, e, {D: sw.D, dip: .3, z: 2});
  return {name: b.name, eq: p.ari(b.L, e), ds: p.ari(b.L, d.L), cuts: d.splits}; });
console.log("eq", mean(per.map(r => r.eq)).toFixed(3), "eq+density", mean(per.map(r => r.ds)).toFixed(3), "cuts", per.reduce((s, r) => s + r.cuts, 0));
per.forEach(r => console.log("  " + r.name.padEnd(18), r.eq.toFixed(3), r.ds.toFixed(3), r.cuts));
const idx = B.map(b => C.names.indexOf(b.name)), mine = per.map(r => r.ds);
for(const k of ["Ward (silhouette K)", "GMM (BIC K)", "k-means (silhouette K)", "Mean shift", "Spectral (eigengap K)", "Louvain", "Adaptive DBSCAN", "DBSCAN (eps .04, min 5)"]){
  const v = idx.map(i => C.per[k][i]), d = mine.map((x, i) => x - v[i]), bs = []; for(let t=0;t<10000;t++){ let s = 0; for(let q=0;q<d.length;q++) s += d[Math.floor(rng.u()*d.length)]; bs.push(s/d.length); } bs.sort((x, y) => x - y);
  console.log("VS", k, mean(v).toFixed(3), (mean(d) >= 0 ? "+" : "") + mean(d).toFixed(3), bs[250].toFixed(2), bs[9750].toFixed(2), d.filter(x => x > .01).length, d.filter(x => x < -.01).length, 24 - d.filter(x => Math.abs(x) > .01).length); }
