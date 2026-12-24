// Every playground method at its automatic settings (as the page's "Run all") on the 56 classic 2-D benchmarks,
// next to the learned combine. "given true K" rows are told the right number of groups (an unfair advantage).
const fs = require("fs"), p = require("./play.js");
const B = JSON.parse(fs.readFileSync("bench.json")), R = JSON.parse(fs.readFileSync("out/results.json"));
const tr = R.bench_names.map((_,i) => (R.models.transformer_s0.bench[i] + R.models.transformer_s1.bench[i]) / 2);
const M = {
  "k-means (silhouette K)": P => p.bestK(P, k => p.kmeans(P,k), 2, 10),
  "GMM (BIC K)": P => { let b = null; for(let k=1;k<=8;k++){ const g = p.gmm(P,k); if(!b || g.bic < b.bic) b = g; } return b.L; },
  "DBSCAN (eps .04, min 5)": P => p.dbscan(P,.04,5),
  "Adaptive DBSCAN": P => p.adaptiveDbscan(P,7,1,2),
  "Ward (silhouette K)": P => p.wardAuto(P),
  "Spectral (eigengap K)": P => p.spectral(P,4,10,true),
  "Louvain": P => p.louvain(P,10),
  "Mean shift": P => p.meanshift(P,.08),
  "Overlap peaks, ovals": P => p.overlapPeaks(P,20,2,0,false,1),
  "Pull peaks, auto (plateau)": P => p.plateauPull(P),
  "k-means, given true K": (P,K) => p.kmeans(P,K),
  "GMM, given true K": (P,K) => p.gmm(P,K).L,
  "Ward, given true K": (P,K) => p.linkage(P,K,"ward"),
  "Single linkage, given true K": (P,K) => p.linkage(P,K,"single"),
  "Average linkage, given true K": (P,K) => p.linkage(P,K,"average"),
  "Spectral, given true K": (P,K) => p.spectral(P,K,10,false),
};
const rows = [], per = {};
for(const [name, fn] of Object.entries(M)){
  const t = Date.now(), sc = B.map(b => p.ari(b.L, fn(b.P, new Set(b.L).size)));
  per[name] = sc; rows.push([name, sc.reduce((a,b)=>a+b,0)/sc.length, sc.filter((v,i) => tr[i] > v + .01).length, sc.filter((v,i) => tr[i] < v - .01).length]);
  process.stderr.write(`${name} ${((Date.now()-t)/1000).toFixed(0)}s\n`);
}
rows.push(["LEARNED COMBINE (transformer, 2 seeds)", tr.reduce((a,b)=>a+b,0)/tr.length, "-", "-"]);
for(const [k,v] of Object.entries(R.base)) rows.push(["bean: " + k, v.reduce((a,b)=>a+b,0)/v.length, v.filter((x,i) => tr[i] > x + .01).length, v.filter((x,i) => tr[i] < x - .01).length]);
rows.sort((a,b) => b[1]-a[1]).forEach(r => console.log(`${r[0].padEnd(42)} ${r[1].toFixed(3)}   learned better on ${r[2]}, worse on ${r[3]}`));
fs.writeFileSync("out/compare.json", JSON.stringify({names: R.bench_names, learned: tr, per}));
