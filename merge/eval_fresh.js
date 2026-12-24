const R = require("path").join(__dirname, ".."), fs = require("fs"), zlib = require("zlib"), p = require(R + "/merge/play.js"), S = require(R + "/settings/study.js");
const dir = R + "/merge/data/fresh", rd = f => zlib.gunzipSync(fs.readFileSync(dir + "/" + f)).toString().trim().split("\n");
// rebuilds fresh.json from the downloaded .gz files if they are there (gagolews/clustering-data-v1), else reads it
const haveGz = fs.existsSync(dir + "/g2mg_2_10.data.gz"), sets = [];
if(haveGz) for(const b of ["g2mg", "h2mg"]) for(const o of [10,20,30,40,50,60,70,80,90]){ const nm = `${b}_2_${o}`, X = rd(nm + ".data.gz").map(l => l.trim().split(/\s+/).map(Number)), Y = rd(nm + ".labels0.gz").map(Number);
  const r = p.rng(1000 + o + (b === "h2mg" ? 7 : 0)), idx = [...X.keys()]; for(let i = idx.length - 1; i > 0; i--){ const j = Math.floor(r.u()*(i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
  const pick = idx.slice(0, 260), lo = [0, 1].map(d => Math.min(...pick.map(i => X[i][d]))), hi = [0, 1].map(d => Math.max(...pick.map(i => X[i][d])));
  sets.push({name: nm, P: pick.map(i => [0, 1].map(d => .05 + .9*(X[i][d] - lo[d])/(hi[d] - lo[d] || 1))), L: pick.map(i => Y[i] - 1)}); }
if(haveGz){ const B = require(R + "/merge/bench.json"); for(const nm of ["fcps/lsun", "sipu/compound", "wut/twosplashes"]) sets.push(B.find(b => b.name === nm)); fs.writeFileSync(dir + "/fresh.json", JSON.stringify(sets)); }
else sets.push(...JSON.parse(fs.readFileSync(dir + "/fresh.json")));
const xc = v => .2*Math.pow(40, v), XS = [...Array(40)].map((_, i) => xc(i/39));
const M = {
  "Equilibrium (plain)": null, "Equilibrium + density cuts": null, "Bean peaks, default size": null,
  "k-means (silhouette K)": P => p.bestK(P, k => p.kmeans(P,k), 2, 10),
  "GMM (BIC K)": P => { let b = null; for(let k=1;k<=8;k++){ const g = p.gmm(P,k); if(!b || g.bic < b.bic) b = g; } return b.L; },
  "Ward (silhouette K)": P => p.wardAuto(P), "Spectral (eigengap K)": P => p.spectral(P,4,10,true), "Louvain": P => p.louvain(P,10),
  "Mean shift": P => p.meanshift(P,.08), "DBSCAN (eps .04, min 5)": P => p.dbscan(P,.04,5), "Adaptive DBSCAN": P => p.adaptiveDbscan(P,7,1,2) };
const sc = {}; for(const k of Object.keys(M)) sc[k] = [];
for(const s of sets){ const sw = S.makeSweeper(s.P, {k: 30, bend: 1, stretch: 1, floor: .15, reach: 1, minsize: 1, rule: "kth"}), Ls = XS.map(c => sw(c, 0).L);
  const e = S.equilibriumLabels(s.P, Ls, sw.D, {plain: true}).L, ed = S.densitySplit(s.P, e, {D: sw.D, dip: .3, z: 2}).L;
  sc["Equilibrium (plain)"].push(p.ari(s.L, e)); sc["Equilibrium + density cuts"].push(p.ari(s.L, ed)); sc["Bean peaks, default size"].push(p.ari(s.L, Ls[21]));
  for(const [k, f] of Object.entries(M)) if(f) sc[k].push(p.ari(s.L, f(s.P))); }
const mean = a => a.reduce((x, y) => x + y, 0)/a.length, rng = p.rng(7);
const boot = (a, b) => { const d = a.map((x, i) => x - b[i]), bs = []; for(let t=0;t<10000;t++){ let s = 0; for(let q=0;q<d.length;q++) s += d[Math.floor(rng.u()*d.length)]; bs.push(s/d.length); } bs.sort((x, y) => x - y); return [mean(d), bs[250], bs[9750], d.filter(x => x > .01).length, d.filter(x => x < -.01).length]; };
console.log(`${sets.length} fresh sets (18 two-group Gaussian mixtures at overlap 10..90 + lsun, compound, twosplashes)`);
for(const mine of ["Equilibrium (plain)", "Equilibrium + density cuts"]){ console.log(`\n${mine}: ${mean(sc[mine]).toFixed(3)}`);
  for(const k of Object.keys(M)) if(k !== mine && !k.startsWith("Equilibrium")){ const [d, lo, hi, w, l] = boot(sc[mine], sc[k]); console.log("  " + k.padEnd(28), mean(sc[k]).toFixed(3), " diff", (d >= 0 ? "+" : "") + d.toFixed(3), `[${lo.toFixed(3)}, ${hi.toFixed(3)}]`, `W-L ${w}-${l}`); } }
console.log("\nper set:"); sets.forEach((s, i) => console.log("  " + s.name.padEnd(16), Object.keys(M).map(k => sc[k][i].toFixed(2)).join(" ")));
console.log("  columns: " + Object.keys(M).join(" | "));
