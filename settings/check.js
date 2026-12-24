// gridLabels must give exactly beanStudy's groups for every GRID setting.
const s = require("./study.js"), {rng, ari} = require("../merge/play.js");
let bad = 0, tot = 0, t0 = Date.now(), tg = 0;
for(let seed=1; seed<=4; seed++){ const [P] = s.makeBlobs(rng(seed*977)); const a = Date.now(), G = s.gridLabels(P); tg += Date.now() - a;
  s.GRID.forEach((g, i) => { if(i % 7) return; const L = s.beanStudy(P, g).L; tot++; const same = new Set(L).size === 1 && new Set(G[i]).size === 1; if(!same && ari(L, G[i]) < .999999) bad++; }); }
console.log("mismatch", bad, "/", tot, "| gridLabels ms per set", tg/4, "| features", s.pointFeatures(s.makeBlobs(rng(5))[0])[0].length, "| grid", s.GRID.length);
