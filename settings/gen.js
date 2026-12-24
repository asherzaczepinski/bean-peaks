// Practice data for the settings finder, on the box.
//   node gen.js synth <seed0> <count> <out.jsonl>   made-up clustering sets: point features + the score of every setting
//   node gen.js bench <out.json>                    the 24 ordinary-clustering benchmarks (TEST ONLY) + baselines
// Sets with seed % 10 == 0 are held out (choosing between models); they also get the self-grade pick.
const fs = require("fs"), path = require("path");
const s = require("./study.js"), p = require("../merge/play.js");
const r4 = x => +x.toFixed(4), r3 = x => +x.toFixed(3);

function record(P, L, name, extra){
  const G = s.gridLabels(P), aris = G.map(g => r4(p.ari(L, g))), rec = {name, n: P.length, feat: s.pointFeatures(P).map(v => v.map(r3)), aris, k: new Set(L).size};
  if(extra){
    // no-label baselines: the setting with the best self-grade, and the playground's own tuner (nudges k, size, bend)
    let bi = 0, bg = -Infinity; G.forEach((g, i) => { const v = p.selfGrade(P, g).grade; if(v > bg){ bg = v; bi = i; } });
    rec.sgpick = bi;
    rec.tuned = r4(p.ari(L, p.runOn("bean", P, p.tuneSettings("bean", P, {k: 30, c: 1.5, bend: 1}).settings)));
  }
  return rec;
}

const [mode, a1, a2, a3] = process.argv.slice(2);
if(mode === "synth"){
  const seed0 = +a1, cnt = +a2, out = fs.openSync(a3, "w");
  for(let sd=seed0; sd<seed0+cnt; sd++){ const [P, L] = s.makeBlobs(p.rng(7919*sd + 13)); fs.writeSync(out, JSON.stringify(record(P, L, "s" + sd, sd % 10 === 0)) + "\n"); }
  fs.closeSync(out);
} else if(mode === "bench"){
  const B = JSON.parse(fs.readFileSync(path.join(__dirname, "../merge/bench.json"))).filter(b => s.BLOBSETS.includes(b.name));
  const res = B.map(b => { const r = record(b.P, b.L, b.name, true); process.stderr.write(`${b.name} default ${r.aris[s.DEFIDX]} best ${Math.max(...r.aris)} sg ${r.aris[r.sgpick]} tuned ${r.tuned}\n`); return r; });
  fs.writeFileSync(a1, JSON.stringify(res));
}
