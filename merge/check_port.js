// checks the page's JavaScript transformer gives the same benchmark answers as train.py (exported seed-0 model)
const fs = require("fs");
const strip = f => fs.readFileSync(f, "utf8").replace(/^module\.exports.*$/m, "").replace(/^const d2 = .*$/m, "");
const C = JSON.parse(fs.readFileSync(process.env.HOME + "/Desktop/Learning to Cluster/site/cluster_lab/combine.json"));
const run = new Function("C", "B", fs.readFileSync("play.js", "utf8").replace(/^module\.exports.*$/m, "") + strip("features.js") + "let LEARNED = null;\n" + fs.readFileSync("combine_page.js", "utf8") +
  "\nreturn B.map(b => ari(b.L, learnedCombine(b.P, C)));");
const B = JSON.parse(fs.readFileSync("bench.json")), R = JSON.parse(fs.readFileSync("out/results.json"));
const js = run(C, B), py = R.models.transformer_s0.bench;
let mx = 0; js.forEach((v,i) => mx = Math.max(mx, Math.abs(v - py[i])));
console.log("size", C.size, C.rule, C.thr, "| JS mean", (js.reduce((a,b)=>a+b,0)/js.length).toFixed(4), "Python mean", (py.reduce((a,b)=>a+b,0)/py.length).toFixed(4), "max diff", mx.toFixed(4));
