// Dumps everything the paper's figures need, computed with the page's own code (play.js, features.js, combine_page.js).
const fs = require("fs"), M = __dirname + "/../merge/";
const src = fs.readFileSync(M + "play.js", "utf8").replace(/^module\.exports.*$/m, "") +
  fs.readFileSync(M + "features.js", "utf8").replace(/^module\.exports.*$/m, "").replace(/^const d2 = .*$/m, "") +
  "let LEARNED = null;\n" + fs.readFileSync(M + "combine_page.js", "utf8");
const C = JSON.parse(fs.readFileSync(process.env.HOME + "/Desktop/Learning to Cluster/site/cluster_lab/combine.json"));
const B = JSON.parse(fs.readFileSync(M + "bench.json"));
const go = new Function("C", "B", src + `
  const pick = ["fcps/target","graves/ring_noisy","sipu/a1","sipu/compound","wut/smile","sipu/r15","graves/zigzag","sipu/spiral","wut/stripes","wut/mk1"];
  const sets = [{name: "Two rings (made up)", ...(() => { const [P,L] = GEN.rings(rng(11)); return {P, L}; })()}].concat(pick.map(n => ({name: n, ...B.find(b => b.name === n)})));
  return sets.map(s => {
    const plain = beanPeaks(s.P, 30, 1.5, 1); const Fp = PEAKVIEW.F;
    const pieces = beanPeaks(s.P, 30, C.size, 1); const pv = PEAKVIEW;
    const learned = learnedCombine(s.P, C), info = {...LEARNED};
    const img = L => { const sz = {}; L.forEach(v => sz[v] = (sz[v]||0) + 1); const big = L.map(v => sz[v] >= Math.max(5, .03*L.length) ? v : -1); return Array.from(groupBlobs(s.P, big, pv.F, 150)); };   // blobs for real groups only (tiny outlier groups would flood the empty space)
    return {name: s.name, P: s.P, L: s.L, plain, pieces, learned, info, ari: {plain: ari(s.L, plain), learned: ari(s.L, learned)},
            blobPlain: img(plain), blobLearned: img(learned), blobPieces: img(pieces), pal: PAL};
  });`);
fs.writeFileSync(__dirname + "/figdata.json", JSON.stringify(go(C, B)));
console.log("ok");
