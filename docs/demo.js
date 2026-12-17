/* In-browser inference for Ghostwriter TF-IDF + LR detectors (v1 and v2).
   Loads docs/assets/demo_model_v2.json (default) or docs/assets/demo_model.json (v1).
   Works in the browser (window.GhostwriterDemo) and in Node (module.exports). */
(function (root) {
  "use strict";

  var MAP = [["\u2018", "'"], ["\u2019", "'"], ["\u201c", '"'], ["\u201d", '"'], ["\u2013", "-"], ["\u2014", " - "],
             ["\u2026", "..."], ["\u00a0", " "], ["\u2011", "-"], ["\u2010", "-"], ["\u0060\u0060", '"'], ["''", '"']];
  function normalize(t) {
    t = t.normalize("NFKC");
    for (var i = 0; i < MAP.length; i++) t = t.split(MAP[i][0]).join(MAP[i][1]);
    t = t.replace(/ ([.,!?;:%)]}])/g, "$1");
    t = t.replace(/([([{$]) /g, "$1");
    t = t.replace(/ (n't|'s|'re|'ve|'m|'ll|'d)\b/g, "$1");
    t = t.replace(/" (.*?) "/g, '"$1"');
    t = t.replace(/([a-z][.!?])([A-Z][a-z])/g, "$1 $2");
    t = t.replace(/\s+/g, " ").replace(/^ | $/g, "");
    return t;
  }
  function normalizeV2(t) {
    t = t.normalize("NFKC");
    for (var i = 0; i < MAP.length; i++) t = t.split(MAP[i][0]).join(MAP[i][1]);
    t = t.replace(/^hrase\.\s*/, "");
    t = t.replace(/^#{1,6}\s+/gm, "");
    t = t.replace(/^\s*[-*_]{3,}\s*$/gm, " ");
    t = t.replace(/^\s*[-*+]\s+/gm, "");
    t = t.replace(/^\s*>\s*/gm, "");
    t = t.replace(/\*\*(.+?)\*\*/g, "$1");
    t = t.replace(/__(.+?)__/g, "$1");
    t = t.replace(/(^|[^\w])\*(.+?)\*(?=[^\w]|$)/g, "$1$2");
    t = t.replace(/`([^`]+)`/g, "$1");
    t = t.replace(/\[([^\]]+)\]\([^)]+\)/g, "$1");
    t = t.replace(/ ([.,!?;:%)]}])/g, "$1");
    t = t.replace(/([([{$]) /g, "$1");
    t = t.replace(/ (n't|'s|'re|'ve|'m|'ll|'d)\b/g, "$1");
    t = t.replace(/" (.*?) "/g, '"$1"');
    t = t.replace(/([a-z][.!?])([A-Z][a-z])/g, "$1 $2");
    t = t.replace(/\s+/g, " ").replace(/^ | $/g, "");
    return t;
  }
  function truncateWords(t, n) {
    var w = t.split(" ").filter(Boolean);
    return w.length <= n ? t : w.slice(0, n).join(" ");
  }

  function b64ToF32(b64) {
    var bin;
    if (typeof Buffer !== "undefined") { var b = Buffer.from(b64, "base64"); bin = new Uint8Array(b.buffer, b.byteOffset, b.length); }
    else { var s = atob(b64); bin = new Uint8Array(s.length); for (var i = 0; i < s.length; i++) bin[i] = s.charCodeAt(i); }
    return new Float32Array(bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length));
  }

  function prepare(m) {
    var chars = m.char.vocab.split("\n"), words = m.word.vocab.split("\n");
    var ic = new Map(), iw = new Map();
    for (var i = 0; i < chars.length; i++) ic.set(chars[i], i);
    for (var j = 0; j < words.length; j++) iw.set(words[j], chars.length + j);
    return {
      format: m.format || "ghostwriter-tfidf-lr-v1",
      classes: m.classes, idxChar: ic, idxWord: iw, nChar: chars.length,
      idf: b64ToF32(m.idf), wb: b64ToF32(m.binary.weights),
      wm: m.attribution.weights.map(b64ToF32),
      ib: m.binary.intercept, im: m.attribution.intercept, thr: m.binary.threshold,
      tokenRe: new RegExp("[\\p{L}\\p{N}_][\\p{L}\\p{N}_]+", "gu")
    };
  }

  function charCounts(t) {
    var cc = new Map();
    var ws = t.toLowerCase().replace(/\s\s+/g, " ").split(/\s+/).filter(Boolean);
    for (var k = 0; k < ws.length; k++) {
      var w = Array.from(" " + ws[k] + " ");
      for (var n = 2; n <= 5; n++) {
        var off = 0, g = w.slice(off, off + n).join("");
        cc.set(g, (cc.get(g) || 0) + 1);
        while (off + n < w.length) { off++; g = w.slice(off, off + n).join(""); cc.set(g, (cc.get(g) || 0) + 1); }
        if (off === 0) break;
      }
    }
    return cc;
  }
  function wordCounts(t, re) {
    var toks = t.toLowerCase().match(re) || [], wc = new Map();
    for (var i = 0; i < toks.length; i++) {
      wc.set(toks[i], (wc.get(toks[i]) || 0) + 1);
      if (i + 1 < toks.length) { var bg = toks[i] + " " + toks[i + 1]; wc.set(bg, (wc.get(bg) || 0) + 1); }
    }
    return wc;
  }
  function tfidf(counts, idx, idf) {
    var v = [], sq = 0;
    counts.forEach(function (c, g) {
      var j = idx.get(g);
      if (j !== undefined) { var x = (1 + Math.log(c)) * idf[j]; v.push([j, x]); sq += x * x; }
    });
    var nrm = Math.sqrt(sq) || 1;
    return v.map(function (p) { return [p[0], p[1] / nrm]; });
  }

  function predict(M, text, opts) {
    opts = opts || {};
    var normFn = (M.format === "ghostwriter-tfidf-lr-v2") ? normalizeV2 : normalize;
    var t = opts.prenormalized ? text : normFn(text);
    if (opts.maxWords) t = truncateWords(t, opts.maxWords);
    var vec = tfidf(charCounts(t), M.idxChar, M.idf).concat(tfidf(wordCounts(t, M.tokenRe), M.idxWord, M.idf));
    var zb = M.ib, K = M.classes.length, zm = M.im.slice();
    for (var i = 0; i < vec.length; i++) {
      var j = vec[i][0], x = vec[i][1];
      zb += x * M.wb[j];
      for (var k = 0; k < K; k++) zm[k] += x * M.wm[k][j];
    }
    var pAI = 1 / (1 + Math.exp(-zb));
    var mx = Math.max.apply(null, zm), ex = zm.map(function (z) { return Math.exp(z - mx); }), s = ex.reduce(function (a, b) { return a + b; }, 0);
    var probs = ex.map(function (e) { return e / s; });
    var top = probs.indexOf(Math.max.apply(null, probs));
    return { normalized: t, words: t ? t.split(" ").length : 0, features: vec.length, p_ai: pAI, threshold: M.thr,
             verdict: pAI >= M.thr ? "AI" : "human", probs: probs, top: M.classes[top] };
  }

  var api = { normalize: normalize, normalizeV2: normalizeV2, truncateWords: truncateWords, prepare: prepare, predict: predict };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.GhostwriterDemo = api;
})(typeof window !== "undefined" ? window : globalThis);
