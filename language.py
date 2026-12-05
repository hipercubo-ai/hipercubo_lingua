"""
hipercubo_lingua: language detection with a single Hipercubo neuron.

An 8D hypercube has 256 cells and 16 faces: one face per language. Each piece
of the text (a character 2- to 4-gram, or the whole word) goes through a hash
(crc32) and picks a row of the table, which says where it deposits energy.

Usage:
    python3 language.py train                         # ~3 min on CPU → model-16.pt
    python3 language.py predict "the cat climbed onto the roof"
    python3 language.py export                        # → lib/hipercubo_lingua.js (int3)
    python3 language.py export --bits 4               # → lib/hipercubo_lingua-int4.js

Data: papluca/language-identification (Hugging Face), files train.csv,
valid.csv and test.csv in the data/ folder.
"""
import argparse
import base64
import csv
import json
import random
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hipercubo import Neuron, batch

HERE = Path(__file__).parent
MODEL = HERE / "model-16.pt"
LANGUAGES = ["ar", "bg", "de", "el", "en", "es", "fr", "hi", "it", "ja", "nl", "pl", "pt", "ru", "sw", "tr"]
NAMES = {"ar": "Arabic", "bg": "Bulgarian", "de": "German", "el": "Greek", "en": "English", "es": "Spanish",
         "fr": "French", "hi": "Hindi", "it": "Italian", "ja": "Japanese", "nl": "Dutch", "pl": "Polish",
         "pt": "Portuguese", "ru": "Russian", "sw": "Swahili", "tr": "Turkish"}


def pieces(text, buckets):
    """Character 2- to 4-grams of " text " plus the whole words, as hash ids."""
    t = f" {text.lower()} "
    keys = [f"{n}:{t[i:i + n]}" for n in (2, 3, 4) for i in range(len(t) - n + 1)]
    keys += [f"w:{w}" for w in text.lower().split()]
    return [zlib.crc32(k.encode()) % buckets for k in keys] or [0]


def load(folder, split, max_chars, buckets, rng):
    """Each text becomes a random snippet of up to max_chars characters (the task is hard on purpose)."""
    with open(Path(folder) / f"{split}.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["labels"] in LANGUAGES]
    X, y = [], []
    for r in rows:
        t = r["text"]
        if max_chars and len(t) > max_chars:
            i = rng.randrange(len(t) - max_chars + 1)
            t = t[i:i + max_chars]
        X.append(pieces(t, buckets))
        y.append(LANGUAGES.index(r["labels"]))
    return X, torch.tensor(y)


def classify(m, X, bs=256):
    with torch.no_grad():
        return torch.cat([m(*batch(X[i:i + bs])).argmax(-1) for i in range(0, len(X), bs)])


def open_model():
    saved = torch.load(MODEL)
    a = saved["args"]
    m = Neuron(d=a["d"], classes=16, buckets=a["buckets"])
    m.load_state_dict(saved["state"])
    m.eval()
    return m, a


def train(args):
    rng = random.Random(0)
    Xtr, ytr = load(args.data, "train", args.max_chars, args.buckets, rng)
    Xva, yva = load(args.data, "valid", args.max_chars, args.buckets, rng)
    Xte, yte = load(args.data, "test", args.max_chars, args.buckets, rng)
    print(f"16 languages · {args.d}D hypercube ({2 ** args.d} cells, {2 * args.d} faces) · "
          f"snippets of up to {args.max_chars} characters")
    torch.manual_seed(0)
    m = Neuron(d=args.d, classes=16, buckets=args.buckets)
    opt = torch.optim.Adam(m.parameters(), lr=0.05)
    g = torch.Generator().manual_seed(0)
    best, state = -1.0, None
    for ep in range(args.epochs):
        t0 = time.time()
        order = torch.randperm(len(Xtr), generator=g).tolist()
        for i in range(0, len(order), 128):
            idx = order[i:i + 128]
            loss = F.cross_entropy(m(*batch([Xtr[k] for k in idx])), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = (classify(m, Xva) == yva).float().mean().item()
        print(f"  epoch {ep + 1}: validation {acc:.2%} ({time.time() - t0:.0f}s)", flush=True)
        if acc > best:
            best, state = acc, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state)
    print(f"test: {(classify(m, Xte) == yte).float().mean().item():.2%}")
    torch.save({"args": {"d": args.d, "buckets": args.buckets}, "state": state}, MODEL)


def predict(args):
    m, a = open_model()
    with torch.no_grad():
        frac = m(*batch([pieces(args.text, a["buckets"])]))[0] / m.scale   # fraction of the energy per face
    print(f"  {NAMES[LANGUAGES[frac.argmax()]]}  (fraction of the energy that drains through each face)")
    for v, k in zip(*frac.topk(5)):
        print(f"  {NAMES[LANGUAGES[k]]:<11} {v:6.1%}  {'█' * round(30 * v.item())}")


# ---------------------------------------------------------------------------
# One-file JavaScript library
# ---------------------------------------------------------------------------
JS = """/*! hipercubo_lingua.js · language detector made of one neuron (8D hypercube, 16 languages) */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.HipercuboLingua = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  var M = __MODEL__;
  var T = __TABLE__;
  var bytes = typeof atob === "function"
    ? Uint8Array.from(atob(T), function (c) { return c.charCodeAt(0); })
    : new Uint8Array(Buffer.from(T, "base64"));
  var D = M.d, CELLS = 1 << D, C = M.l.length, B = M.b, Q = (1 << (B - 1)) - 1, K = D + 2;

  var CRC = new Uint32Array(256);
  for (var n = 0; n < 256; n++) { var c = n; for (var k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; CRC[n] = c >>> 0; }
  // crc32 over the UTF-8 bytes of code points, without building strings
  function crcByte(c, b) { return CRC[(c ^ b) & 0xFF] ^ (c >>> 8); }
  function crcPoint(c, p) {
    if (p < 0x80) return crcByte(c, p);
    if (p < 0x800) return crcByte(crcByte(c, 0xC0 | (p >> 6)), 0x80 | (p & 63));
    if (p < 0x10000) return crcByte(crcByte(crcByte(c, 0xE0 | (p >> 12)), 0x80 | ((p >> 6) & 63)), 0x80 | (p & 63));
    return crcByte(crcByte(crcByte(crcByte(c, 0xF0 | (p >> 18)), 0x80 | ((p >> 12) & 63)), 0x80 | ((p >> 6) & 63)), 0x80 | (p & 63));
  }
  // bucket of the key prefix + points[i .. i + len)
  function bucket(prefix, points, i, len) {
    var c = 0xFFFFFFFF;
    c = crcByte(crcByte(c, prefix), 58);                   // "2:", "3:", "4:" or "w:"
    for (var k = i; k < i + len; k++) c = crcPoint(c, points[k]);
    return ((c ^ 0xFFFFFFFF) >>> 0) % M.n;
  }
  function points(s) { var out = []; for (var ch of s) out.push(ch.codePointAt(0)); return out; }

  // number j of bucket i, unpacked from B bits
  function param(i, j) {
    var p = (i * K + j) * B, v = 0;
    for (var t = 0; t < B; t++, p++) v |= ((bytes[p >> 3] >> (p & 7)) & 1) << t;
    return (v - Q) * M.e[j];
  }
  function softplus(x) { return Math.log1p(Math.exp(-Math.abs(x))) + Math.max(x, 0); }

  // the text becomes pieces (character 2- to 4-grams plus whole words); count how often each bucket shows up
  function count(text) {
    var low = text.toLowerCase(), t = points(" " + low + " "), counts = new Map(), id;
    for (var n = 2; n <= 4; n++) for (var i = 0; i + n <= t.length; i++) {
      id = bucket(48 + n, t, i, n); counts.set(id, (counts.get(id) || 0) + 1);
    }
    low.split(/\\s+/).forEach(function (w) {
      if (!w) return;
      var p = points(w); id = bucket(119, p, 0, p.length); counts.set(id, (counts.get(id) || 0) + 1);
    });
    return counts;
  }

  // each bucket deposits a gaussian blob of energy on the cells. On the corners of a cube the
  // gaussian splits into one factor per axis, so the 256 cells are built by doubling, axis by axis
  var e = new Float64Array(CELLS), f = new Float64Array(CELLS), g0 = new Float64Array(D), g1 = new Float64Array(D);
  function detect(text) {
    e.fill(0);
    count(text).forEach(function (times, id) {
      var width = 0.4 + softplus(param(id, D)) * 0.5, dose = softplus(param(id, D + 1)), k2 = 1 / (2 * width * width), s = 1;
      for (var a = 0; a < D; a++) {
        var c = Math.tanh(param(id, a)) * 0.5;
        g0[a] = Math.exp(-(c + 0.5) * (c + 0.5) * k2); g1[a] = Math.exp(-(c - 0.5) * (c - 0.5) * k2); s *= g0[a] + g1[a];
      }
      f[0] = 1;
      for (var a = 0, size = 1; a < D; a++, size *= 2)
        for (var i = size - 1; i >= 0; i--) { f[2 * i + 1] = f[i] * g1[a]; f[2 * i] = f[i] * g0[a]; }
      var w = times * dose / s;
      for (var c = 0; c < CELLS; c++) e[c] += f[c] * w;
    });
    // the matrix carries the energy to the faces
    var mass = 0;
    for (var c = 0; c < CELLS; c++) mass += e[c];
    var z = new Float64Array(C), mx = -Infinity, sum = 0;
    for (var c = 0; c < CELLS; c++) { var ec = e[c]; if (ec) for (var k = 0; k < C; k++) z[k] += ec * M.m[c * C + k]; }
    for (var k = 0; k < C; k++) { z[k] = z[k] / (mass || 1) * M.s; mx = Math.max(mx, z[k]); }
    var all = M.l.map(function (code, k) { var p = Math.exp(z[k] - mx); sum += p; return { language: code, name: M.names[k], p: p }; });
    all.forEach(function (r) { r.p /= sum; });
    all.sort(function (a, b) { return b.p - a.p; });
    return { language: all[0].language, name: all[0].name, confidence: all[0].p, all: all };
  }

  return { detect: detect, languages: M.l.slice() };
});
"""


def export(args):
    """Table at `bits` per number (one scale per column, bit-packed, base64) and the hypercube
    already compiled into a cells × languages matrix."""
    m, a = open_model()
    with torch.no_grad():
        W = m.table.weight.numpy()
        mat = m.hipercubo.matrix()[:, :16].numpy()
    q = 2 ** (args.bits - 1) - 1
    scale = np.abs(W).max(0) / q
    ints = (np.clip(np.round(W / scale), -q, q) + q).astype(np.uint32).ravel()
    bits = ((ints[:, None] >> np.arange(args.bits)) & 1).astype(np.uint8).ravel()   # least significant bit first
    table = np.packbits(bits, bitorder="little").tobytes()
    model = {"d": a["d"], "b": args.bits, "n": W.shape[0], "s": round(m.scale.item(), 4),
             "e": [float(f"{v:.6g}") for v in scale], "m": [round(float(v), 5) for v in mat.ravel()],
             "l": LANGUAGES, "names": [NAMES[c] for c in LANGUAGES]}
    js = JS.replace("__MODEL__", json.dumps(model, ensure_ascii=False, separators=(",", ":")))
    js = js.replace("__TABLE__", json.dumps(base64.b64encode(table).decode()))
    out = HERE / "lib" / ("hipercubo_lingua.js" if args.bits == 3 else f"hipercubo_lingua-int{args.bits}.js")
    out.write_text(js, encoding="utf-8")
    print(f"{out.relative_to(HERE)}: {len(js.encode()) / 1e6:.2f} MB (table {len(table) / 1e6:.2f} MB in binary)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default=str(HERE / "data"))
    t.add_argument("--d", type=int, default=8)
    t.add_argument("--buckets", type=int, default=200_000)
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--max-chars", type=int, default=20)
    p = sub.add_parser("predict")
    p.add_argument("text")
    e = sub.add_parser("export")
    e.add_argument("--bits", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(6)
    {"train": train, "predict": predict, "export": export}[args.cmd](args)


if __name__ == "__main__":
    main()
