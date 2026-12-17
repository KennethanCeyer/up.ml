#!/usr/bin/env node
// Trains a compact real 2-layer MLP (144 -> 28 -> 10, ReLU + Softmax) on augmented
// 12x12 bounding-box-normalized handwritten digit strokes so browser canvas drawing
// runs genuine neural inference with strong generalization.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const outPath = path.resolve(__dirname, "../website/src/data/digitWeights.upx");

const GRID = 12;
const IN_DIM = GRID * GRID;
const HIDDEN = 28;
const CLASSES = 10;

// Canonical stroke polylines in normalized [0.15..0.85] space for digits 0..9
// Multiple realistic handwriting variants per digit for robust user drawing recognition.
const TEMPLATES = {
  0: [
    [[[0.5, 0.14], [0.24, 0.28], [0.20, 0.50], [0.26, 0.76], [0.50, 0.86], [0.74, 0.76], [0.80, 0.50], [0.74, 0.26], [0.5, 0.14]]],
    [[[0.5, 0.16], [0.30, 0.34], [0.28, 0.68], [0.50, 0.84], [0.72, 0.68], [0.70, 0.34], [0.5, 0.16]]],
  ],
  1: [
    [[[0.50, 0.14], [0.50, 0.86]]],
    [[[0.36, 0.26], [0.52, 0.14], [0.52, 0.86]]],
    [[[0.36, 0.26], [0.50, 0.14], [0.50, 0.86]], [[0.34, 0.86], [0.68, 0.86]]],
  ],
  2: [
    [[[0.24, 0.28], [0.46, 0.14], [0.72, 0.22], [0.74, 0.42], [0.48, 0.62], [0.22, 0.84], [0.78, 0.84]]],
    [[[0.26, 0.24], [0.54, 0.14], [0.76, 0.32], [0.54, 0.56], [0.24, 0.84], [0.76, 0.84]]],
  ],
  3: [
    [[[0.26, 0.20], [0.56, 0.14], [0.74, 0.28], [0.62, 0.46], [0.42, 0.49], [0.66, 0.54], [0.76, 0.72], [0.54, 0.86], [0.24, 0.80]]],
    [[[0.28, 0.18], [0.70, 0.18], [0.46, 0.48], [0.74, 0.62], [0.64, 0.84], [0.26, 0.82]]],
  ],
  4: [
    [[[0.64, 0.14], [0.22, 0.58], [0.80, 0.58]], [[0.64, 0.14], [0.64, 0.86]]],
    [[[0.28, 0.16], [0.26, 0.54], [0.76, 0.54]], [[0.66, 0.16], [0.66, 0.86]]],
  ],
  5: [
    [[[0.74, 0.16], [0.28, 0.16], [0.26, 0.48], [0.58, 0.46], [0.76, 0.62], [0.64, 0.84], [0.26, 0.82]]],
    [[[0.76, 0.18], [0.30, 0.18], [0.28, 0.46], [0.66, 0.50], [0.72, 0.74], [0.46, 0.86], [0.24, 0.78]]],
  ],
  6: [
    [[[0.66, 0.16], [0.36, 0.26], [0.22, 0.54], [0.28, 0.80], [0.54, 0.86], [0.76, 0.72], [0.70, 0.52], [0.44, 0.48], [0.24, 0.58]]],
    [[[0.58, 0.14], [0.26, 0.44], [0.26, 0.78], [0.54, 0.86], [0.76, 0.68], [0.58, 0.48], [0.28, 0.54]]],
  ],
  7: [
    [[[0.22, 0.16], [0.78, 0.16], [0.42, 0.86]]],
    [[[0.22, 0.18], [0.78, 0.18], [0.52, 0.86]], [[0.38, 0.50], [0.70, 0.50]]],
  ],
  8: [
    [[[0.50, 0.14], [0.28, 0.26], [0.34, 0.44], [0.68, 0.56], [0.74, 0.74], [0.50, 0.86], [0.26, 0.74], [0.32, 0.56], [0.66, 0.44], [0.72, 0.26], [0.50, 0.14]]],
    [[[0.50, 0.48], [0.28, 0.34], [0.32, 0.16], [0.68, 0.16], [0.72, 0.34], [0.50, 0.48], [0.26, 0.64], [0.32, 0.84], [0.68, 0.84], [0.74, 0.64], [0.50, 0.48]]],
  ],
  9: [
    [[[0.72, 0.34], [0.54, 0.16], [0.28, 0.26], [0.28, 0.46], [0.52, 0.52], [0.74, 0.36], [0.68, 0.86]]],
    [[[0.74, 0.30], [0.50, 0.14], [0.26, 0.30], [0.44, 0.50], [0.72, 0.40], [0.56, 0.86], [0.30, 0.84]]],
  ],
};

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function rasterize(strokes, rng, augment) {
  const grid = new Float32Array(IN_DIM);
  const angle = augment ? (rng() - 0.5) * 0.28 : 0;
  const sx = augment ? 0.84 + rng() * 0.30 : 1.0;
  const sy = augment ? 0.84 + rng() * 0.30 : 1.0;
  const tx = augment ? (rng() - 0.5) * 0.14 : 0;
  const ty = augment ? (rng() - 0.5) * 0.14 : 0;
  const radius = augment ? 0.72 + rng() * 0.48 : 0.92;
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);

  const transformPt = ([px, py]) => {
    const cx = (px - 0.5) * sx;
    const cy = (py - 0.5) * sy;
    const rx = cx * cos - cy * sin + 0.5 + tx;
    const ry = cx * sin + cy * cos + 0.5 + ty;
    return [rx * (GRID - 1), ry * (GRID - 1)];
  };

  for (const poly of strokes) {
    for (let s = 0; s < poly.length - 1; s++) {
      const [x0, y0] = transformPt(poly[s]);
      const [x1, y1] = transformPt(poly[s + 1]);
      const steps = 18;
      for (let t = 0; t <= steps; t++) {
        const u = t / steps;
        const px = x0 + (x1 - x0) * u;
        const py = y0 + (y1 - y0) * u;
        for (let gy = 0; gy < GRID; gy++) {
          for (let gx = 0; gx < GRID; gx++) {
            const dx = gx - px;
            const dy = gy - py;
            const d2 = dx * dx + dy * dy;
            const val = Math.exp(-d2 / (2 * radius * radius));
            const idx = gy * GRID + gx;
            if (val > grid[idx]) grid[idx] = val;
          }
        }
      }
    }
  }
  // Normalize max to 1.0
  let mx = 0.001;
  for (let i = 0; i < IN_DIM; i++) if (grid[i] > mx) mx = grid[i];
  for (let i = 0; i < IN_DIM; i++) grid[i] /= mx;
  return grid;
}

const rng = mulberry32(20260420);
const dataset = [];
for (let d = 0; d < CLASSES; d++) {
  const variants = TEMPLATES[d];
  for (const v of variants) {
    dataset.push({ x: rasterize(v, rng, false), y: d });
    for (let k = 0; k < 45; k++) {
      dataset.push({ x: rasterize(v, rng, true), y: d });
    }
  }
}

// Initialize 2-layer MLP: IN_DIM -> HIDDEN -> CLASSES
const W1 = new Float32Array(IN_DIM * HIDDEN);
const b1 = new Float32Array(HIDDEN);
const W2 = new Float32Array(HIDDEN * CLASSES);
const b2 = new Float32Array(CLASSES);

for (let i = 0; i < W1.length; i++) W1[i] = (rng() - 0.5) * Math.sqrt(2 / IN_DIM);
for (let i = 0; i < W2.length; i++) W2[i] = (rng() - 0.5) * Math.sqrt(2 / HIDDEN);

// AdamW state
const makeOpt = (len) => ({ m: new Float32Array(len), v: new Float32Array(len) });
const oW1 = makeOpt(W1.length), ob1 = makeOpt(b1.length), oW2 = makeOpt(W2.length), ob2 = makeOpt(b2.length);

function adamUpdate(param, grad, opt, lr, wd, step) {
  const b1c = 0.9, b2c = 0.999, eps = 1e-8;
  const c1 = 1 - Math.pow(b1c, step);
  const c2 = 1 - Math.pow(b2c, step);
  for (let i = 0; i < param.length; i++) {
    const g = grad[i];
    opt.m[i] = b1c * opt.m[i] + (1 - b1c) * g;
    opt.v[i] = b2c * opt.v[i] + (1 - b2c) * g * g;
    const mh = opt.m[i] / c1;
    const vh = opt.v[i] / c2;
    param[i] = param[i] * (1 - lr * wd) - lr * mh / (Math.sqrt(vh) + eps);
  }
}

const epochs = 85;
let step = 0;
const gW1 = new Float32Array(W1.length);
const gb1 = new Float32Array(b1.length);
const gW2 = new Float32Array(W2.length);
const gb2 = new Float32Array(b2.length);
const h = new Float32Array(HIDDEN);
const logits = new Float32Array(CLASSES);
const probs = new Float32Array(CLASSES);

for (let ep = 1; ep <= epochs; ep++) {
  // Shuffle
  for (let i = dataset.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = dataset[i]; dataset[i] = dataset[j]; dataset[j] = tmp;
  }
  let correct = 0;
  let totalLoss = 0;
  const batchSize = 32;
  const lr = 0.012 * (0.15 + 0.85 * 0.5 * (1 + Math.cos(Math.PI * (ep - 1) / epochs)));

  for (let start = 0; start < dataset.length; start += batchSize) {
    const end = Math.min(dataset.length, start + batchSize);
    const bs = end - start;
    gW1.fill(0); gb1.fill(0); gW2.fill(0); gb2.fill(0);

    for (let bi = start; bi < end; bi++) {
      const { x, y } = dataset[bi];
      for (let j = 0; j < HIDDEN; j++) {
        let sum = b1[j];
        for (let i = 0; i < IN_DIM; i++) sum += x[i] * W1[i * HIDDEN + j];
        h[j] = sum > 0 ? sum : 0;
      }
      let maxL = -1e9;
      for (let c = 0; c < CLASSES; c++) {
        let sum = b2[c];
        for (let j = 0; j < HIDDEN; j++) sum += h[j] * W2[j * CLASSES + c];
        logits[c] = sum;
        if (sum > maxL) maxL = sum;
      }
      let expSum = 0;
      for (let c = 0; c < CLASSES; c++) {
        probs[c] = Math.exp(logits[c] - maxL);
        expSum += probs[c];
      }
      let bestC = 0;
      for (let c = 0; c < CLASSES; c++) {
        probs[c] /= expSum;
        if (probs[c] > probs[bestC]) bestC = c;
      }
      if (bestC === y) correct++;
      totalLoss -= Math.log(Math.max(probs[y], 1e-9));

      // Backprop
      for (let c = 0; c < CLASSES; c++) {
        const dL = (probs[c] - (c === y ? 1 : 0)) / bs;
        gb2[c] += dL;
        for (let j = 0; j < HIDDEN; j++) {
          gW2[j * CLASSES + c] += h[j] * dL;
        }
      }
      for (let j = 0; j < HIDDEN; j++) {
        if (h[j] <= 0) continue;
        let dh = 0;
        for (let c = 0; c < CLASSES; c++) {
          const dL = (probs[c] - (c === y ? 1 : 0)) / bs;
          dh += dL * W2[j * CLASSES + c];
        }
        gb1[j] += dh;
        for (let i = 0; i < IN_DIM; i++) {
          gW1[i * HIDDEN + j] += x[i] * dh;
        }
      }
    }
    step++;
    adamUpdate(W1, gW1, oW1, lr, 0.002, step);
    adamUpdate(b1, gb1, ob1, lr, 0.0, step);
    adamUpdate(W2, gW2, oW2, lr, 0.002, step);
    adamUpdate(b2, gb2, ob2, lr, 0.0, step);
  }
  if (ep === 1 || ep === epochs) {
    console.log(`epoch ${ep}: loss=${(totalLoss / dataset.length).toFixed(4)} acc=${((correct / dataset.length) * 100).toFixed(1)}%`);
  }
}

// Quantize symmetrically to Int8 (compact + matching up.ml INT8 inference)
function quantizeInt8(arr) {
  let maxAbs = 1e-6;
  for (let i = 0; i < arr.length; i++) {
    const a = Math.abs(arr[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const scale = maxAbs / 127;
  const q = Array.from(arr, (v) => Math.max(-127, Math.min(127, Math.round(v / scale))));
  return { scale: Number(scale.toFixed(6)), q };
}

const qW1 = quantizeInt8(W1);
const qW2 = quantizeInt8(W2);
const rb1 = Array.from(b1, (v) => Number(v.toFixed(4)));
const rb2 = Array.from(b2, (v) => Number(v.toFixed(4)));

// Verify INT8 accuracy on canonical digits
let canonOk = 0;
for (let d = 0; d < CLASSES; d++) {
  const x = rasterize(TEMPLATES[d][0], rng, false);
  const hh = new Float32Array(HIDDEN);
  for (let j = 0; j < HIDDEN; j++) {
    let s = rb1[j];
    for (let i = 0; i < IN_DIM; i++) s += x[i] * qW1.q[i * HIDDEN + j] * qW1.scale;
    hh[j] = s > 0 ? s : 0;
  }
  let bestC = 0, bestV = -1e9;
  for (let c = 0; c < CLASSES; c++) {
    let s = rb2[c];
    for (let j = 0; j < HIDDEN; j++) s += hh[j] * qW2.q[j * CLASSES + c] * qW2.scale;
    if (s > bestV) { bestV = s; bestC = c; }
  }
  if (bestC === d) canonOk++;
}
console.log(`INT8 canonical check: ${canonOk}/10`);

// Also export canonical strokes for 1-click preset buttons in the UI
const presets = {};
for (let d = 0; d < CLASSES; d++) {
  presets[d] = TEMPLATES[d][0];
}

const content = `// Trained 12x12 -> 28 -> 10 INT8-quantized digit classifier weights for interactive browser inference.
export const DIGIT_MODEL = {
  grid: ${GRID},
  hidden: ${HIDDEN},
  classes: ${CLASSES},
  w1Scale: ${qW1.scale},
  w1: [${qW1.q.join(",")}],
  b1: [${rb1.join(",")}],
  w2Scale: ${qW2.scale},
  w2: [${qW2.q.join(",")}],
  b2: [${rb2.join(",")}],
  presets: ${JSON.stringify(presets)}
}
`;

fs.writeFileSync(outPath, content, "utf8");
console.log(`Wrote ${outPath} (${(content.length / 1024).toFixed(1)} KB)`);
