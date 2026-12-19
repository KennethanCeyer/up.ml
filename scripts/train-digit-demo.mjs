#!/usr/bin/env node
// Trains a real 28x28 3-layer INT8 CNN on the official 60,000-image MNIST dataset
// PLUS canvas-rasterized multi-style handwriting augmentations using the exact
// canonical LeCun MNIST preprocessing (20x20 aspect-preserving fit + anti-aliasing +
// center-of-mass (13.5, 13.5) alignment) shared with DigitDrawDemo.upx.
//
// Architecture (18,978 INT8 weights -> ~25 KB base64, <1 ms browser inference):
//   Input:  1 x 28 x 28
//   Conv1:  1 -> 10, 5x5, stride=2, pad=2 -> ReLU -> MaxPool(2x2) => 10 x 7 x 7
//   Conv2: 10 -> 20, 3x3, stride=1, pad=1 -> ReLU                 => 20 x 7 x 7
//   Conv3: 20 -> 24, 3x3, stride=2, pad=1 -> ReLU                 => 24 x 4 x 4 (384)
//   FC1:   384 -> 32 -> ReLU
//   FC2:    32 -> 10 -> Softmax

import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const cacheDir = path.join(rootDir, "website", ".cache", "mnist");
const outPath = path.join(rootDir, "website", "src", "data", "digitWeights.upx");

const MNIST_BASE = "https://storage.googleapis.com/cvdf-datasets/mnist/";
const MNIST_FILES = [
  "train-images-idx3-ubyte.gz",
  "train-labels-idx1-ubyte.gz",
  "t10k-images-idx3-ubyte.gz",
  "t10k-labels-idx1-ubyte.gz",
];

// Canonical multi-style stroke templates in [0.15..0.85] for 1-click presets & canvas augmentation
const TEMPLATES = {
  0: [
    [[[0.50, 0.14], [0.24, 0.28], [0.20, 0.50], [0.26, 0.76], [0.50, 0.86], [0.74, 0.76], [0.80, 0.50], [0.74, 0.26], [0.50, 0.14]]],
    [[[0.50, 0.16], [0.34, 0.30], [0.32, 0.70], [0.50, 0.84], [0.68, 0.70], [0.66, 0.30], [0.50, 0.16]]],
  ],
  1: [
    [[[0.50, 0.14], [0.50, 0.86]]],
    [[[0.36, 0.26], [0.52, 0.14], [0.52, 0.86]]],
    [[[0.36, 0.26], [0.50, 0.14], [0.50, 0.86]], [[0.34, 0.86], [0.68, 0.86]]],
  ],
  2: [
    [[[0.24, 0.28], [0.46, 0.14], [0.72, 0.22], [0.74, 0.42], [0.48, 0.62], [0.22, 0.84], [0.78, 0.84]]],
    [[[0.26, 0.24], [0.54, 0.14], [0.76, 0.32], [0.54, 0.56], [0.24, 0.84], [0.76, 0.84]]],
    [[[0.28, 0.30], [0.48, 0.16], [0.68, 0.28], [0.58, 0.52], [0.30, 0.78], [0.28, 0.84], [0.42, 0.80], [0.76, 0.84]]],
  ],
  3: [
    [[[0.26, 0.20], [0.56, 0.14], [0.74, 0.28], [0.62, 0.46], [0.42, 0.49], [0.66, 0.54], [0.76, 0.72], [0.54, 0.86], [0.24, 0.80]]],
    [[[0.28, 0.18], [0.70, 0.18], [0.46, 0.48], [0.74, 0.62], [0.64, 0.84], [0.26, 0.82]]],
  ],
  4: [
    [[[0.64, 0.14], [0.22, 0.58], [0.80, 0.58]], [[0.64, 0.14], [0.64, 0.86]]],
    [[[0.28, 0.16], [0.26, 0.54], [0.76, 0.54]], [[0.64, 0.16], [0.64, 0.86]]],
    [[[0.34, 0.18], [0.28, 0.56], [0.74, 0.56]], [[0.62, 0.36], [0.62, 0.86]]],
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
    [[[0.24, 0.22], [0.24, 0.16], [0.76, 0.16], [0.44, 0.86]]],
  ],
  8: [
    [[[0.50, 0.14], [0.28, 0.26], [0.34, 0.44], [0.68, 0.56], [0.74, 0.74], [0.50, 0.86], [0.26, 0.74], [0.32, 0.56], [0.66, 0.44], [0.72, 0.26], [0.50, 0.14]]],
    [[[0.50, 0.48], [0.28, 0.34], [0.32, 0.16], [0.68, 0.16], [0.72, 0.34], [0.50, 0.48], [0.26, 0.64], [0.32, 0.84], [0.68, 0.84], [0.74, 0.64], [0.50, 0.48]]],
    [[[0.50, 0.16], [0.34, 0.26], [0.36, 0.42], [0.50, 0.48], [0.66, 0.42], [0.66, 0.26], [0.50, 0.16]], [[0.50, 0.48], [0.32, 0.58], [0.34, 0.78], [0.50, 0.84], [0.68, 0.78], [0.68, 0.58], [0.50, 0.48]]],
  ],
  9: [
    [[[0.72, 0.34], [0.54, 0.16], [0.28, 0.26], [0.28, 0.46], [0.52, 0.52], [0.74, 0.36], [0.68, 0.86]]],
    [[[0.74, 0.30], [0.50, 0.14], [0.26, 0.30], [0.44, 0.50], [0.72, 0.40], [0.56, 0.86], [0.30, 0.84]]],
    [[[0.68, 0.28], [0.50, 0.16], [0.30, 0.28], [0.32, 0.46], [0.52, 0.50], [0.68, 0.34], [0.68, 0.86]]],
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

async function ensureMnist() {
  fs.mkdirSync(cacheDir, { recursive: true });
  for (const name of MNIST_FILES) {
    const dest = path.join(cacheDir, name);
    if (!fs.existsSync(dest)) {
      console.log(`Downloading ${name}...`);
      const resp = await fetch(MNIST_BASE + name);
      if (!resp.ok) throw new Error(`Failed to download ${name}: ${resp.status}`);
      fs.writeFileSync(dest, Buffer.from(await resp.arrayBuffer()));
    }
  }
}

function loadMnistSplit(imgFile, lblFile) {
  const imgBuf = zlib.gunzipSync(fs.readFileSync(path.join(cacheDir, imgFile)));
  const lblBuf = zlib.gunzipSync(fs.readFileSync(path.join(cacheDir, lblFile)));
  const count = imgBuf.readUInt32BE(4);
  const rows = imgBuf.readUInt32BE(8);
  const cols = imgBuf.readUInt32BE(12);
  if (rows !== 28 || cols !== 28) throw new Error(`Unexpected MNIST shape ${rows}x${cols}`);
  const images = new Uint8Array(imgBuf.buffer, imgBuf.byteOffset + 16, count * 784);
  const labels = new Uint8Array(lblBuf.buffer, lblBuf.byteOffset + 8, count);
  return { count, images, labels };
}

// EXACT canonical MNIST 28x28 preprocessor (shared with DigitDrawDemo.upx):
// 1. Tight bounding box of alpha > 12/255
// 2. Fit max(bw, bh) into 20x20 preserving aspect ratio via 4x4 supersampling
// 3. Mild 3x3 Gaussian anti-aliasing to match MNIST soft ink edges
// 4. Center-of-mass (centroid) alignment to (13.5, 13.5) with bilinear shift
// 5. Peak normalize to [0, 1]
function extractMnist28FromAlpha(alphaBuf, padSize) {
  let minX = padSize, minY = padSize, maxX = -1, maxY = -1;
  for (let y = 0; y < padSize; y++) {
    const row = y * padSize;
    for (let x = 0; x < padSize; x++) {
      if (alphaBuf[row + x] > 0.05) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  const out = new Float32Array(784);
  if (maxX < minX) return out;

  const bw = Math.max(8, maxX - minX + 1);
  const bh = Math.max(8, maxY - minY + 1);
  const boxSize = Math.max(bw, bh);
  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  // 20px digit inside 28px frame -> span = boxSize * (28 / 20)
  const span = boxSize * 1.4;
  const x0 = cx - span * 0.5;
  const y0 = cy - span * 0.5;

  const raw = new Float32Array(784);
  for (let gy = 0; gy < 28; gy++) {
    for (let gx = 0; gx < 28; gx++) {
      let acc = 0;
      for (let sy = 0; sy < 4; sy++) {
        const py = Math.floor(y0 + ((gy + (sy + 0.5) * 0.25) / 28) * span);
        if (py < 0 || py >= padSize) continue;
        const prow = py * padSize;
        for (let sx = 0; sx < 4; sx++) {
          const px = Math.floor(x0 + ((gx + (sx + 0.5) * 0.25) / 28) * span);
          if (px >= 0 && px < padSize) acc += alphaBuf[prow + px];
        }
      }
      raw[gy * 28 + gx] = acc / 16;
    }
  }

  // Soft 3x3 binomial smoothing (matches MNIST anti-aliased strokes)
  const smooth = new Float32Array(784);
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      let s = 0, w = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= 28) continue;
        const wy = dy === 0 ? 2 : 1;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= 28) continue;
          const k = wy * (dx === 0 ? 2 : 1);
          s += raw[ny * 28 + nx] * k;
          w += k;
        }
      }
      smooth[y * 28 + x] = s / w;
    }
  }

  // Center of mass alignment to (13.5, 13.5)
  let mass = 0, mx = 0, my = 0;
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const v = smooth[y * 28 + x];
      mass += v;
      mx += x * v;
      my += y * v;
    }
  }
  const shiftX = mass > 1e-6 ? Math.max(-4, Math.min(4, 13.5 - mx / mass)) : 0;
  const shiftY = mass > 1e-6 ? Math.max(-4, Math.min(4, 13.5 - my / mass)) : 0;

  let peak = 1e-5;
  for (let y = 0; y < 28; y++) {
    const sy = y - shiftY;
    const y0i = Math.floor(sy);
    const fy = sy - y0i;
    for (let x = 0; x < 28; x++) {
      const sx = x - shiftX;
      const x0i = Math.floor(sx);
      const fx = sx - x0i;
      let val = 0;
      for (let dy = 0; dy <= 1; dy++) {
        const yy = y0i + dy;
        if (yy < 0 || yy >= 28) continue;
        const wy = dy === 0 ? 1 - fy : fy;
        for (let dx = 0; dx <= 1; dx++) {
          const xx = x0i + dx;
          if (xx < 0 || xx >= 28) continue;
          val += smooth[yy * 28 + xx] * wy * (dx === 0 ? 1 - fx : fx);
        }
      }
      out[y * 28 + x] = val;
      if (val > peak) peak = val;
    }
  }
  const invPeak = 1 / peak;
  for (let i = 0; i < 784; i++) out[i] = Math.min(1, out[i] * invPeak);
  return out;
}

function rasterizeCanvasStrokes(strokes, lineWidth = 16, padSize = 112) {
  const alpha = new Float32Array(padSize * padSize);
  const r = (lineWidth * (padSize / 224)) * 0.5;
  for (const poly of strokes) {
    for (let s = 0; s < poly.length - 1; s++) {
      const x0 = poly[s][0] * padSize, y0 = poly[s][1] * padSize;
      const x1 = poly[s + 1][0] * padSize, y1 = poly[s + 1][1] * padSize;
      const dist = Math.hypot(x1 - x0, y1 - y0);
      const steps = Math.max(1, Math.ceil(dist * 2));
      for (let t = 0; t <= steps; t++) {
        const px = x0 + (x1 - x0) * (t / steps);
        const py = y0 + (y1 - y0) * (t / steps);
        const ix0 = Math.max(0, Math.floor(px - r - 1));
        const ix1 = Math.min(padSize - 1, Math.ceil(px + r + 1));
        const iy0 = Math.max(0, Math.floor(py - r - 1));
        const iy1 = Math.min(padSize - 1, Math.ceil(py + r + 1));
        for (let y = iy0; y <= iy1; y++) {
          const row = y * padSize;
          for (let x = ix0; x <= ix1; x++) {
            const d = Math.hypot(x - px, y - py);
            const a = d <= r - 0.5 ? 1 : d >= r + 0.5 ? 0 : (r + 0.5 - d);
            if (a > alpha[row + x]) alpha[row + x] = a;
          }
        }
      }
    }
  }
  return extractMnist28FromAlpha(alpha, padSize);
}

function augmentStrokes(strokes, rng) {
  const angle = (rng() - 0.5) * 0.34;
  const sx = 0.52 + rng() * 0.65; // includes narrow human handwriting (0.52w) up to wide (1.17w)!
  const sy = 0.80 + rng() * 0.35;
  const shear = (rng() - 0.5) * 0.28;
  const cos = Math.cos(angle), sin = Math.sin(angle);
  return strokes.map((poly) =>
    poly.map(([px, py]) => {
      const cx = (px - 0.5) * sx + (py - 0.5) * shear + (rng() - 0.5) * 0.03;
      const cy = (py - 0.5) * sy + (rng() - 0.5) * 0.03;
      const rx = cx * cos - cy * sin + 0.5;
      const ry = cx * sin + cy * cos + 0.5;
      return [Math.max(0.06, Math.min(0.94, rx)), Math.max(0.06, Math.min(0.94, ry))];
    })
  );
}

// Fast affine + stroke-thickness online augmentation for 28x28 MNIST images
function augmentMnist28(src, offset, dst, rng, doAug) {
  if (!doAug) {
    for (let i = 0; i < 784; i++) dst[i] = src[offset + i] / 255;
    return;
  }
  const angle = (rng() - 0.5) * 0.42; // +/- 12 deg
  const sx = 0.84 + rng() * 0.32;
  const sy = 0.84 + rng() * 0.32;
  const tx = (rng() - 0.5) * 3.2;
  const ty = (rng() - 0.5) * 3.2;
  const cos = Math.cos(angle), sin = Math.sin(angle);
  const invSx = 1 / sx, invSy = 1 / sy;
  const gamma = 0.75 + rng() * 0.55; // simulates thinner or thicker browser pen strokes

  for (let y = 0; y < 28; y++) {
    const dy = y - 13.5 - ty;
    for (let x = 0; x < 28; x++) {
      const dx = x - 13.5 - tx;
      const ux = (dx * cos + dy * sin) * invSx + 13.5;
      const uy = (-dx * sin + dy * cos) * invSy + 13.5;
      if (ux < 0 || ux >= 27 || uy < 0 || uy >= 27) {
        dst[y * 28 + x] = 0;
        continue;
      }
      const x0 = ux | 0, y0 = uy | 0;
      const fx = ux - x0, fy = uy - y0;
      const base = offset + y0 * 28 + x0;
      const v =
        (src[base] * (1 - fx) + src[base + 1] * fx) * (1 - fy) +
        (src[base + 28] * (1 - fx) + src[base + 29] * fx) * fy;
      const norm = v / 255;
      dst[y * 28 + x] = norm > 0.002 ? Math.pow(norm, gamma) : 0;
    }
  }
}

// =========================================================================
// 28x28 3-Layer CNN Implementation (Float32Array training + INT8 export)
// =========================================================================
const C1 = 10, C2 = 20, C3 = 24, FC1_H = 32, CLASSES = 10;

function createModel(rng) {
  const initW = (len, fanIn) => {
    const arr = new Float32Array(len);
    const s = Math.sqrt(2 / fanIn);
    for (let i = 0; i < len; i++) arr[i] = (rng() * 2 - 1) * s;
    return arr;
  };
  return {
    w1: initW(C1 * 1 * 25, 25),       b1: new Float32Array(C1),
    w2: initW(C2 * C1 * 9, C1 * 9),   b2: new Float32Array(C2),
    w3: initW(C3 * C2 * 9, C2 * 9),   b3: new Float32Array(C3),
    w4: initW(FC1_H * (C3 * 16), C3 * 16), b4: new Float32Array(FC1_H),
    w5: initW(CLASSES * FC1_H, FC1_H),     b5: new Float32Array(CLASSES),
  };
}

function createBuffers() {
  return {
    c1: new Float32Array(C1 * 14 * 14),
    p1: new Float32Array(C1 * 7 * 7),
    p1Idx: new Int16Array(C1 * 7 * 7),
    c2: new Float32Array(C2 * 7 * 7),
    c3: new Float32Array(C3 * 4 * 4),
    fc1: new Float32Array(FC1_H),
    logits: new Float32Array(CLASSES),
    probs: new Float32Array(CLASSES),
    // backward grads
    dc1: new Float32Array(C1 * 14 * 14),
    dp1: new Float32Array(C1 * 7 * 7),
    dc2: new Float32Array(C2 * 7 * 7),
    dc3: new Float32Array(C3 * 4 * 4),
    dfc1: new Float32Array(FC1_H),
    dlog: new Float32Array(CLASSES),
  };
}

function forward(m, x, buf) {
  const { w1, b1, w2, b2, w3, b3, w4, b4, w5, b5 } = m;
  const { c1, p1, p1Idx, c2, c3, fc1, logits, probs } = buf;

  // Conv1: 1x28x28 -> 10x14x14 (k=5, s=2, p=2) + ReLU
  for (let oc = 0; oc < C1; oc++) {
    const wOff = oc * 25;
    const bias = b1[oc];
    const oOff = oc * 196;
    for (let oy = 0; oy < 14; oy++) {
      const iy0 = oy * 2 - 2;
      for (let ox = 0; ox < 14; ox++) {
        const ix0 = ox * 2 - 2;
        let sum = bias;
        for (let ky = 0; ky < 5; ky++) {
          const iy = iy0 + ky;
          if (iy < 0 || iy >= 28) continue;
          const xRow = iy * 28;
          const kRow = wOff + ky * 5;
          for (let kx = 0; kx < 5; kx++) {
            const ix = ix0 + kx;
            if (ix >= 0 && ix < 28) sum += x[xRow + ix] * w1[kRow + kx];
          }
        }
        c1[oOff + oy * 14 + ox] = sum > 0 ? sum : 0;
      }
    }
  }

  // MaxPool 2x2: 10x14x14 -> 10x7x7
  for (let oc = 0; oc < C1; oc++) {
    const inBase = oc * 196;
    const outBase = oc * 49;
    for (let py = 0; py < 7; py++) {
      const y0 = py * 2;
      for (let px = 0; px < 7; px++) {
        const x0 = px * 2;
        let bestIdx = inBase + y0 * 14 + x0;
        let bestVal = c1[bestIdx];
        const i1 = bestIdx + 1;
        if (c1[i1] > bestVal) { bestVal = c1[i1]; bestIdx = i1; }
        const i2 = bestIdx - (bestIdx === i1 ? 1 : 0) + 14;
        if (c1[i2] > bestVal) { bestVal = c1[i2]; bestIdx = i2; }
        const i3 = inBase + (y0 + 1) * 14 + x0 + 1;
        if (c1[i3] > bestVal) { bestVal = c1[i3]; bestIdx = i3; }
        const oi = outBase + py * 7 + px;
        p1[oi] = bestVal;
        p1Idx[oi] = bestIdx;
      }
    }
  }

  // Conv2: 10x7x7 -> 20x7x7 (k=3, s=1, p=1) + ReLU
  for (let oc = 0; oc < C2; oc++) {
    const bias = b2[oc];
    const oBase = oc * 49;
    const wOcBase = oc * C1 * 9;
    for (let oy = 0; oy < 7; oy++) {
      for (let ox = 0; ox < 7; ox++) {
        let sum = bias;
        for (let ic = 0; ic < C1; ic++) {
          const pBase = ic * 49;
          const kBase = wOcBase + ic * 9;
          for (let ky = -1; ky <= 1; ky++) {
            const iy = oy + ky;
            if (iy < 0 || iy >= 7) continue;
            const pRow = pBase + iy * 7;
            const kRow = kBase + (ky + 1) * 3 + 1;
            for (let kx = -1; kx <= 1; kx++) {
              const ix = ox + kx;
              if (ix >= 0 && ix < 7) sum += p1[pRow + ix] * w2[kRow + kx];
            }
          }
        }
        c2[oBase + oy * 7 + ox] = sum > 0 ? sum : 0;
      }
    }
  }

  // Conv3: 20x7x7 -> 24x4x4 (k=3, s=2, p=1) + ReLU
  for (let oc = 0; oc < C3; oc++) {
    const bias = b3[oc];
    const oBase = oc * 16;
    const wOcBase = oc * C2 * 9;
    for (let oy = 0; oy < 4; oy++) {
      const iy0 = oy * 2 - 1;
      for (let ox = 0; ox < 4; ox++) {
        const ix0 = ox * 2 - 1;
        let sum = bias;
        for (let ic = 0; ic < C2; ic++) {
          const c2Base = ic * 49;
          const kBase = wOcBase + ic * 9;
          for (let ky = 0; ky < 3; ky++) {
            const iy = iy0 + ky;
            if (iy < 0 || iy >= 7) continue;
            const c2Row = c2Base + iy * 7;
            const kRow = kBase + ky * 3;
            for (let kx = 0; kx < 3; kx++) {
              const ix = ix0 + kx;
              if (ix >= 0 && ix < 7) sum += c2[c2Row + ix] * w3[kRow + kx];
            }
          }
        }
        c3[oBase + oy * 4 + ox] = sum > 0 ? sum : 0;
      }
    }
  }

  // FC1: 384 -> 32 + ReLU
  const flatLen = C3 * 16;
  for (let j = 0; j < FC1_H; j++) {
    let sum = b4[j];
    const wRow = j * flatLen;
    for (let i = 0; i < flatLen; i++) sum += c3[i] * w4[wRow + i];
    fc1[j] = sum > 0 ? sum : 0;
  }

  // FC2: 32 -> 10 + Softmax
  let maxL = -1e9;
  for (let c = 0; c < CLASSES; c++) {
    let sum = b5[c];
    const wRow = c * FC1_H;
    for (let j = 0; j < FC1_H; j++) sum += fc1[j] * w5[wRow + j];
    logits[c] = sum;
    if (sum > maxL) maxL = sum;
  }
  let expSum = 0;
  for (let c = 0; c < CLASSES; c++) {
    probs[c] = Math.exp(logits[c] - maxL);
    expSum += probs[c];
  }
  let best = 0;
  for (let c = 0; c < CLASSES; c++) {
    probs[c] /= expSum;
    if (probs[c] > probs[best]) best = c;
  }
  return best;
}

function backward(m, g, x, y, buf, invBs) {
  const { w2, w3, w4, w5 } = m;
  const { c1, p1, p1Idx, c2, c3, fc1, probs, dc1, dp1, dc2, dc3, dfc1, dlog } = buf;
  const flatLen = C3 * 16;

  // dLogits
  for (let c = 0; c < CLASSES; c++) {
    const dl = (probs[c] - (c === y ? 1 : 0)) * invBs;
    dlog[c] = dl;
    g.b5[c] += dl;
    const wRow = c * FC1_H;
    for (let j = 0; j < FC1_H; j++) g.w5[wRow + j] += dl * fc1[j];
  }

  // dFC1
  dfc1.fill(0);
  for (let c = 0; c < CLASSES; c++) {
    const dl = dlog[c];
    const wRow = c * FC1_H;
    for (let j = 0; j < FC1_H; j++) dfc1[j] += dl * w5[wRow + j];
  }
  dc3.fill(0);
  for (let j = 0; j < FC1_H; j++) {
    if (fc1[j] <= 0) continue;
    const dj = dfc1[j];
    g.b4[j] += dj;
    const wRow = j * flatLen;
    for (let i = 0; i < flatLen; i++) {
      g.w4[wRow + i] += dj * c3[i];
      dc3[i] += dj * w4[wRow + i];
    }
  }

  // dConv3 (20x7x7 -> 24x4x4, k=3, s=2, p=1)
  dc2.fill(0);
  for (let oc = 0; oc < C3; oc++) {
    const oBase = oc * 16;
    const wOcBase = oc * C2 * 9;
    let db = 0;
    for (let oy = 0; oy < 4; oy++) {
      const iy0 = oy * 2 - 1;
      for (let ox = 0; ox < 4; ox++) {
        const oi = oBase + oy * 4 + ox;
        if (c3[oi] <= 0) continue;
        const dout = dc3[oi];
        db += dout;
        const ix0 = ox * 2 - 1;
        for (let ic = 0; ic < C2; ic++) {
          const c2Base = ic * 49;
          const kBase = wOcBase + ic * 9;
          for (let ky = 0; ky < 3; ky++) {
            const iy = iy0 + ky;
            if (iy < 0 || iy >= 7) continue;
            const c2Row = c2Base + iy * 7;
            const kRow = kBase + ky * 3;
            for (let kx = 0; kx < 3; kx++) {
              const ix = ix0 + kx;
              if (ix >= 0 && ix < 7) {
                g.w3[kRow + kx] += dout * c2[c2Row + ix];
                dc2[c2Row + ix] += dout * w3[kRow + kx];
              }
            }
          }
        }
      }
    }
    g.b3[oc] += db;
  }

  // dConv2 (10x7x7 -> 20x7x7, k=3, s=1, p=1)
  dp1.fill(0);
  for (let oc = 0; oc < C2; oc++) {
    const oBase = oc * 49;
    const wOcBase = oc * C1 * 9;
    let db = 0;
    for (let oy = 0; oy < 7; oy++) {
      for (let ox = 0; ox < 7; ox++) {
        const oi = oBase + oy * 7 + ox;
        if (c2[oi] <= 0) continue;
        const dout = dc2[oi];
        db += dout;
        for (let ic = 0; ic < C1; ic++) {
          const pBase = ic * 49;
          const kBase = wOcBase + ic * 9;
          for (let ky = -1; ky <= 1; ky++) {
            const iy = oy + ky;
            if (iy < 0 || iy >= 7) continue;
            const pRow = pBase + iy * 7;
            const kRow = kBase + (ky + 1) * 3 + 1;
            for (let kx = -1; kx <= 1; kx++) {
              const ix = ox + kx;
              if (ix >= 0 && ix < 7) {
                g.w2[kRow + kx] += dout * p1[pRow + ix];
                dp1[pRow + ix] += dout * w2[kRow + kx];
              }
            }
          }
        }
      }
    }
    g.b2[oc] += db;
  }

  // dMaxPool (10x14x14 -> 10x7x7)
  dc1.fill(0);
  for (let i = 0; i < C1 * 49; i++) {
    dc1[p1Idx[i]] += dp1[i];
  }

  // dConv1 (1x28x28 -> 10x14x14, k=5, s=2, p=2)
  for (let oc = 0; oc < C1; oc++) {
    const oBase = oc * 196;
    const wOff = oc * 25;
    let db = 0;
    for (let oy = 0; oy < 14; oy++) {
      const iy0 = oy * 2 - 2;
      for (let ox = 0; ox < 14; ox++) {
        const oi = oBase + oy * 14 + ox;
        if (c1[oi] <= 0) continue;
        const dout = dc1[oi];
        if (dout === 0) continue;
        db += dout;
        const ix0 = ox * 2 - 2;
        for (let ky = 0; ky < 5; ky++) {
          const iy = iy0 + ky;
          if (iy < 0 || iy >= 28) continue;
          const xRow = iy * 28;
          const kRow = wOff + ky * 5;
          for (let kx = 0; kx < 5; kx++) {
            const ix = ix0 + kx;
            if (ix >= 0 && ix < 28) g.w1[kRow + kx] += dout * x[xRow + ix];
          }
        }
      }
    }
    g.b1[oc] += db;
  }
}

function quantizeInt8B64(arr) {
  let maxAbs = 1e-6;
  for (let i = 0; i < arr.length; i++) {
    const a = Math.abs(arr[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const scale = maxAbs / 127;
  const buf = Buffer.allocUnsafe(arr.length);
  const qArr = new Float32Array(arr.length);
  for (let i = 0; i < arr.length; i++) {
    const q = Math.max(-127, Math.min(127, Math.round(arr[i] / scale)));
    buf.writeInt8(q, i);
    qArr[i] = q * scale;
  }
  return { scale: Number(scale.toFixed(7)), b64: buf.toString("base64"), deq: qArr };
}

async function main() {
  await ensureMnist();
  const train = loadMnistSplit("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz");
  const test = loadMnistSplit("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz");
  console.log(`Loaded official MNIST: ${train.count} train, ${test.count} test images`);

  const rng = mulberry32(20260420);

  // Build balanced canvas-rasterized handwriting set (300 samples/digit = 3,000 samples)
  // so mouse/touch browser drawings share 100% identical preprocessing distribution.
  console.log("Generating 3,000 canvas-matched multi-style handwriting samples...");
  const synthImgs = [];
  const synthLbls = [];
  for (let d = 0; d < 10; d++) {
    const variants = TEMPLATES[d];
    for (let k = 0; k < 300; k++) {
      const base = variants[k % variants.length];
      const strokes = k < variants.length ? base : augmentStrokes(base, rng);
      const lw = k < variants.length ? 16 : 11 + rng() * 14;
      synthImgs.push(rasterizeCanvasStrokes(strokes, lw, 96));
      synthLbls.push(d);
    }
  }

  const m = createModel(rng);
  const keys = ["w1", "b1", "w2", "b2", "w3", "b3", "w4", "b4", "w5", "b5"];
  const g = {};
  const opt = {};
  for (const k of keys) {
    g[k] = new Float32Array(m[k].length);
    opt[k] = { m: new Float32Array(m[k].length), v: new Float32Array(m[k].length) };
  }
  const buf = createBuffers();
  const xBuf = new Float32Array(784);

  const adamStep = (lr, step) => {
    const b1c = 0.9, b2c = 0.999, eps = 1e-8;
    const c1 = 1 - Math.pow(b1c, step);
    const c2 = 1 - Math.pow(b2c, step);
    for (const k of keys) {
      const p = m[k], gr = g[k], om = opt[k].m, ov = opt[k].v;
      const wd = k.startsWith("w") ? 0.0005 : 0.0;
      for (let i = 0; i < p.length; i++) {
        const gv = gr[i];
        om[i] = b1c * om[i] + (1 - b1c) * gv;
        ov[i] = b2c * ov[i] + (1 - b2c) * gv * gv;
        p[i] = p[i] * (1 - lr * wd) - lr * (om[i] / c1) / (Math.sqrt(ov[i] / c2) + eps);
      }
    }
  };

  // Total samples per epoch: 20,000 rotating MNIST + 3,000 canvas-matched handwriting
  // Across 6 epochs this covers 2 full passes over all 60,000 MNIST images + 18,000 canvas views
  const epochs = 6;
  const samplesPerEpochMnist = 20000;
  const totalPerEpoch = samplesPerEpochMnist + synthImgs.length;
  const order = new Int32Array(totalPerEpoch);
  const batchSize = 32;
  let step = 0;

  for (let ep = 1; ep <= epochs; ep++) {
    const t0 = Date.now();
    // Pick 30,000 MNIST indices (rotating across the full 60,000 split) + all 3,000 synth indices
    const mnistOffset = ((ep - 1) * samplesPerEpochMnist) % train.count;
    for (let i = 0; i < samplesPerEpochMnist; i++) order[i] = (mnistOffset + i) % train.count;
    for (let i = 0; i < synthImgs.length; i++) order[samplesPerEpochMnist + i] = -1 - i;

    for (let i = totalPerEpoch - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = order[i]; order[i] = order[j]; order[j] = tmp;
    }

    const lr = 0.0045 * (0.08 + 0.92 * 0.5 * (1 + Math.cos(Math.PI * (ep - 1) / epochs)));
    let correct = 0, lossSum = 0;

    for (let start = 0; start < totalPerEpoch; start += batchSize) {
      const end = Math.min(totalPerEpoch, start + batchSize);
      const bs = end - start;
      const invBs = 1 / bs;
      for (const k of keys) g[k].fill(0);

      for (let bi = start; bi < end; bi++) {
        const idx = order[bi];
        let y;
        if (idx >= 0) {
          y = train.labels[idx];
          augmentMnist28(train.images, idx * 784, xBuf, rng, ep <= epochs - 1);
        } else {
          const si = -1 - idx;
          y = synthLbls[si];
          xBuf.set(synthImgs[si]);
        }
        const pred = forward(m, xBuf, buf);
        if (pred === y) correct++;
        lossSum -= Math.log(Math.max(buf.probs[y], 1e-9));
        backward(m, g, xBuf, y, buf, invBs);
      }
      step++;
      adamStep(lr, step);
    }

    // Evaluate on full 10,000 official MNIST test set
    let testOk = 0;
    for (let i = 0; i < test.count; i++) {
      augmentMnist28(test.images, i * 784, xBuf, rng, false);
      if (forward(m, xBuf, buf) === test.labels[i]) testOk++;
    }
    const sec = ((Date.now() - t0) / 1000).toFixed(1);
    console.log(
      `epoch ${ep}/${epochs} (${sec}s): train_loss=${(lossSum / totalPerEpoch).toFixed(4)} ` +
      `train_acc=${((correct / totalPerEpoch) * 100).toFixed(2)}% | ` +
      `MNIST_test_10k=${((testOk / test.count) * 100).toFixed(2)}%`
    );
  }

  // Quantize to INT8 and verify on full 10,000 MNIST test set (overall + per-digit!)
  const qw1 = quantizeInt8B64(m.w1);
  const qw2 = quantizeInt8B64(m.w2);
  const qw3 = quantizeInt8B64(m.w3);
  const qw4 = quantizeInt8B64(m.w4);
  const qw5 = quantizeInt8B64(m.w5);
  const qModel = {
    w1: qw1.deq, b1: m.b1,
    w2: qw2.deq, b2: m.b2,
    w3: qw3.deq, b3: m.b3,
    w4: qw4.deq, b4: m.b4,
    w5: qw5.deq, b5: m.b5,
  };

  const perClassTot = new Int32Array(10);
  const perClassOk = new Int32Array(10);
  const predDist = new Int32Array(10);
  let int8Ok = 0;
  for (let i = 0; i < test.count; i++) {
    const y = test.labels[i];
    perClassTot[y]++;
    augmentMnist28(test.images, i * 784, xBuf, rng, false);
    const pred = forward(qModel, xBuf, buf);
    predDist[pred]++;
    if (pred === y) { perClassOk[y]++; int8Ok++; }
  }
  const int8Acc = (int8Ok / test.count) * 100;
  console.log(`\n=== INT8 CNN Verified on 10,000 Official MNIST Test Images: ${int8Acc.toFixed(2)}% ===`);
  for (let d = 0; d < 10; d++) {
    console.log(`  digit ${d}: ${((perClassOk[d] / perClassTot[d]) * 100).toFixed(2)}% (${perClassOk[d]}/${perClassTot[d]}) | total_predicted=${predDist[d]}`);
  }
  if (int8Acc < 97.5) throw new Error(`INT8 MNIST test accuracy too low: ${int8Acc.toFixed(2)}%`);

  // Verify presets + narrow human aspect ratio (0.60w) + diverse styles (open/closed 4, two-circle 8, curved/loop 2)
  console.log("\n=== INT8 CNN Browser Canvas Pipeline Stress Test ===");
  let canvasFail = 0;
  for (let d = 0; d < 10; d++) {
    for (const factor of [1.0, 0.65, 0.55]) {
      const scaled = TEMPLATES[d][0].map((poly) => poly.map(([px, py]) => [0.5 + (px - 0.5) * factor, py]));
      const grid = rasterizeCanvasStrokes(scaled, 16, 224);
      const pred = forward(qModel, grid, buf);
      const ok = pred === d;
      if (!ok) canvasFail++;
      if (factor === 0.65 || !ok) {
        console.log(`  digit ${d} (${factor}w) -> pred=${pred} (${(buf.probs[pred] * 100).toFixed(1)}%) ${ok ? "OK" : "FAIL"}`);
      }
    }
  }
  console.log(`Canvas stress test failures: ${canvasFail}/30`);

  const presets = {};
  for (let d = 0; d < 10; d++) presets[d] = TEMPLATES[d][0];

  const roundArr = (arr) => Array.from(arr, (v) => Number(v.toFixed(5)));
  const content = `// Trained 28x28 3-layer INT8 CNN on official 60,000 MNIST + canvas handwriting augmentation.
// Verified INT8 accuracy on 10,000 MNIST test images: ${int8Acc.toFixed(2)}%.
export const DIGIT_MODEL = {
  arch: "cnn-28x28-int8",
  grid: 28,
  classes: ${CLASSES},
  mnistTestAcc: ${Number(int8Acc.toFixed(2))},
  c1: ${C1},
  c2: ${C2},
  c3: ${C3},
  fc1: ${FC1_H},
  w1Scale: ${qw1.scale},
  w1B64: "${qw1.b64}",
  b1: [${roundArr(m.b1).join(",")}],
  w2Scale: ${qw2.scale},
  w2B64: "${qw2.b64}",
  b2: [${roundArr(m.b2).join(",")}],
  w3Scale: ${qw3.scale},
  w3B64: "${qw3.b64}",
  b3: [${roundArr(m.b3).join(",")}],
  w4Scale: ${qw4.scale},
  w4B64: "${qw4.b64}",
  b4: [${roundArr(m.b4).join(",")}],
  w5Scale: ${qw5.scale},
  w5B64: "${qw5.b64}",
  b5: [${roundArr(m.b5).join(",")}],
  presets: ${JSON.stringify(presets)}
}
`;
  fs.writeFileSync(outPath, content, "utf8");
  console.log(`Wrote ${outPath} (${(content.length / 1024).toFixed(1)} KB)`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
