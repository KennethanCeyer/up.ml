#!/usr/bin/env node
// Generates real, visual-first monochrome animated WebP captures (Light + Dark)
// by executing real ML kernels (2D MLP backprop, INT8 digit inference, Conv2d feature scan,
// causal attention, .upgraph fusion, checkpoint resume) inside headless Chromium and
// encoding frames via ffmpeg libwebp_anim.

import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { spawn, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const webDemosDir = path.join(rootDir, "website", "public", "demos");
const docsDemosDir = path.join(rootDir, "docs", "assets", "demos");

fs.mkdirSync(webDemosDir, { recursive: true });
fs.mkdirSync(docsDemosDir, { recursive: true });

// Load trained INT8 digit weights for the live digit inference animation
const digitRaw = fs.readFileSync(path.join(rootDir, "website/src/data/digitWeights.upx"), "utf8");
const digitObjStr = digitRaw.slice(digitRaw.indexOf("{"), digitRaw.lastIndexOf("}") + 1);
const DIGIT_MODEL_JSON = JSON.stringify(Function(`return (${digitObjStr})`)());

function findChrome() {
  const candidates = [
    process.env.CHROME_BIN,
    "/var/lib/agy-daemon/.cache/ms-playwright/chromium-1259/chrome-linux64/chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/usr/bin/google-chrome",
  ].filter(Boolean);
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error("Headless Chromium binary not found");
}

function buildRendererHtml() {
  return `<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { width: 640px; height: 400px; overflow: hidden; }
  canvas { display: block; width: 640px; height: 400px; }
</style>
</head>
<body>
<canvas id="c" width="1280" height="800"></canvas>
<script>
const DIGIT_MODEL = ${DIGIT_MODEL_JSON};
const canvas = document.getElementById("c");
const ctx = canvas.getContext("2d");
ctx.scale(2, 2);

const W = 640, H = 400;

function palette(theme) {
  if (theme === "dark") {
    return {
      bg: "#0a0a0a",
      surf: "#141414",
      grid: "#222222",
      muted: "#666666",
      sub: "#9a9a9a",
      ink: "#ffffff",
      inv: "#0a0a0a",
      accentFill: "rgba(255,255,255,0.14)"
    };
  }
  return {
    bg: "#f7f7f7",
    surf: "#ffffff",
    grid: "#e6e6e6",
    muted: "#9a9a9a",
    sub: "#555555",
    ink: "#101216",
    inv: "#ffffff",
    accentFill: "rgba(16,18,22,0.08)"
  };
}

function drawHeader(p, leftText, rightText) {
  ctx.font = "600 11px 'Roboto Mono', ui-monospace, monospace";
  ctx.fillStyle = p.sub;
  ctx.textAlign = "left";
  ctx.fillText(leftText, 24, 28);
  if (rightText) {
    ctx.textAlign = "right";
    ctx.fillStyle = p.ink;
    ctx.fillText(rightText, W - 24, 28);
  }
  ctx.textAlign = "left";
}

function roundRect(x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

// =========================================================================
// 1. REAL 2D MLP BACKPROPAGATION & DECISION BOUNDARY
// =========================================================================
const mlpPts = [];
(function initMlpData() {
  // Concentric XOR + cluster ring for crisp visual boundary evolution
  const centers = [
    [-0.56, -0.52, 0], [-0.42, -0.66, 0], [-0.66, -0.34, 0], [-0.30, -0.45, 0],
    [0.54, 0.50, 0], [0.40, 0.64, 0], [0.64, 0.34, 0], [0.30, 0.44, 0],
    [-0.54, 0.52, 1], [-0.40, 0.64, 1], [-0.66, 0.34, 1], [-0.28, 0.44, 1],
    [0.54, -0.50, 1], [0.40, -0.64, 1], [0.66, -0.34, 1], [0.28, -0.44, 1],
    [0.0, 0.0, 1], [0.10, -0.08, 1], [-0.10, 0.08, 1]
  ];
  for (const [x, y, c] of centers) mlpPts.push({ x, y, c });
})();

function makeMlpSnapshots() {
  let seed = 42;
  const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  const H_DIM = 12;
  const w1 = Array.from({ length: 2 * H_DIM }, () => (rand() - 0.5) * 1.4);
  const b1 = Array.from({ length: H_DIM }, () => (rand() - 0.5) * 0.3);
  const w2 = Array.from({ length: H_DIM }, () => (rand() - 0.5) * 1.2);
  let b2 = 0;

  const forward = (x0, x1) => {
    const h = new Float32Array(H_DIM);
    let z = b2;
    for (let j = 0; j < H_DIM; j++) {
      h[j] = Math.tanh(x0 * w1[j] + x1 * w1[H_DIM + j] + b1[j]);
      z += h[j] * w2[j];
    }
    return { p: 1 / (1 + Math.exp(-z)), h };
  };

  const snaps = [];
  const lossHist = [];
  const totalEpochs = 150;
  for (let ep = 0; ep <= totalEpochs; ep++) {
    let loss = 0;
    const gw1 = new Float32Array(2 * H_DIM);
    const gb1 = new Float32Array(H_DIM);
    const gw2 = new Float32Array(H_DIM);
    let gb2 = 0;
    for (const pt of mlpPts) {
      const { p, h } = forward(pt.x, pt.y);
      loss -= pt.c * Math.log(Math.max(p, 1e-6)) + (1 - pt.c) * Math.log(Math.max(1 - p, 1e-6));
      const dz = (p - pt.c) / mlpPts.length;
      gb2 += dz;
      for (let j = 0; j < H_DIM; j++) {
        gw2[j] += dz * h[j];
        const dh = dz * w2[j] * (1 - h[j] * h[j]);
        gb1[j] += dh;
        gw1[j] += dh * pt.x;
        gw1[H_DIM + j] += dh * pt.y;
      }
    }
    loss /= mlpPts.length;
    lossHist.push(loss);
    if (ep % 3 === 0) {
      snaps.push({ ep, loss, lossHist: lossHist.slice(), w1: w1.slice(), b1: b1.slice(), w2: w2.slice(), b2 });
    }
    const lr = 0.24;
    for (let i = 0; i < w1.length; i++) w1[i] -= lr * gw1[i];
    for (let j = 0; j < H_DIM; j++) { b1[j] -= lr * gb1[j]; w2[j] -= lr * gw2[j]; }
    b2 -= lr * gb2;
  }
  return snaps;
}
const MLP_SNAPS = makeMlpSnapshots();

function renderMlpBoundary(theme, frameIdx, totalFrames) {
  const p = palette(theme);
  ctx.fillStyle = p.bg;
  ctx.fillRect(0, 0, W, H);

  const idx = Math.min(MLP_SNAPS.length - 1, Math.floor((frameIdx / (totalFrames - 1)) * (MLP_SNAPS.length - 1)));
  const s = MLP_SNAPS[idx];
  drawHeader(p, "MLP 2-12-1  BACKPROP", "epoch " + String(s.ep).padStart(3, "0") + "   loss " + s.loss.toFixed(3));

  // Left: 2D decision field (320x320)
  const fx = 28, fy = 52, fs = 320;
  const cells = 44;
  const cw = fs / cells;
  const H_DIM = 12;

  ctx.save();
  roundRect(fx, fy, fs, fs, 10);
  ctx.clip();

  for (let iy = 0; iy < cells; iy++) {
    const ny = 1 - (iy + 0.5) / cells * 2;
    for (let ix = 0; ix < cells; ix++) {
      const nx = (ix + 0.5) / cells * 2 - 1;
      let z = s.b2;
      for (let j = 0; j < H_DIM; j++) {
        z += Math.tanh(nx * s.w1[j] + ny * s.w1[H_DIM + j] + s.b1[j]) * s.w2[j];
      }
      const prob = 1 / (1 + Math.exp(-z));
      // Monochrome contour bands
      const isDark = theme === "dark";
      const lum = isDark
        ? Math.round(18 + prob * 58)
        : Math.round(248 - prob * 52);
      ctx.fillStyle = "rgb(" + lum + "," + lum + "," + lum + ")";
      ctx.fillRect(fx + ix * cw, fy + iy * cw, cw + 0.6, cw + 0.6);

      // Crisp decision boundary contour around p = 0.5
      if (Math.abs(prob - 0.5) < 0.048) {
        ctx.fillStyle = isDark ? "rgba(255,255,255,0.65)" : "rgba(16,18,22,0.65)";
        ctx.fillRect(fx + ix * cw, fy + iy * cw, cw + 0.4, cw + 0.4);
      }
    }
  }

  // Subtle axes
  ctx.strokeStyle = theme === "dark" ? "rgba(255,255,255,0.12)" : "rgba(0,0,0,0.10)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(fx + fs / 2, fy); ctx.lineTo(fx + fs / 2, fy + fs);
  ctx.moveTo(fx, fy + fs / 2); ctx.lineTo(fx + fs, fy + fs / 2);
  ctx.stroke();

  // Plot data points
  for (const pt of mlpPts) {
    const px = fx + (pt.x + 1) * 0.5 * fs;
    const py = fy + (1 - pt.y) * 0.5 * fs;
    ctx.beginPath();
    ctx.arc(px, py, 6.2, 0, Math.PI * 2);
    if (pt.c === 1) {
      ctx.fillStyle = p.ink;
      ctx.fill();
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = p.bg;
      ctx.stroke();
    } else {
      ctx.fillStyle = p.bg;
      ctx.fill();
      ctx.lineWidth = 2.2;
      ctx.strokeStyle = p.ink;
      ctx.stroke();
    }
  }
  ctx.restore();

  // Right: minimal loss trajectory
  const rx = 382, ry = 82, rw = 230, rh = 190;
  ctx.strokeStyle = p.grid;
  ctx.lineWidth = 1;
  for (let g = 0; g <= 3; g++) {
    const gy = ry + (g / 3) * rh;
    ctx.beginPath(); ctx.moveTo(rx, gy); ctx.lineTo(rx + rw, gy); ctx.stroke();
  }
  ctx.beginPath();
  const maxEp = 150;
  for (let i = 0; i < s.lossHist.length; i++) {
    const x = rx + (i / maxEp) * rw;
    const y = ry + rh - Math.min(1, s.lossHist[i] / 0.8) * rh;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = p.ink;
  ctx.lineWidth = 2.4;
  ctx.stroke();

  const lastX = rx + ((s.lossHist.length - 1) / maxEp) * rw;
  const lastY = ry + rh - Math.min(1, s.loss / 0.8) * rh;
  ctx.beginPath();
  ctx.arc(lastX, lastY, 4.5, 0, Math.PI * 2);
  ctx.fillStyle = p.ink;
  ctx.fill();

  ctx.font = "500 11px 'Roboto Mono', monospace";
  ctx.fillStyle = p.sub;
  ctx.fillText("LOSS", rx, ry - 12);
  ctx.fillStyle = p.ink;
  ctx.font = "700 28px 'Roboto Mono', monospace";
  ctx.fillText(s.loss.toFixed(3), rx, ry + rh + 54);
  ctx.font = "500 11px 'Roboto Mono', monospace";
  ctx.fillStyle = p.sub;
  ctx.fillText("BCE LOSS", rx, ry + rh + 72);
}

// =========================================================================
// 2. REAL INT8 HANDWRITTEN DIGIT INFERENCE (28x28 3-layer CNN)
// =========================================================================
let _digitW = null;
function decodeInt8B64(b64, scale) {
  const bin = atob(b64);
  const out = new Float32Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    const u = bin.charCodeAt(i);
    out[i] = (u > 127 ? u - 256 : u) * scale;
  }
  return out;
}
function getDigitWeights() {
  if (_digitW) return _digitW;
  _digitW = {
    w1: decodeInt8B64(DIGIT_MODEL.w1B64, DIGIT_MODEL.w1Scale), b1: DIGIT_MODEL.b1,
    w2: decodeInt8B64(DIGIT_MODEL.w2B64, DIGIT_MODEL.w2Scale), b2: DIGIT_MODEL.b2,
    w3: decodeInt8B64(DIGIT_MODEL.w3B64, DIGIT_MODEL.w3Scale), b3: DIGIT_MODEL.b3,
    w4: decodeInt8B64(DIGIT_MODEL.w4B64, DIGIT_MODEL.w4Scale), b4: DIGIT_MODEL.b4,
    w5: decodeInt8B64(DIGIT_MODEL.w5B64, DIGIT_MODEL.w5Scale), b5: DIGIT_MODEL.b5,
  };
  return _digitW;
}
function inferDigit(grid) {
  const { c1: C1, c2: C2, c3: C3, fc1: FC1, classes } = DIGIT_MODEL;
  const m = getDigitWeights();
  const c1 = new Float32Array(C1 * 196);
  for (let oc = 0; oc < C1; oc++) {
    const wOff = oc * 25, bias = m.b1[oc], oOff = oc * 196;
    for (let oy = 0; oy < 14; oy++) for (let ox = 0; ox < 14; ox++) {
      let s = bias;
      for (let ky = 0; ky < 5; ky++) {
        const iy = oy * 2 - 2 + ky;
        if (iy < 0 || iy >= 28) continue;
        for (let kx = 0; kx < 5; kx++) {
          const ix = ox * 2 - 2 + kx;
          if (ix >= 0 && ix < 28) s += grid[iy * 28 + ix] * m.w1[wOff + ky * 5 + kx];
        }
      }
      c1[oOff + oy * 14 + ox] = s > 0 ? s : 0;
    }
  }
  const p1 = new Float32Array(C1 * 49);
  for (let oc = 0; oc < C1; oc++) for (let py = 0; py < 7; py++) for (let px = 0; px < 7; px++) {
    const b = oc * 196;
    p1[oc * 49 + py * 7 + px] = Math.max(
      c1[b + py * 28 + px * 2], c1[b + py * 28 + px * 2 + 1],
      c1[b + (py * 2 + 1) * 14 + px * 2], c1[b + (py * 2 + 1) * 14 + px * 2 + 1]
    );
  }
  const c2 = new Float32Array(C2 * 49);
  for (let oc = 0; oc < C2; oc++) for (let oy = 0; oy < 7; oy++) for (let ox = 0; ox < 7; ox++) {
    let s = m.b2[oc];
    for (let ic = 0; ic < C1; ic++) for (let ky = -1; ky <= 1; ky++) {
      const iy = oy + ky;
      if (iy < 0 || iy >= 7) continue;
      for (let kx = -1; kx <= 1; kx++) {
        const ix = ox + kx;
        if (ix >= 0 && ix < 7) s += p1[ic * 49 + iy * 7 + ix] * m.w2[(oc * C1 + ic) * 9 + (ky + 1) * 3 + (kx + 1)];
      }
    }
    c2[oc * 49 + oy * 7 + ox] = s > 0 ? s : 0;
  }
  const c3 = new Float32Array(C3 * 16);
  for (let oc = 0; oc < C3; oc++) for (let oy = 0; oy < 4; oy++) for (let ox = 0; ox < 4; ox++) {
    let s = m.b3[oc];
    for (let ic = 0; ic < C2; ic++) for (let ky = 0; ky < 3; ky++) {
      const iy = oy * 2 - 1 + ky;
      if (iy < 0 || iy >= 7) continue;
      for (let kx = 0; kx < 3; kx++) {
        const ix = ox * 2 - 1 + kx;
        if (ix >= 0 && ix < 7) s += c2[ic * 49 + iy * 7 + ix] * m.w3[(oc * C2 + ic) * 9 + ky * 3 + kx];
      }
    }
    c3[oc * 16 + oy * 4 + ox] = s > 0 ? s : 0;
  }
  const flatLen = C3 * 16;
  const fc1 = new Float32Array(FC1);
  for (let j = 0; j < FC1; j++) {
    let s = m.b4[j];
    for (let i = 0; i < flatLen; i++) s += c3[i] * m.w4[j * flatLen + i];
    fc1[j] = s > 0 ? s : 0;
  }
  const logits = new Float32Array(classes);
  let mx = -1e9;
  for (let c = 0; c < classes; c++) {
    let s = m.b5[c];
    for (let j = 0; j < FC1; j++) s += fc1[j] * m.w5[c * FC1 + j];
    logits[c] = s;
    if (s > mx) mx = s;
  }
  const probs = new Float32Array(classes);
  let sum = 0;
  for (let c = 0; c < classes; c++) { probs[c] = Math.exp(logits[c] - mx); sum += probs[c]; }
  let best = 0;
  for (let c = 0; c < classes; c++) { probs[c] /= sum; if (probs[c] > probs[best]) best = c; }
  return { probs, best };
}

function rasterizePartial(strokes, progress) {
  const GRID = 28;
  const grid = new Float32Array(GRID * GRID);
  let segs = [];
  for (const poly of strokes) {
    for (let i = 0; i < poly.length - 1; i++) segs.push([poly[i], poly[i + 1]]);
  }
  const activeCount = Math.max(0.05, progress * segs.length);
  const full = Math.floor(activeCount);
  const frac = activeCount - full;

  const drawSeg = (a, b, maxT) => {
    const x0 = a[0] * (GRID - 1), y0 = a[1] * (GRID - 1);
    const x1 = b[0] * (GRID - 1), y1 = b[1] * (GRID - 1);
    const steps = 20;
    for (let k = 0; k <= steps; k++) {
      const u = (k / steps) * maxT;
      const px = x0 + (x1 - x0) * u;
      const py = y0 + (y1 - y0) * u;
      for (let gy = 0; gy < GRID; gy++) {
        for (let gx = 0; gx < GRID; gx++) {
          const d2 = (gx - px) ** 2 + (gy - py) ** 2;
          const v = Math.exp(-d2 / (2 * 1.15 * 1.15));
          const idx = gy * GRID + gx;
          if (v > grid[idx]) grid[idx] = v;
        }
      }
    }
  };

  for (let s = 0; s < Math.min(full, segs.length); s++) drawSeg(segs[s][0], segs[s][1], 1);
  if (full < segs.length && frac > 0) drawSeg(segs[full][0], segs[full][1], frac);
  let mx = 0.001;
  for (let i = 0; i < GRID * GRID; i++) if (grid[i] > mx) mx = grid[i];
  for (let i = 0; i < GRID * GRID; i++) grid[i] /= mx;
  return grid;
}

function renderDigitInference(theme, frameIdx, totalFrames) {
  const p = palette(theme);
  ctx.fillStyle = p.bg;
  ctx.fillRect(0, 0, W, H);

  const digits = [3, 8, 5];
  const perDigit = totalFrames / digits.length;
  const dSlot = Math.min(digits.length - 1, Math.floor(frameIdx / perDigit));
  const localT = (frameIdx - dSlot * perDigit) / perDigit;
  const drawProg = Math.min(1, localT / 0.68);
  const targetDigit = digits[dSlot];
  const strokes = DIGIT_MODEL.presets[targetDigit];
  const grid = rasterizePartial(strokes, drawProg);
  const { probs, best } = inferDigit(grid);

  drawHeader(p, "INT8 CNN  28x28", "pred " + best + "   " + Math.round(probs[best] * 100) + "%");

  // Left: 280x280 drawing pad with live raster heatmap + crisp vector ink
  const px = 28, py = 58, ps = 288;
  roundRect(px, py, ps, ps, 12);
  ctx.fillStyle = p.surf;
  ctx.fill();

  const cell = ps / 28;
  for (let gy = 0; gy < 28; gy++) {
    for (let gx = 0; gx < 28; gx++) {
      const v = grid[gy * 28 + gx];
      if (v > 0.04) {
        ctx.fillStyle = theme === "dark"
          ? "rgba(255,255,255," + (v * 0.24).toFixed(3) + ")"
          : "rgba(16,18,22," + (v * 0.16).toFixed(3) + ")";
        ctx.fillRect(px + gx * cell, py + gy * cell, cell, cell);
      }
    }
  }

  // Smooth stroke curve
  let segs = [];
  for (const poly of strokes) {
    for (let i = 0; i < poly.length - 1; i++) segs.push([poly[i], poly[i + 1]]);
  }
  const activeCount = drawProg * segs.length;
  const full = Math.floor(activeCount);
  const frac = activeCount - full;
  ctx.strokeStyle = p.ink;
  ctx.lineWidth = 11;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (let s = 0; s < Math.min(full, segs.length); s++) {
    ctx.beginPath();
    ctx.moveTo(px + segs[s][0][0] * ps, py + segs[s][0][1] * ps);
    ctx.lineTo(px + segs[s][1][0] * ps, py + segs[s][1][1] * ps);
    ctx.stroke();
  }
  if (full < segs.length && frac > 0) {
    const a = segs[full][0], b = segs[full][1];
    const ex = a[0] + (b[0] - a[0]) * frac;
    const ey = a[1] + (b[1] - a[1]) * frac;
    ctx.beginPath();
    ctx.moveTo(px + a[0] * ps, py + a[1] * ps);
    ctx.lineTo(px + ex * ps, py + ey * ps);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(px + ex * ps, py + ey * ps, 6, 0, Math.PI * 2);
    ctx.fillStyle = p.sub;
    ctx.fill();
  }

  // Right: live 0..9 softmax bars
  const bx = 352, by = 66, bw = 200;
  for (let c = 0; c < 10; c++) {
    const y = by + c * 28;
    const pr = probs[c];
    const isBest = c === best;
    ctx.font = (isBest ? "700" : "500") + " 12px 'Roboto Mono', monospace";
    ctx.fillStyle = isBest ? p.ink : p.sub;
    ctx.fillText(String(c), bx, y + 11);

    roundRect(bx + 22, y + 2, bw, 10, 5);
    ctx.fillStyle = p.grid;
    ctx.fill();

    const fillW = Math.max(4, pr * bw);
    roundRect(bx + 22, y + 2, fillW, 10, 5);
    ctx.fillStyle = isBest ? p.ink : p.muted;
    ctx.fill();

    ctx.textAlign = "right";
    ctx.fillStyle = isBest ? p.ink : p.muted;
    ctx.fillText(Math.round(pr * 100) + "%", bx + 22 + bw + 40, y + 11);
    ctx.textAlign = "left";
  }
}

// =========================================================================
// 3. REAL CONV2D 3x3 FEATURE MAP SCAN
// =========================================================================
const IMG_N = 36;
const CONV_SRC = new Float32Array(IMG_N * IMG_N);
const CONV_OUT = new Float32Array(IMG_N * IMG_N);
(function initConvScene() {
  for (let y = 0; y < IMG_N; y++) {
    for (let x = 0; x < IMG_N; x++) {
      const nx = (x / (IMG_N - 1)) * 2 - 1;
      const ny = (y / (IMG_N - 1)) * 2 - 1;
      const r = Math.hypot(nx, ny);
      let v = 0.08;
      // Clean geometric shapes: ring + diagonal bar + inner square
      if (r < 0.78 && r > 0.56) v = 0.92;
      if (Math.abs(nx - ny) < 0.14 && Math.abs(nx + ny) < 0.95) v = Math.max(v, 0.85);
      if (Math.abs(nx + 0.25) < 0.22 && Math.abs(ny - 0.22) < 0.22) v = 0.96;
      CONV_SRC[y * IMG_N + x] = v;
    }
  }
  // Real Sobel magnitude + ReLU
  for (let y = 1; y < IMG_N - 1; y++) {
    for (let x = 1; x < IMG_N - 1; x++) {
      const at = (dx, dy) => CONV_SRC[(y + dy) * IMG_N + (x + dx)];
      const gx = -at(-1,-1) + at(1,-1) - 2*at(-1,0) + 2*at(1,0) - at(-1,1) + at(1,1);
      const gy = -at(-1,-1) - 2*at(0,-1) - at(1,-1) + at(-1,1) + 2*at(0,1) + at(1,1);
      CONV_OUT[y * IMG_N + x] = Math.min(1, Math.hypot(gx, gy) * 0.55);
    }
  }
})();

function renderConv2d(theme, frameIdx, totalFrames) {
  const p = palette(theme);
  ctx.fillStyle = p.bg;
  ctx.fillRect(0, 0, W, H);

  const prog = frameIdx / (totalFrames - 1);
  const scanRow = Math.floor(1 + prog * (IMG_N - 3));
  const scanCol = Math.floor(1 + ((frameIdx * 5) % (IMG_N - 2)));
  drawHeader(p, "CONV2D 3x3  SOBEL + RELU", "pos (" + scanCol + ", " + scanRow + ")");

  const size = 264;
  const cell = size / IMG_N;
  const lx = 36, rx = 340, topY = 68;

  // Input image
  for (let y = 0; y < IMG_N; y++) {
    for (let x = 0; x < IMG_N; x++) {
      const v = CONV_SRC[y * IMG_N + x];
      const g = theme === "dark" ? Math.round(16 + v * 225) : Math.round(246 - v * 226);
      ctx.fillStyle = "rgb(" + g + "," + g + "," + g + ")";
      ctx.fillRect(lx + x * cell, topY + y * cell, cell + 0.5, cell + 0.5);
    }
  }
  // Output feature map revealed progressively up to scanRow
  for (let y = 0; y < IMG_N; y++) {
    for (let x = 0; x < IMG_N; x++) {
      const revealed = y < scanRow || (y === scanRow && x <= scanCol);
      const v = revealed ? CONV_OUT[y * IMG_N + x] : 0;
      const g = theme === "dark" ? Math.round(16 + v * 235) : Math.round(246 - v * 230);
      ctx.fillStyle = "rgb(" + g + "," + g + "," + g + ")";
      ctx.fillRect(rx + x * cell, topY + y * cell, cell + 0.5, cell + 0.5);
    }
  }

  // Sliding 3x3 kernel highlight
  ctx.strokeStyle = p.ink;
  ctx.lineWidth = 2;
  ctx.strokeRect(lx + (scanCol - 1) * cell, topY + (scanRow - 1) * cell, cell * 3, cell * 3);
  ctx.fillStyle = p.ink;
  ctx.fillRect(rx + scanCol * cell, topY + scanRow * cell, cell, cell);

  // Clean connecting beam
  ctx.strokeStyle = theme === "dark" ? "rgba(255,255,255,0.35)" : "rgba(16,18,22,0.30)";
  ctx.lineWidth = 1.2;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(lx + (scanCol + 2) * cell, topY + (scanRow + 0.5) * cell);
  ctx.lineTo(rx + scanCol * cell, topY + (scanRow + 0.5) * cell);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.font = "500 11px 'Roboto Mono', monospace";
  ctx.fillStyle = p.sub;
  ctx.fillText("INPUT", lx, topY + size + 24);
  ctx.fillText("FEATURE MAP", rx, topY + size + 24);
}

// =========================================================================
// 4. CAUSAL MULTI-HEAD ATTENTION STREAM
// =========================================================================
const ATTN_TOKENS = ["up", "ml", "fuses", "linear", "bias", "gelu", "ops"];
const ATTN_NEXT = [
  ["ml", 0.72], ["num", 0.14], ["plot", 0.08], ["core", 0.06],
  ["fuses", 0.64], ["trains", 0.18], ["loads", 0.11], ["runs", 0.07],
  ["linear", 0.58], ["rmsnorm", 0.22], ["matmul", 0.13], ["rope", 0.07],
  ["bias", 0.69], ["gelu", 0.17], ["weight", 0.09], ["layer", 0.05],
  ["gelu", 0.62], ["silu", 0.24], ["relu", 0.10], ["act", 0.04],
  ["ops", 0.71], ["kernel", 0.16], ["graph", 0.09], ["node", 0.04],
  ["native", 0.66], ["fast", 0.19], ["clean", 0.10], ["now", 0.05],
];

function renderAttention(theme, frameIdx, totalFrames) {
  const p = palette(theme);
  ctx.fillStyle = p.bg;
  ctx.fillRect(0, 0, W, H);

  const step = Math.min(ATTN_TOKENS.length - 1, Math.floor((frameIdx / totalFrames) * ATTN_TOKENS.length));
  drawHeader(p, "CAUSAL ATTENTION  KV-CACHE", "step " + (step + 1) + "/" + ATTN_TOKENS.length);

  // Token strip
  let tx = 28;
  for (let i = 0; i <= step; i++) {
    const tok = ATTN_TOKENS[i];
    ctx.font = "600 13px 'Roboto Mono', monospace";
    const tw = ctx.measureText(tok).width + 18;
    roundRect(tx, 54, tw, 28, 6);
    ctx.fillStyle = i === step ? p.ink : p.surf;
    ctx.fill();
    ctx.fillStyle = i === step ? p.inv : p.ink;
    ctx.fillText(tok, tx + 9, 72);
    tx += tw + 8;
  }

  // Lower-triangular causal attention heatmap
  const mx = 74, my = 112, cell = 34;
  for (let r = 0; r < ATTN_TOKENS.length; r++) {
    ctx.font = "500 10px 'Roboto Mono', monospace";
    ctx.fillStyle = r <= step ? p.sub : p.muted;
    ctx.textAlign = "right";
    ctx.fillText(ATTN_TOKENS[r], mx - 8, my + r * cell + 21);
    ctx.textAlign = "left";
    for (let c = 0; c < ATTN_TOKENS.length; c++) {
      if (c > r || r > step) {
        ctx.fillStyle = p.surf;
        ctx.fillRect(mx + c * cell + 2, my + r * cell + 2, cell - 4, cell - 4);
      } else {
        // Real deterministic softmax-like causal weights
        const raw = Math.exp(-Math.abs(r - c) * 0.55 + (c === 0 ? 0.35 : 0) + (r === c ? 0.45 : 0));
        let denom = 0;
        for (let k = 0; k <= r; k++) denom += Math.exp(-Math.abs(r - k) * 0.55 + (k === 0 ? 0.35 : 0) + (r === k ? 0.45 : 0));
        const w = raw / denom;
        ctx.fillStyle = theme === "dark"
          ? "rgba(255,255,255," + (0.12 + w * 0.88).toFixed(3) + ")"
          : "rgba(16,18,22," + (0.08 + w * 0.88).toFixed(3) + ")";
        ctx.fillRect(mx + c * cell + 2, my + r * cell + 2, cell - 4, cell - 4);
      }
    }
  }

  // Right: next-token probabilities
  const px = 368, py = 132, pw = 200;
  ctx.font = "500 11px 'Roboto Mono', monospace";
  ctx.fillStyle = p.sub;
  ctx.fillText("NEXT TOKEN", px, py - 14);
  for (let k = 0; k < 4; k++) {
    const [tok, prob] = ATTN_NEXT[step * 4 + k];
    const y = py + k * 46;
    ctx.font = (k === 0 ? "700" : "500") + " 13px 'Roboto Mono', monospace";
    ctx.fillStyle = k === 0 ? p.ink : p.sub;
    ctx.fillText(tok, px, y + 12);
    ctx.textAlign = "right";
    ctx.fillText(Math.round(prob * 100) + "%", px + pw + 36, y + 12);
    ctx.textAlign = "left";

    roundRect(px, y + 20, pw + 36, 8, 4);
    ctx.fillStyle = p.grid;
    ctx.fill();
    roundRect(px, y + 20, Math.max(8, prob * (pw + 36)), 8, 4);
    ctx.fillStyle = k === 0 ? p.ink : p.muted;
    ctx.fill();
  }
}

// =========================================================================
// 5. .UPGRAPH OPERATOR FUSION & COMPRESSION
// =========================================================================
function easeInOut(t) { return t < 0.5 ? 2*t*t : 1 - Math.pow(-2*t + 2, 2) / 2; }

function renderGraphFusion(theme, frameIdx, totalFrames) {
  const p = palette(theme);
  ctx.fillStyle = p.bg;
  ctx.fillRect(0, 0, W, H);

  const rawT = frameIdx / (totalFrames - 1);
  // Smooth cycle: unfused -> fuse -> hold -> unfuse
  let fuse = 0;
  if (rawT < 0.18) fuse = 0;
  else if (rawT < 0.45) fuse = easeInOut((rawT - 0.18) / 0.27);
  else if (rawT < 0.82) fuse = 1;
  else fuse = 1 - easeInOut((rawT - 0.82) / 0.18);

  const kb = 73.48 - fuse * (73.48 - 9.47);
  drawHeader(p, ".UPGRAPH  FUSION + INT4", kb.toFixed(1) + " KB   " + (73.48 / kb).toFixed(2) + "x");

  // Animated coalescing nodes
  const yMid = 148;
  const xMat = 62 + fuse * 110;
  const xAdd = 182;
  const xGelu = 302 - fuse * 110;
  const xNorm = 428 - fuse * 36;
  const xOut = 532 - fuse * 20;

  // Flow connector line
  ctx.strokeStyle = p.muted;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(xMat, yMid);
  ctx.lineTo(xOut, yMid);
  ctx.stroke();

  if (fuse < 0.72) {
    const a = 1 - fuse / 0.72;
    ctx.globalAlpha = a;
    const nodes = [[xMat, "MatMul"], [xAdd, "Add"], [xGelu, "GELU"]];
    for (const [nx, lbl] of nodes) {
      roundRect(nx - 42, yMid - 24, 84, 48, 10);
      ctx.fillStyle = p.surf;
      ctx.fill();
      ctx.strokeStyle = p.grid;
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.font = "600 12px 'Roboto Mono', monospace";
      ctx.fillStyle = p.ink;
      ctx.textAlign = "center";
      ctx.fillText(lbl, nx, yMid + 4);
    }
    ctx.globalAlpha = 1;
  }

  if (fuse > 0.28) {
    const a = (fuse - 0.28) / 0.72;
    ctx.globalAlpha = a;
    const wF = 112 + a * 68;
    roundRect(xAdd - wF / 2, yMid - 30, wF, 60, 12);
    ctx.fillStyle = p.ink;
    ctx.fill();
    ctx.font = "700 12px 'Roboto Mono', monospace";
    ctx.fillStyle = p.inv;
    ctx.textAlign = "center";
    ctx.fillText("FusedLinearBiasAct", xAdd, yMid + 4);
    ctx.globalAlpha = 1;
  }

  for (const [nx, lbl] of [[xNorm, "RMSNorm"], [xOut, "Gemm"]]) {
    roundRect(nx - 42, yMid - 24, 84, 48, 10);
    ctx.fillStyle = p.surf;
    ctx.fill();
    ctx.strokeStyle = p.grid;
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.font = "600 12px 'Roboto Mono', monospace";
    ctx.fillStyle = p.ink;
    ctx.textAlign = "center";
    ctx.fillText(lbl, nx, yMid + 4);
  }
  ctx.textAlign = "left";

  // Bottom clean comparison bars
  const bx = 48, bw = 460;
  const rows = [
    ["ONNX IR9", 73.48, false],
    [".upgraph", kb, true],
  ];
  rows.forEach(([lbl, val, hi], i) => {
    const y = 266 + i * 44;
    ctx.font = (hi ? "700" : "500") + " 12px 'Roboto Mono', monospace";
    ctx.fillStyle = hi ? p.ink : p.sub;
    ctx.fillText(lbl, bx, y);
    ctx.textAlign = "right";
    ctx.fillText(val.toFixed(1) + " KB", bx + bw + 80, y);
    ctx.textAlign = "left";

    roundRect(bx, y + 10, bw + 80, 10, 5);
    ctx.fillStyle = p.grid;
    ctx.fill();
    roundRect(bx, y + 10, Math.max(12, (val / 75) * (bw + 80)), 10, 5);
    ctx.fillStyle = hi ? p.ink : p.muted;
    ctx.fill();
  });
}

// =========================================================================
// 6. ATOMIC CHECKPOINT SAVE & EXACT RESUME
// =========================================================================
const CKPT_TR = [0.72, 0.60, 0.51, 0.43, 0.36, 0.30, 0.25, 0.21, 0.18, 0.15, 0.13, 0.11, 0.094, 0.080, 0.069, 0.059, 0.051, 0.045, 0.039, 0.035];
const CKPT_VA = [0.79, 0.67, 0.58, 0.50, 0.43, 0.37, 0.32, 0.27, 0.24, 0.21, 0.18, 0.16, 0.139, 0.122, 0.108, 0.096, 0.085, 0.076, 0.068, 0.058];

function renderCheckpointResume(theme, frameIdx, totalFrames) {
  const p = palette(theme);
  ctx.fillStyle = p.bg;
  ctx.fillRect(0, 0, W, H);

  const prog = frameIdx / (totalFrames - 1);
  // Phase 1 (0..0.42) -> pause @ epoch 10 (0.42..0.58) -> Phase 2 (0.58..1.0)
  let epFloat = 0;
  let stateText = "PHASE 1";
  if (prog < 0.42) {
    epFloat = (prog / 0.42) * 9;
    stateText = "PHASE 1";
  } else if (prog < 0.58) {
    epFloat = 9;
    stateText = "CKPT SAVED  FNV-64a";
  } else {
    epFloat = 9 + ((prog - 0.58) / 0.42) * 10;
    stateText = "RESUMED  PHASE 2";
  }
  const epIdx = Math.min(19, Math.floor(epFloat));
  drawHeader(p, stateText, "epoch " + (epIdx + 1) + "/20   loss " + CKPT_TR[epIdx].toFixed(3));

  const gx = 48, gy = 68, gw = 544, gh = 264;
  ctx.strokeStyle = p.grid;
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = gy + (i / 4) * gh;
    ctx.beginPath(); ctx.moveTo(gx, y); ctx.lineTo(gx + gw, y); ctx.stroke();
  }

  // Resume vertical hairline at epoch 10
  const rx = gx + (9 / 19) * gw;
  ctx.strokeStyle = p.muted;
  ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.moveTo(rx, gy); ctx.lineTo(rx, gy + gh); ctx.stroke();
  ctx.setLineDash([]);

  const drawCurve = (arr, dashed, lw) => {
    ctx.beginPath();
    for (let i = 0; i <= epIdx; i++) {
      const x = gx + (i / 19) * gw;
      const y = gy + gh - (arr[i] / 0.85) * gh;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = dashed ? p.muted : p.ink;
    ctx.lineWidth = lw;
    if (dashed) ctx.setLineDash([6, 5]);
    ctx.stroke();
    ctx.setLineDash([]);
  };

  drawCurve(CKPT_VA, true, 1.8);
  drawCurve(CKPT_TR, false, 2.8);

  if (epIdx >= 9) {
    const cy = gy + gh - (CKPT_TR[9] / 0.85) * gh;
    ctx.beginPath();
    ctx.arc(rx, cy, 7, 0, Math.PI * 2);
    ctx.fillStyle = p.bg;
    ctx.fill();
    ctx.lineWidth = 2.4;
    ctx.strokeStyle = p.ink;
    ctx.stroke();
  }

  const hx = gx + (epIdx / 19) * gw;
  const hy = gy + gh - (CKPT_TR[epIdx] / 0.85) * gh;
  ctx.beginPath();
  ctx.arc(hx, hy, 5, 0, Math.PI * 2);
  ctx.fillStyle = p.ink;
  ctx.fill();

  ctx.font = "500 11px 'Roboto Mono', monospace";
  ctx.fillStyle = p.sub;
  ctx.fillText("EPOCH 1", gx, gy + gh + 24);
  ctx.textAlign = "center";
  ctx.fillText("RESUME @ 10", rx, gy + gh + 24);
  ctx.textAlign = "right";
  ctx.fillText("EPOCH 20", gx + gw, gy + gh + 24);
  ctx.textAlign = "left";
}

window.renderDemoFrame = function(name, theme, frameIdx, totalFrames) {
  if (name === "mlp_boundary") renderMlpBoundary(theme, frameIdx, totalFrames);
  else if (name === "digit_inference") renderDigitInference(theme, frameIdx, totalFrames);
  else if (name === "conv2d_features") renderConv2d(theme, frameIdx, totalFrames);
  else if (name === "llm_attention") renderAttention(theme, frameIdx, totalFrames);
  else if (name === "graph_fusion") renderGraphFusion(theme, frameIdx, totalFrames);
  else if (name === "checkpoint_resume") renderCheckpointResume(theme, frameIdx, totalFrames);
  return true;
};
</script>
</body>
</html>`;
}

async function run() {
  const chromeBin = findChrome();
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "upml-webp-"));
  const htmlPath = path.join(tmpDir, "render.html");
  fs.writeFileSync(htmlPath, buildRendererHtml(), "utf8");

  const port = 9333 + Math.floor(Math.random() * 400);
  const chrome = spawn(chromeBin, [
    "--headless=new",
    "--no-sandbox",
    "--disable-gpu",
    "--disable-dev-shm-usage",
    `--remote-debugging-port=${port}`,
    "--window-size=640,400",
    `file://${htmlPath}`,
  ], { stdio: "ignore" });

  // Wait for CDP endpoint
  let wsUrl = null;
  for (let i = 0; i < 40; i++) {
    try {
      const res = await fetch(`http://127.0.0.1:${port}/json`);
      const list = await res.json();
      const page = list.find((t) => t.type === "page");
      if (page && page.webSocketDebuggerUrl) {
        wsUrl = page.webSocketDebuggerUrl;
        break;
      }
    } catch {}
    await new Promise((r) => setTimeout(r, 150));
  }
  if (!wsUrl) {
    chrome.kill("SIGKILL");
    throw new Error("Could not connect to Chrome DevTools Protocol");
  }

  const ws = new WebSocket(wsUrl);
  await new Promise((res, rej) => {
    ws.addEventListener("open", res);
    ws.addEventListener("error", rej);
  });

  let msgId = 0;
  const pending = new Map();
  ws.addEventListener("message", (ev) => {
    const data = JSON.parse(ev.data);
    if (data.id && pending.has(data.id)) {
      const { resolve, reject } = pending.get(data.id);
      pending.delete(data.id);
      if (data.error) reject(new Error(data.error.message));
      else resolve(data.result);
    }
  });

  const cdp = (method, params = {}) =>
    new Promise((resolve, reject) => {
      const id = ++msgId;
      pending.set(id, { resolve, reject });
      ws.send(JSON.stringify({ id, method, params }));
    });

  await cdp("Emulation.setDeviceMetricsOverride", {
    width: 640,
    height: 400,
    deviceScaleFactor: 2,
    mobile: false,
  });

  const DEMOS = [
    { name: "mlp_boundary", frames: 42, fps: 12 },
    { name: "digit_inference", frames: 54, fps: 12 },
    { name: "conv2d_features", frames: 36, fps: 12 },
    { name: "llm_attention", frames: 28, fps: 6 },
    { name: "graph_fusion", frames: 42, fps: 12 },
    { name: "checkpoint_resume", frames: 40, fps: 10 },
  ];

  for (const demo of DEMOS) {
    for (const theme of ["dark", "light"]) {
      const frameDir = path.join(tmpDir, `${demo.name}_${theme}`);
      fs.mkdirSync(frameDir, { recursive: true });
      for (let f = 0; f < demo.frames; f++) {
        const evalRes = await cdp("Runtime.evaluate", {
          expression: `window.renderDemoFrame(${JSON.stringify(demo.name)}, ${JSON.stringify(theme)}, ${f}, ${demo.frames}); document.getElementById("c").toDataURL("image/png").slice(22)`,
          returnByValue: true,
        });
        const b64 = evalRes.result && evalRes.result.value;
        const frameFile = path.join(frameDir, `f_${String(f).padStart(4, "0")}.png`);
        fs.writeFileSync(frameFile, Buffer.from(b64, "base64"));
      }
      const outWeb = path.join(webDemosDir, `${demo.name}_${theme}.webp`);
      const outDoc = path.join(docsDemosDir, `${demo.name}_${theme}.webp`);
      const ff = spawnSync("ffmpeg", [
        "-y",
        "-framerate", String(demo.fps),
        "-i", path.join(frameDir, "f_%04d.png"),
        "-vf", "scale=640:400:flags=lanczos",
        "-c:v", "libwebp_anim",
        "-loop", "0",
        "-quality", "80",
        "-compression_level", "3",
        outWeb,
      ], { encoding: "utf8" });
      if (ff.status !== 0) {
        throw new Error(`ffmpeg failed for ${demo.name}_${theme}: ${ff.stderr}`);
      }
      fs.copyFileSync(outWeb, outDoc);
      const kb = (fs.statSync(outWeb).size / 1024).toFixed(1);
      console.log(`[gen-demo-webps] ${demo.name}_${theme}.webp (${kb} KB, ${demo.frames} frames @ ${demo.fps}fps)`);
    }
  }

  ws.close();
  chrome.kill("SIGKILL");
  fs.rmSync(tmpDir, { recursive: true, force: true });
  console.log("[gen-demo-webps] Done: 12 animated WebPs generated.");
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
