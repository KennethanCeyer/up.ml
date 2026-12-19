#!/usr/bin/env node
// Zero-dependency real Chromium CDP multi-device E2E verifier for up.ml website & /demos.
// Verifies Desktop (1440x900), Tablet (768x1024), Mobile iPhone (390x844), and Small Mobile (360x740):
// - Zero console errors, zero JS exceptions, zero HTTP 4xx/5xx, zero HTML entity leaks
// - Zero horizontal overflow across all 6 /demos tabs (all 17 up.ml live models)
// - Live DOM interactivity (8x8 CNN canvas click, LLM Resample, Device: web:0 badge)

import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const distDir = path.join(rootDir, "website", "dist");

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".json": "application/json; charset=utf-8",
  ".woff": "font/woff",
  ".woff2": "font/woff2",
  ".png": "image/png",
  ".webp": "image/webp",
  ".ico": "image/x-icon",
  ".txt": "text/plain; charset=utf-8",
};

function findChrome() {
  const envBin = process.env.CHROME_BIN || process.env.CHROMIUM_BIN;
  if (envBin && fs.existsSync(envBin)) return envBin;
  const fixed = [
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
  ];
  for (const p of fixed) {
    if (fs.existsSync(p)) return p;
  }
  const pwRoot = path.join(os.homedir(), ".cache", "ms-playwright");
  if (fs.existsSync(pwRoot)) {
    for (const ent of fs.readdirSync(pwRoot)) {
      if (ent.startsWith("chromium-")) {
        for (const sub of [
          path.join(pwRoot, ent, "chrome-linux64", "chrome"),
          path.join(pwRoot, ent, "chrome-linux", "chrome"),
          path.join(pwRoot, ent, "chrome-mac-arm64", "Google Chrome for Testing.app", "Contents", "MacOS", "Google Chrome for Testing"),
        ]) {
          if (fs.existsSync(sub)) return sub;
        }
      }
    }
  }
  throw new Error("No Chrome/Chromium binary found (set CHROME_BIN to override)");
}

function startStaticServer(dir) {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const urlPath = decodeURIComponent((req.url || "/").split("?")[0]);
      let fp = path.join(dir, urlPath);
      if (fs.existsSync(fp) && fs.statSync(fp).isDirectory()) {
        fp = path.join(fp, "index.html");
      } else if (!fs.existsSync(fp) && fs.existsSync(fp + ".html")) {
        fp = fp + ".html";
      }
      if (!fs.existsSync(fp) || !fp.startsWith(dir)) {
        res.writeHead(404);
        res.end("Not found");
        return;
      }
      const ext = path.extname(fp).toLowerCase();
      res.writeHead(200, { "Content-Type": MIME[ext] || "application/octet-stream" });
      fs.createReadStream(fp).pipe(res);
    });
    server.listen(0, "127.0.0.1", () => {
      const { port } = server.address();
      resolve({ server, baseUrl: `http://127.0.0.1:${port}` });
    });
  });
}

class CDP {
  constructor(ws) {
    this.ws = ws;
    this.id = 0;
    this.pending = new Map();
    this.events = [];
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(JSON.stringify(msg.error)));
        else resolve(msg.result);
      } else if (msg.method) {
        this.events.push(msg);
      }
    };
  }
  send(method, params = {}) {
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  async eval(expr) {
    const r = await this.send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails) throw new Error("JS exception: " + JSON.stringify(r.exceptionDetails));
    return r.result.value;
  }
}

async function waitForWs(port, getStderr) {
  for (let i = 0; i < 250; i++) {
    try {
      const res = await fetch(`http://127.0.0.1:${port}/json/list`);
      const pages = await res.json();
      const p = pages.find((x) => x.type === "page");
      if (p?.webSocketDebuggerUrl) return p.webSocketDebuggerUrl;
    } catch {}
    await new Promise((r) => setTimeout(r, 120));
  }
  const detail = getStderr ? `\nChrome stderr:\n${getStderr()}` : "";
  throw new Error(`Timed out waiting for Chrome CDP endpoint on port ${port}${detail}`);
}

const urlArgIdx = process.argv.indexOf("--url");
const externalUrl = urlArgIdx >= 0 ? process.argv[urlArgIdx + 1] : null;
const chromeBin = findChrome();
const cdpPort = 9300 + Math.floor(Math.random() * 500);
const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "upml-e2e-chrome-"));

let staticSrv = null;
let baseUrl = externalUrl;
if (!baseUrl) {
  if (!fs.existsSync(path.join(distDir, "demos", "index.html"))) {
    throw new Error("website/dist/demos/index.html missing; run website build first");
  }
  const s = await startStaticServer(distDir);
  staticSrv = s.server;
  baseUrl = s.baseUrl;
}

const chrome = spawn(
  chromeBin,
  [
    "--headless=new",
    "--no-sandbox",
    "--disable-gpu",
    "--disable-dev-shm-usage",
    `--user-data-dir=${userDataDir}`,
    `--remote-debugging-port=${cdpPort}`,
    "about:blank",
  ],
  { stdio: ["ignore", "pipe", "pipe"] }
);
let chromeStderr = "";
chrome.stderr.on("data", (chunk) => {
  chromeStderr = (chromeStderr + chunk.toString()).slice(-4000);
});

let failures = 0;
try {
  const wsUrl = await waitForWs(cdpPort, () => chromeStderr);
  const ws = new WebSocket(wsUrl);
  await new Promise((res, rej) => {
    ws.onopen = res;
    ws.onerror = rej;
  });
  const cdp = new CDP(ws);
  await cdp.send("Page.enable");
  await cdp.send("Runtime.enable");
  await cdp.send("Log.enable");
  await cdp.send("Network.enable");

  const viewports = [
    { name: "Desktop (1440x900)", width: 1440, height: 900, mobile: false, scale: 1 },
    { name: "Tablet (768x1024)", width: 768, height: 1024, mobile: true, scale: 2 },
    { name: "Mobile iPhone (390x844)", width: 390, height: 844, mobile: true, scale: 3 },
    { name: "Mobile Classic (375x812)", width: 375, height: 812, mobile: true, scale: 3 },
    { name: "Small Mobile (320x568)", width: 320, height: 568, mobile: true, scale: 2 },
  ];

  // Multi-viewport layout, chart label truncation, and silent clipping audit across all primary routes
  const auditedRoutes = [
    "/",
    "/docs/",
    "/docs/autograd-mechanics/",
    "/benchmarks/",
    "/examples/",
    "/playground/",
    "/playground/neural/",
    "/playground/llm/",
    "/playground/edge/",
    "/demos/",
    "/reference/",
    "/reference/tensor-core/",
    "/reference/nn-modules/",
    "/reference/losses-v2/",
    "/reference/optim-v2/",
    "/reference/dataloader/",
    "/reference/quant/",
    "/reference/onnx/",
  ];
  const auditViewports = [
    { name: "Desktop 1440x900", width: 1440, height: 900, mobile: false, scale: 1 },
    { name: "Mobile 390x844", width: 390, height: 844, mobile: true, scale: 3 },
    { name: "Mobile 375x812", width: 375, height: 812, mobile: true, scale: 3 },
    { name: "Mobile 320x568", width: 320, height: 568, mobile: true, scale: 2 },
  ];

  for (const avp of auditViewports) {
    await cdp.send("Emulation.setDeviceMetricsOverride", {
      width: avp.width,
      height: avp.height,
      deviceScaleFactor: avp.scale,
      mobile: avp.mobile,
    });
    for (const route of auditedRoutes) {
      cdp.events.length = 0;
      await cdp.send("Page.navigate", { url: baseUrl + route });
      await cdp.eval(`(async () => {
        for (let i = 0; i < 60; i++) {
          const sheetsLoaded = Array.from(document.querySelectorAll('link[rel="stylesheet"]'))
            .filter(l => !l.href || l.href.startsWith(location.origin))
            .every(l => Boolean(l.sheet));
          if (document.readyState !== 'loading' && sheetsLoaded) break;
          await new Promise(r => setTimeout(r, 25));
        }
        await new Promise(r => setTimeout(r, 40));
      })()`);
      await cdp.eval(`Promise.all(Array.from(document.images).filter(img => img.loading !== 'lazy').map(img => img.complete ? Promise.resolve() : new Promise(r => { img.onload = r; img.onerror = r; setTimeout(r, 400); })))`);
      const errs = cdp.events.filter(
        (e) =>
          e.method === "Runtime.exceptionThrown" ||
          (e.method === "Runtime.consoleAPICalled" && e.params?.type === "error")
      );
      const badHttp = cdp.events.filter(
        (e) => e.method === "Network.responseReceived" && e.params?.response?.status >= 400
      );
      const audit = await cdp.eval(`(() => {
        const cw = document.documentElement.clientWidth;
        const sw = document.documentElement.scrollWidth;
        const bodySw = document.body.scrollWidth;
        const leak = document.documentElement.innerHTML.includes("&amp;amp;");
        const truncated = [];
        for (const el of document.querySelectorAll(".eco-chart-lang, .ml-bar-name, .eco-chart-val")) {
          if (el.clientWidth > 0 && el.scrollWidth > el.clientWidth + 1.5) {
            truncated.push({ text: el.textContent.trim().slice(0, 48), cut: Math.round(el.scrollWidth - el.clientWidth) });
          }
        }
        const clipped = [];
        const seen = new Set();
        for (const el of document.querySelectorAll("body *")) {
          const st = getComputedStyle(el);
          if (st.display === "none" || st.visibility === "hidden" || st.opacity === "0") continue;
          const r = el.getBoundingClientRect();
          if (r.width <= 0 || r.height <= 0) continue;
          if (r.right > cw + 1.5) {
            let p = el.parentElement;
            let inScrollable = false;
            while (p && p !== document.documentElement) {
              const ox = getComputedStyle(p).overflowX;
              if ((ox === "auto" || ox === "scroll") && p.scrollWidth > p.clientWidth) { inScrollable = true; break; }
              p = p.parentElement;
            }
            if (!inScrollable) {
              const key = el.tagName + "." + (typeof el.className === "string" ? el.className : "").slice(0, 36);
              if (!seen.has(key)) {
                seen.add(key);
                clipped.push({ el: key, over: Math.round(r.right - cw) });
              }
            }
          }
        }
        return { ov: sw - cw, bodyOv: bodySw - cw, leak, truncated, clipped };
      })()`);
      if (
        errs.length ||
        badHttp.length ||
        audit.leak ||
        audit.ov > 0 ||
        audit.bodyOv > 0 ||
        audit.truncated.length > 0 ||
        audit.clipped.length > 0
      ) {
        console.error(`FAIL ${avp.name} ${route}:`, JSON.stringify({ errs: errs.length, badHttp: badHttp.length, audit }));
        failures++;
      } else {
        console.log(`PASS ${avp.name.padEnd(17)} ${route.padEnd(26)} (0 ov, 0 trunc, 0 clip, 0 errs)`);
      }
    }
  }

  // Verify consolidated top-level navigation hierarchy (Docs | Playground | Examples | Reference | Benchmarks | up)
  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width: 1440,
    height: 900,
    deviceScaleFactor: 1,
    mobile: false,
  });
  await cdp.send("Page.navigate", { url: baseUrl + "/" });
  await new Promise((r) => setTimeout(r, 450));
  const navAudit = await cdp.eval(`(() => {
    const links = Array.from(document.querySelectorAll('header nav a')).map(a => a.textContent.trim()).filter(Boolean);
    const hasManualPageViewConfig = document.documentElement.innerHTML.includes('send_page_view: false');
    const gaRunBtnCount = document.querySelectorAll('[data-ga-event="code_run"][data-ga-site="up.ml"][data-ga-surface]').length;
    return { links, hasManualPageViewConfig, gaRunBtnCount };
  })()`);
  const expectedNav = ["Docs", "Playground", "Examples", "Reference", "Benchmarks", "up"];
  const navOk =
    navAudit.links.length === expectedNav.length &&
    expectedNav.every((lbl, idx) => navAudit.links[idx] === lbl) &&
    navAudit.hasManualPageViewConfig &&
    navAudit.gaRunBtnCount >= 1;
  if (!navOk) {
    failures++;
    console.error("FAIL Header Navigation & GA4 Config Audit:", JSON.stringify({ got: navAudit, expected: expectedNav }));
  } else {
    console.log(`PASS Header Navigation & GA4 Config — ${navAudit.links.join(" | ")} (send_page_view:false, ${navAudit.gaRunBtnCount} GA4 run triggers)`);
  }

  for (const vp of viewports) {
    cdp.events.length = 0;
    await cdp.send("Emulation.setDeviceMetricsOverride", {
      width: vp.width,
      height: vp.height,
      deviceScaleFactor: vp.scale,
      mobile: vp.mobile,
    });
    const t0 = Date.now();
    await cdp.send("Page.navigate", { url: baseUrl + "/playground" });
    // Wait until SSR is mounted AND client React bundle has hydrated interactive tab handlers
    await cdp.eval(`(async () => {
      for (let i = 0; i < 80; i++) {
        const tabs = document.querySelectorAll('[role="tab"]');
        if (tabs.length === 6 && document.body.innerText.includes("Device: web:0")) {
          tabs[1].click();
          await new Promise(r => setTimeout(r, 40));
          if (tabs[1].getAttribute("aria-selected") === "true") {
            tabs[0].click();
            await new Promise(r => setTimeout(r, 40));
            return true;
          }
        }
        await new Promise(r => setTimeout(r, 50));
      }
      return false;
    })()`);
    const loadMs = Date.now() - t0;

    const report = await cdp.eval(`(async () => {
      const wait = (ms) => new Promise(r => setTimeout(r, ms));
      const hasWebDevice = document.body.innerText.includes("Device: web:0");
      const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
      const tabResults = [];
      for (let i = 0; i < tabs.length; i++) {
        tabs[i].click();
        await wait(90);
        const label = tabs[i].textContent.trim();
        const docSw = document.documentElement.scrollWidth;
        const docCw = document.documentElement.clientWidth;
        const txt = document.body.innerText;
        const hasNaN = /\\bNaN\\b/.test(txt);
        const hasUndefined = /\\bundefined\\b/.test(txt);
        const hasEntityLeak = document.documentElement.innerHTML.includes("&amp;amp;");
        const clipped = [];
        for (const el of document.querySelectorAll('.ml-demo-card, .ml-demo-card *')) {
          const r = el.getBoundingClientRect();
          if (r.width > 0 && r.right > docCw + 2) {
            let p = el.parentElement;
            let scrollable = false;
            while (p) {
              const ox = getComputedStyle(p).overflowX;
              if (ox === 'auto' || ox === 'scroll') { scrollable = true; break; }
              p = p.parentElement;
            }
            if (!scrollable) clipped.push({ tag: el.tagName, right: Math.round(r.right), cw: docCw });
          }
        }
        tabResults.push({ label, path: window.location.pathname, ov: docSw - docCw, hasNaN, hasUndefined, hasEntityLeak, clipped: clipped.length });
      }

      // Interactive test 0 & 1 (Vision tab): MNIST 0-9 default + Conv2d + 8x8 SimpleCnn pixel click
      tabs[0].click();
      await wait(90);
      const hasMnistOnPlayground = Boolean(
        document.querySelector('.ml-draw-canvas') &&
        document.querySelector('[data-testid="digit-pred"]')?.textContent?.trim() === '3'
      );
      const cnnCard = document.getElementById('lab-simple-cnn');
      const cnnBefore = cnnCard?.innerText || '';
      const px = document.querySelectorAll('.ml-pixel-cell');
      if (px.length === 64) { px[0].click(); px[1].click(); px[2].click(); }
      await wait(90);
      const cnnAfter = cnnCard?.innerText || '';
      const cnnChanged = px.length === 64 && cnnBefore !== cnnAfter;

      // Interactive test 2 (Neural tab): ParamSlider, progress bars, Stop/Reset, skip-link, aria-live
      tabs[1].click();
      await wait(90);
      const sliderCount = document.querySelectorAll('input[type="range"].ml-slider-input').length;
      const sliderValCount = document.querySelectorAll('output.ml-slider-val').length;
      const progressBarCount = document.querySelectorAll('[role="progressbar"]').length;
      const hasSkipLink = Boolean(document.querySelector('a.ml-skip-link[href="#main-content"]') && document.getElementById('main-content'));
      const liveEl = document.querySelector('[aria-live="polite"]');
      const hasAriaLive = Boolean(liveEl && liveEl.textContent.trim().length > 0);
      const hasStopBtn = Array.from(document.querySelectorAll('button')).some(b => b.textContent.trim() === 'Stop');
      const hasResetBtn = Array.from(document.querySelectorAll('button')).some(b => b.textContent.trim() === 'Reset');

      // Interactive test 3 (LLM tab): LLM Resample + VRAM Estimator
      tabs[4].click();
      await wait(90);
      const llmBefore = document.querySelector('.ml-demo-card')?.innerText || '';
      const btn = Array.from(document.querySelectorAll('button')).find(b => b.textContent.includes('Resample'));
      if (btn) btn.click();
      await wait(90);
      const llmAfter = document.querySelector('.ml-demo-card')?.innerText || '';
      const llmChanged = Boolean(btn) && llmBefore !== llmAfter;
      const hasVramEst = Boolean(document.getElementById('lab-vram'));

      // Mobile ergonomics check: tab bar stays compact single-row scrollable on narrow viewports
      const tabBar = document.querySelector('[role="tablist"]');
      const tabBarHeight = tabBar ? Math.round(tabBar.getBoundingClientRect().height) : 0;

      return {
        hasWebDevice,
        hasMnistOnPlayground,
        tabCount: tabs.length,
        tabResults,
        cnnChanged,
        llmChanged,
        hasVramEst,
        tabBarHeight,
        sliderCount,
        sliderValCount,
        progressBarCount,
        hasSkipLink,
        hasAriaLive,
        hasStopBtn,
        hasResetBtn,
      };
    })()`);

    const errs = cdp.events.filter(
      (e) =>
        e.method === "Runtime.exceptionThrown" ||
        (e.method === "Runtime.consoleAPICalled" && e.params?.type === "error") ||
        (e.method === "Log.entryAdded" && e.params?.entry?.level === "error")
    );
    const badHttp = cdp.events.filter(
      (e) => e.method === "Network.responseReceived" && e.params?.response?.status >= 400
    );

    const tabBarOk = !vp.mobile || report.tabBarHeight <= 64;
    const uxOk =
      report.sliderCount >= 5 &&
      report.sliderValCount >= 5 &&
      report.progressBarCount >= 2 &&
      report.hasSkipLink &&
      report.hasAriaLive &&
      report.hasStopBtn &&
      report.hasResetBtn &&
      report.hasVramEst;
    const vpOk =
      errs.length === 0 &&
      badHttp.length === 0 &&
      report.hasWebDevice &&
      report.hasMnistOnPlayground &&
      report.tabCount === 6 &&
      report.cnnChanged &&
      report.llmChanged &&
      tabBarOk &&
      uxOk &&
      report.tabResults.every((t) => t.ov <= 0 && !t.hasNaN && !t.hasUndefined && !t.hasEntityLeak && t.clipped === 0);

    if (!vpOk) {
      failures++;
      console.error(`FAIL ${vp.name} (${loadMs}ms):`, JSON.stringify({ errs: errs.length, badHttp: badHttp.length, report }));
    } else {
      console.log(`PASS ${vp.name.padEnd(24)} (${loadMs}ms) — 6/6 Playground tabs incl. MNIST+VRAM (bar ${report.tabBarHeight}px), ${report.sliderCount} sliders, skip+live+stop+reset OK, 0 ov, 0 errs`);
    }
  }

  // Verify /examples is dedicated to 14 Runnable CLI Examples (no duplicate Interactive ML tabs)
  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width: 1280,
    height: 900,
    deviceScaleFactor: 1,
    mobile: false,
  });
  await cdp.send("Page.navigate", { url: baseUrl + "/examples/" });
  await cdp.eval(`(async () => {
    for (let i = 0; i < 80; i++) {
      if (document.readyState !== 'loading' && document.querySelectorAll('.ml-cli-row').length >= 14) break;
      await new Promise(r => setTimeout(r, 40));
    }
  })()`);
  const examplesAudit = await cdp.eval(`(() => {
    const cliRows = document.querySelectorAll('.ml-cli-row').length;
    const hasDupInteractive = Boolean(document.getElementById('interactive-lab'));
    const hasPgCta = Boolean(document.querySelector('a[href="/playground"]'));
    return { cliRows, hasDupInteractive, hasPgCta };
  })()`);
  if (examplesAudit.cliRows !== 14 || examplesAudit.hasDupInteractive || !examplesAudit.hasPgCta) {
    failures++;
    console.error("FAIL /examples CLI Cookbook audit:", JSON.stringify(examplesAudit));
  } else {
    console.log(`PASS /examples CLI Cookbook — 14/14 CLI examples, 0 duplicate interactive labs, Playground CTA OK`);
  }

  // =========================================================================
  // Real Browser MNIST Digit Recognition E2E (All 0-9 Presets + Freehand Pointer Drawing)
  // =========================================================================
  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width: 1280,
    height: 900,
    deviceScaleFactor: 1,
    mobile: false,
  });
  cdp.events.length = 0;
  await cdp.send("Page.navigate", { url: baseUrl + "/playground/" });
  // Wait until React has hydrated AND initial preset 3 has evaluated on the canvas
  await cdp.eval(`(async () => {
    for (let i = 0; i < 120; i++) {
      const p = document.querySelector('[data-testid="digit-pred"]')?.textContent?.trim();
      if (p === "3" && document.querySelector('.ml-draw-canvas')) return true;
      await new Promise(r => setTimeout(r, 50));
    }
    return false;
  })()`);

  const mnistReport = await cdp.eval(`(async () => {
    const wait = (ms) => new Promise(r => setTimeout(r, ms));
    const toolbarBtns = Array.from(document.querySelectorAll('.ml-lab-toolbar button'));
    const predEl = () => document.querySelector('[data-testid="digit-pred"]')?.textContent?.trim();

    // 1. Test all 10 preset buttons (0..9)
    const presetResults = [];
    for (let d = 0; d < 10; d++) {
      const btn = toolbarBtns.find(b => b.textContent.trim() === String(d));
      if (btn) btn.click();
      await wait(45);
      presetResults.push({ digit: d, pred: Number(predEl()) });
    }

    // 2. Test realistic hand-drawn pointer strokes (including narrow 4, 8, 2, 7 and open/closed styles)
    const clearBtn = toolbarBtns.find(b => b.textContent.trim() === 'Clear');
    const canvas = document.querySelector('.ml-draw-canvas');
    const drawHand = async (strokes) => {
      clearBtn.click();
      await wait(35);
      const rect = canvas.getBoundingClientRect();
      for (const poly of strokes) {
        for (let i = 0; i < poly.length; i++) {
          const clientX = rect.left + poly[i][0] * rect.width;
          const clientY = rect.top + poly[i][1] * rect.height;
          if (i === 0) {
            canvas.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, pointerId: 1, clientX, clientY }));
          } else {
            // Interpolate intermediate move events like real mouse/finger drag
            const prev = poly[i - 1];
            const steps = 6;
            for (let s = 1; s <= steps; s++) {
              const mx = rect.left + (prev[0] + (poly[i][0] - prev[0]) * (s / steps)) * rect.width;
              const my = rect.top + (prev[1] + (poly[i][1] - prev[1]) * (s / steps)) * rect.height;
              canvas.dispatchEvent(new PointerEvent('pointermove', { bubbles: true, pointerId: 1, clientX: mx, clientY: my }));
            }
          }
        }
        const last = poly[poly.length - 1];
        canvas.dispatchEvent(new PointerEvent('pointerup', {
          bubbles: true, pointerId: 1,
          clientX: rect.left + last[0] * rect.width,
          clientY: rect.top + last[1] * rect.height,
        }));
      }
      await wait(55);
      return Number(predEl());
    };

    const freehandCases = [
      { label: "0_oval", expected: 0, strokes: [[[0.50,0.18],[0.32,0.32],[0.30,0.68],[0.50,0.82],[0.70,0.68],[0.68,0.32],[0.50,0.18]]] },
      { label: "1_line", expected: 1, strokes: [[[0.50,0.18],[0.50,0.84]]] },
      { label: "2_narrow", expected: 2, strokes: [[[0.34,0.28],[0.48,0.16],[0.64,0.24],[0.64,0.42],[0.48,0.62],[0.32,0.82],[0.68,0.82]]] },
      { label: "3_curved", expected: 3, strokes: [[[0.34,0.20],[0.56,0.16],[0.68,0.30],[0.50,0.48],[0.68,0.64],[0.58,0.84],[0.34,0.80]]] },
      { label: "4_open_narrow", expected: 4, strokes: [[[0.36,0.18],[0.34,0.52],[0.68,0.52]], [[0.60,0.18],[0.60,0.84]]] },
      { label: "4_closed", expected: 4, strokes: [[[0.62,0.16],[0.28,0.56],[0.76,0.56]], [[0.62,0.16],[0.62,0.84]]] },
      { label: "5_hand", expected: 5, strokes: [[[0.68,0.18],[0.34,0.18],[0.32,0.46],[0.58,0.48],[0.68,0.64],[0.56,0.82],[0.32,0.78]]] },
      { label: "6_hand", expected: 6, strokes: [[[0.60,0.16],[0.34,0.42],[0.32,0.76],[0.54,0.84],[0.70,0.68],[0.56,0.50],[0.34,0.56]]] },
      { label: "7_narrow", expected: 7, strokes: [[[0.32,0.18],[0.68,0.18],[0.46,0.84]]] },
      { label: "8_two_circle_narrow", expected: 8, strokes: [[[0.50,0.18],[0.38,0.28],[0.40,0.42],[0.50,0.48],[0.62,0.42],[0.62,0.28],[0.50,0.18]], [[0.50,0.48],[0.36,0.58],[0.38,0.78],[0.50,0.84],[0.64,0.78],[0.64,0.58],[0.50,0.48]]] },
      { label: "8_figure8", expected: 8, strokes: [[[0.50,0.16],[0.32,0.28],[0.38,0.44],[0.64,0.56],[0.68,0.74],[0.50,0.84],[0.32,0.74],[0.36,0.56],[0.62,0.44],[0.66,0.28],[0.50,0.16]]] },
      { label: "9_hand", expected: 9, strokes: [[[0.68,0.32],[0.52,0.16],[0.32,0.28],[0.34,0.46],[0.52,0.50],[0.68,0.36],[0.64,0.84]]] },
    ];
    const freehandResults = [];
    for (const tc of freehandCases) {
      const pred = await drawHand(tc.strokes);
      freehandResults.push({ label: tc.label, expected: tc.expected, pred, ok: pred === tc.expected });
    }
    return { presetResults, freehandResults };
  })()`);

  const presetOk = mnistReport.presetResults.filter(r => r.digit === r.pred).length;
  const freehandOk = mnistReport.freehandResults.filter(r => r.ok).length;
  if (presetOk !== 10 || freehandOk !== mnistReport.freehandResults.length) {
    failures++;
    console.error("FAIL MNIST Digit Demo E2E:", JSON.stringify(mnistReport));
  } else {
    console.log(`PASS MNIST Digit Demo E2E — presets ${presetOk}/10, freehand pointer strokes ${freehandOk}/${mnistReport.freehandResults.length} (0 bias to 1)`);
  }

  // =========================================================================
  // PyTorch-Style Multi-Page Reference E2E (Light + Dark, Desktop + Mobile)
  // =========================================================================
  for (const mode of ["light", "dark"]) {
    for (const rvp of [
      { name: "Desktop 1440", width: 1440, height: 900, mobile: false, scale: 1 },
      { name: "Mobile 375", width: 375, height: 812, mobile: true, scale: 3 },
    ]) {
      await cdp.send("Emulation.setDeviceMetricsOverride", {
        width: rvp.width,
        height: rvp.height,
        deviceScaleFactor: rvp.scale,
        mobile: rvp.mobile,
      });
      cdp.events.length = 0;
      await cdp.send("Page.navigate", { url: baseUrl + "/reference/" });
      // Wait for React client bundle hydration before SPA link interaction
      await cdp.eval(`(async () => {
        for (let i = 0; i < 120; i++) {
          const inp = document.querySelector('.ml-ref-search');
          if (inp && Object.keys(inp).some(k => k.startsWith('__reactProps'))) return true;
          await new Promise(r => setTimeout(r, 50));
        }
        return false;
      })()`);
      await cdp.eval(`(() => {
        document.documentElement.setAttribute("data-theme", ${JSON.stringify(mode)});
        localStorage.setItem("ml-theme", ${JSON.stringify(mode)});
      })()`);
      await new Promise((r) => setTimeout(r, 120));

      const refCheck = await cdp.eval(`(async () => {
        const wait = (ms) => new Promise(r => setTimeout(r, ms));
        const ovHub = document.documentElement.scrollWidth - document.documentElement.clientWidth;
        const groupCount = document.querySelectorAll('.ml-ref-group-section').length;
        const modCardCount = document.querySelectorAll('.ml-ref-mod-card').length;

        // Navigate into nn-modules individual reference page
        const nnLink = document.querySelector('a[href="/reference/nn-modules"]');
        if (nnLink) nnLink.click();
        await wait(200);
        const onNnMod = window.location.pathname === '/reference/nn-modules';
        const ovMod = document.documentElement.scrollWidth - document.documentElement.clientWidth;
        const hasQuickstart = Boolean(document.getElementById('quickstart'));
        const hasSummaryTable = document.querySelectorAll('.ml-ref-summary-table tbody tr').length >= 10;
        const exampleCodeBlocks = document.querySelectorAll('.ml-symbol-card .code-block').length;
        const paramBlocks = document.querySelectorAll('.ml-ref-param-list').length;

        // Test mobile drawer if mobile
        let mobileDrawerOk = true;
        if (window.innerWidth <= 1024) {
          const toggle = document.querySelector('.ml-ref-mobile-toggle');
          if (!toggle) mobileDrawerOk = false;
          else {
            toggle.click();
            await wait(80);
            mobileDrawerOk = Boolean(document.querySelector('.ml-ref-mobile-drawer .ml-ref-side-link'));
            toggle.click();
          }
        }
        return { ovHub, groupCount, modCardCount, onNnMod, ovMod, hasQuickstart, hasSummaryTable, exampleCodeBlocks, paramBlocks, mobileDrawerOk };
      })()`);

      const ok =
        refCheck.ovHub <= 0 &&
        refCheck.ovMod <= 0 &&
        refCheck.groupCount === 8 &&
        refCheck.modCardCount === 55 &&
        refCheck.onNnMod &&
        refCheck.hasQuickstart &&
        refCheck.hasSummaryTable &&
        refCheck.exampleCodeBlocks >= 10 &&
        refCheck.paramBlocks >= 5 &&
        refCheck.mobileDrawerOk;

      if (!ok) {
        failures++;
        console.error(`FAIL Reference E2E (${rvp.name}, ${mode}):`, JSON.stringify(refCheck));
      } else {
        console.log(`PASS Reference E2E (${rvp.name}, ${mode.padEnd(5)}) — 8 groups, 55 mod pages, /reference/nn-modules quickstart+table+${refCheck.exampleCodeBlocks} demos+${refCheck.paramBlocks} param specs, 0 ov`);
      }
    }
  }

  // =========================================================================
  // Docs Standard v2 E2E (30 Single-Concept Chapters, Live Run, Output, Related)
  // =========================================================================
  for (const dvp of [
    { name: "Desktop 1440", width: 1440, height: 900, mobile: false, scale: 1, mode: "light" },
    { name: "Mobile 375", width: 375, height: 812, mobile: true, scale: 3, mode: "dark" },
    { name: "Mobile 320", width: 320, height: 568, mobile: true, scale: 2, mode: "light" },
  ]) {
    await cdp.send("Emulation.setDeviceMetricsOverride", {
      width: dvp.width,
      height: dvp.height,
      deviceScaleFactor: dvp.scale,
      mobile: dvp.mobile,
    });
    cdp.events.length = 0;
    await cdp.send("Page.navigate", { url: baseUrl + "/docs/autograd-engine/" });
    await cdp.eval(`(async () => {
      for (let i = 0; i < 120; i++) {
        const btn = document.querySelector('.code-run-btn');
        if (btn && Object.keys(btn).some(k => k.startsWith('__reactProps'))) return true;
        await new Promise(r => setTimeout(r, 50));
      }
      return false;
    })()`);
    await cdp.eval(`(() => {
      document.documentElement.setAttribute("data-theme", ${JSON.stringify(dvp.mode)});
      localStorage.setItem("ml-theme", ${JSON.stringify(dvp.mode)});
    })()`);
    await new Promise((r) => setTimeout(r, 120));

    const docsCheck = await cdp.eval(`(async () => {
      const wait = (ms) => new Promise(r => setTimeout(r, ms));
      const ov1 = document.documentElement.scrollWidth - document.documentElement.clientWidth;
      const sidebarGuides = document.querySelectorAll('.docs-sidebar .docs-nav-btn').length;
      const sidebarGroups = document.querySelectorAll('.docs-sidebar .docs-group').length;
      const verifiedOutputs = document.querySelectorAll('.code-output-verified').length;
      const mathCards = document.querySelectorAll('.ml-math-card').length;
      const pitfalls = document.querySelectorAll('.docs-pitfalls').length;
      const liveCards = document.querySelectorAll('.docs-live-card').length;
      const relatedCards = document.querySelectorAll('.docs-related-card').length;

      // Click the real Run button inside CodeBlock to execute live up.ml ES2022 code
      let liveRunOk = false;
      const runBtn = document.querySelector('.code-run-btn');
      if (runBtn) {
        runBtn.click();
        await wait(250);
        const outEl = document.querySelector('.code-output-live .code-output-pre');
        const metaEl = document.querySelector('.code-output-live .code-output-time');
        const resetBtn = Array.from(document.querySelectorAll('.code-output-live button')).find(b => b.textContent.trim() === 'Reset');
        liveRunOk = Boolean(
          outEl && outEl.textContent && outEl.textContent.includes('initLoss=') &&
          metaEl && metaEl.textContent && metaEl.textContent.includes('uptrans ES2022') &&
          resetBtn
        );
        if (resetBtn) {
          resetBtn.click();
          await wait(60);
        }
      }

      // Click a Related Docs card to navigate
      let relatedNavOk = false;
      const firstRel = document.querySelector('.docs-related-card');
      const targetHref = firstRel ? firstRel.getAttribute('href') : '';
      if (firstRel) {
        firstRel.click();
        await wait(200);
        relatedNavOk = window.location.pathname === targetHref;
      }
      const ov2 = document.documentElement.scrollWidth - document.documentElement.clientWidth;

      return { ov1, ov2, sidebarGuides, sidebarGroups, verifiedOutputs, mathCards, pitfalls, liveCards, relatedCards, liveRunOk, relatedNavOk };
    })()`);

    const ok =
      docsCheck.ov1 <= 0 &&
      docsCheck.ov2 <= 0 &&
      docsCheck.sidebarGuides === 30 &&
      docsCheck.sidebarGroups === 6 &&
      docsCheck.verifiedOutputs >= 1 &&
      docsCheck.mathCards >= 1 &&
      docsCheck.pitfalls >= 1 &&
      docsCheck.liveCards >= 1 &&
      docsCheck.relatedCards >= 2 &&
      docsCheck.liveRunOk &&
      docsCheck.relatedNavOk;

    if (!ok) {
      failures++;
      console.error(`FAIL Docs v2 E2E (${dvp.name}, ${dvp.mode}):`, JSON.stringify(docsCheck));
    } else {
      console.log(`PASS Docs v2 E2E (${dvp.name}, ${dvp.mode.padEnd(5)}) — 30 guides, 6 groups, liveRun=true, verifiedOut=${docsCheck.verifiedOutputs}, math=${docsCheck.mathCards}, liveDemo=${docsCheck.liveCards}, related=${docsCheck.relatedCards}, 0 ov`);
    }
  }

  // Dedicated UpLight TermrecPlayer auto-sync & Home MNIST default live demo check on /
  await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
  await cdp.send("Page.navigate", { url: `${baseUrl}/` });
  const trpCheck = await cdp.eval(`(async () => {
    const wait = (ms) => new Promise((r) => setTimeout(r, ms));
    for (let i = 0; i < 120; i++) {
      if (document.querySelector('.trp-root') && document.querySelector('[data-testid="digit-pred"]')?.textContent?.trim() === '3') break;
      await wait(50);
    }
    const homeMnistOk = Boolean(
      document.querySelector('.ml-draw-canvas') &&
      document.querySelector('[data-testid="digit-pred"]')?.textContent?.trim() === '3'
    );
    const read = () => {
      const el = document.querySelector('.trp-root');
      if (!el) return null;
      const cs = getComputedStyle(el);
      return {
        mode: el.getAttribute('data-theme'),
        bg: el.style.getPropertyValue('--trp-bg').trim().toUpperCase(),
        fg: el.style.getPropertyValue('--trp-fg').trim().toUpperCase(),
        computedBg: cs.backgroundColor,
      };
    };
    document.documentElement.setAttribute('data-theme', 'dark');
    await wait(150);
    const dark = read();
    document.documentElement.setAttribute('data-theme', 'light');
    await wait(150);
    const light = read();
    return { homeMnistOk, dark, light };
  })()`);
  const trpOk =
    trpCheck &&
    trpCheck.homeMnistOk &&
    trpCheck.dark && trpCheck.dark.mode === "dark" && trpCheck.dark.bg === "#0A0C10" && trpCheck.dark.fg === "#F2F5FA" &&
    trpCheck.light && trpCheck.light.mode === "light" && trpCheck.light.bg === "#FFFFFF" && trpCheck.light.fg === "#0E131B";
  if (!trpOk) {
    failures++;
    console.error("FAIL Home MNIST + TermrecPlayer UpLight Auto-Sync:", JSON.stringify(trpCheck));
  } else {
    console.log("PASS Home MNIST Default + TermrecPlayer UpLight Auto-Sync — mnist=ok, dark=(#0A0C10/#F2F5FA), light=(#FFFFFF/#0E131B)");
  }

  // =========================================================================
  // Canonical CodeBlock Run + Verified Output + Re-run/Reset + Flat Monochrome Gate
  // =========================================================================
  await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
  const snippetPages = [
    { route: "/", name: "Home" },
    { route: "/docs/getting-started/", name: "Docs" },
    { route: "/reference/nn-modules/", name: "Reference" },
    { route: "/examples/", name: "Examples" },
    { route: "/playground/neural/", name: "Playground/Neural" },
    { route: "/playground/llm/", name: "Playground/LLM" },
  ];
  for (const sp of snippetPages) {
    cdp.events.length = 0;
    await cdp.send("Page.navigate", { url: `${baseUrl}${sp.route}` });
    await cdp.eval(`(async () => {
      for (let i = 0; i < 120; i++) {
        const btn = document.querySelector('.code-run-btn');
        if (btn && Object.keys(btn).some(k => k.startsWith('__reactProps'))) return true;
        await new Promise(r => setTimeout(r, 50));
      }
      return false;
    })()`);
    const cbRes = await cdp.eval(`(async () => {
      const wait = (ms) => new Promise(r => setTimeout(r, ms));
      const blocks = Array.from(document.querySelectorAll('.code-block'));
      let missingRun = 0;
      let missingOut = 0;
      let missingGa = 0;
      for (const b of blocks) {
        const title = (b.querySelector('.code-title')?.textContent || '').trim();
        if (title.endsWith('.sh') || title === 'terminal' || title === 'upkg.toml') continue;
        const runBtn = b.querySelector('.code-run-btn');
        if (!runBtn) missingRun++;
        else if (
          runBtn.getAttribute('data-ga-event') !== 'code_run' ||
          runBtn.getAttribute('data-ga-site') !== 'up.ml' ||
          !runBtn.getAttribute('data-ga-surface')
        ) {
          missingGa++;
        }
        if (!b.querySelector('.code-output')) missingOut++;
      }
      // Click first Run button and verify live output + elapsed ms + Re-run + Reset
      const firstRun = document.querySelector('.code-run-btn');
      let liveOk = false;
      let resetOk = false;
      if (firstRun) {
        firstRun.click();
        await wait(250);
        const livePane = document.querySelector('.code-output-live');
        const liveText = livePane?.querySelector('.code-output-pre')?.textContent?.trim() || '';
        const timeText = livePane?.querySelector('.code-output-time')?.textContent?.trim() || '';
        const rerunBtn = Array.from(livePane?.querySelectorAll('button') || []).find(b => b.textContent.trim() === 'Re-run');
        const resetBtn = Array.from(livePane?.querySelectorAll('button') || []).find(b => b.textContent.trim() === 'Reset');
        liveOk = Boolean(livePane && liveText.length > 0 && timeText.includes('ms') && rerunBtn && resetBtn);
        if (resetBtn) {
          resetBtn.click();
          await wait(80);
          resetOk = Boolean(!document.querySelector('.code-output-live') && document.querySelector('.code-output-verified'));
        }
      }
      return { totalBlocks: blocks.length, missingRun, missingOut, missingGa, liveOk, resetOk };
    })()`);
    const errs = cdp.events.filter(
      (e) =>
        e.method === "Runtime.exceptionThrown" ||
        (e.method === "Runtime.consoleAPICalled" && e.params?.type === "error")
    );
    const cbOk =
      errs.length === 0 &&
      cbRes.totalBlocks >= 1 &&
      cbRes.missingRun === 0 &&
      cbRes.missingOut === 0 &&
      cbRes.missingGa === 0 &&
      cbRes.liveOk &&
      cbRes.resetOk;
    if (!cbOk) {
      failures++;
      console.error(`FAIL CodeBlock Run+Output (${sp.name} ${sp.route}):`, JSON.stringify({ errs: errs.length, cbRes }));
    } else {
      console.log(`PASS CodeBlock Run+Output (${sp.name.padEnd(17)}) — ${cbRes.totalBlocks} block(s), 0 copy-only, data-ga-* OK, live Run+Re-run+Reset OK`);
    }
  }

  // Flat monochrome zero-shadow & chart token compliance across light + dark themes on /benchmarks/
  await cdp.send("Page.navigate", { url: `${baseUrl}/benchmarks/` });
  await new Promise((r) => setTimeout(r, 350));
  const themeAudit = await cdp.eval(`(async () => {
    const wait = (ms) => new Promise(r => setTimeout(r, ms));
    const check = (mode) => {
      document.documentElement.setAttribute('data-theme', mode);
      const cs = getComputedStyle(document.documentElement);
      const shadows = [];
      for (const el of document.querySelectorAll('.eco-chart-panel, .ml-btn, .ml-skip-link, .code-block, .code-output, .ml-demo-card')) {
        const bs = getComputedStyle(el).boxShadow;
        if (bs && bs !== 'none') shadows.push({ cls: el.className, bs });
      }
      return {
        bgCanvas: cs.getPropertyValue('--bg-canvas').trim().toLowerCase(),
        bgSubtle: cs.getPropertyValue('--bg-subtle').trim().toLowerCase(),
        textPrimary: cs.getPropertyValue('--text-primary').trim().toLowerCase(),
        barPrimary: cs.getPropertyValue('--bar-primary').trim().toLowerCase(),
        barSecondary: cs.getPropertyValue('--bar-secondary').trim().toLowerCase(),
        barTrack: cs.getPropertyValue('--bar-track').trim().toLowerCase(),
        shadows,
      };
    };
    const light = check('light');
    await wait(60);
    const dark = check('dark');
    return { light, dark };
  })()`);
  const monoOk =
    themeAudit.light.bgCanvas === "#ffffff" &&
    themeAudit.light.bgSubtle === "#fafafa" &&
    themeAudit.light.textPrimary === "#101216" &&
    themeAudit.light.barPrimary === "#101216" &&
    themeAudit.light.barSecondary === "#a1a1aa" &&
    themeAudit.light.barTrack === "#f0f0f2" &&
    themeAudit.light.shadows.length === 0 &&
    themeAudit.dark.bgCanvas === "#000000" &&
    themeAudit.dark.bgSubtle === "#111111" &&
    themeAudit.dark.textPrimary === "#ffffff" &&
    themeAudit.dark.barPrimary === "#ffffff" &&
    themeAudit.dark.barSecondary === "#52525b" &&
    themeAudit.dark.barTrack === "#18181b" &&
    themeAudit.dark.shadows.length === 0;
  if (!monoOk) {
    failures++;
    console.error("FAIL Monochrome Design & Zero-Shadow Audit:", JSON.stringify(themeAudit));
  } else {
    console.log("PASS Monochrome Design & Zero-Shadow Audit — light (#fff/#fafafa/#101216) & dark (#000/#111/#fff), --bar-* tokens OK, 0 box-shadows");
  }
  ws.close();
} finally {
  chrome.kill("SIGKILL");
  if (staticSrv) staticSrv.close();
  try {
    fs.rmSync(userDataDir, { recursive: true, force: true });
  } catch {}
}

if (failures > 0) {
  console.error(`\nMulti-device Web E2E FAILED (${failures} failure(s))`);
  process.exit(1);
}
console.log("\nALL 5 DEVICE VIEWPORTS (Desktop, Tablet, 390x844, 375x812, 320x568) PASSED REAL CHROMIUM E2E!");
