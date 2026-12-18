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
    "/reference/",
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
      await new Promise((r) => setTimeout(r, 420));
      await cdp.eval(`Promise.all(Array.from(document.images).map(img => img.complete ? Promise.resolve() : new Promise(r => { img.onload = r; img.onerror = r; setTimeout(r, 1200); })))`);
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

  for (const vp of viewports) {
    cdp.events.length = 0;
    await cdp.send("Emulation.setDeviceMetricsOverride", {
      width: vp.width,
      height: vp.height,
      deviceScaleFactor: vp.scale,
      mobile: vp.mobile,
    });
    const t0 = Date.now();
    await cdp.send("Page.navigate", { url: baseUrl + "/demos" });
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
        tabResults.push({ label, ov: docSw - docCw, hasNaN, hasUndefined, hasEntityLeak, clipped: clipped.length });
      }

      // Interactive test 1: CNN 8x8 pixel click + sliders + progressbar + Stop/Reset + aria-live
      tabs[1].click();
      await wait(90);
      const cnnBefore = document.querySelector('.ml-demo-card')?.innerText || '';
      const px = document.querySelectorAll('.ml-pixel-cell');
      if (px.length === 64) { px[0].click(); px[1].click(); px[2].click(); }
      await wait(90);
      const cnnAfter = document.querySelector('.ml-demo-card')?.innerText || '';
      const cnnChanged = px.length === 64 && cnnBefore !== cnnAfter;

      // Verify ParamSlider rendering, progress bars, Stop/Reset controls, skip-link, and aria-live
      const sliderCount = document.querySelectorAll('input[type="range"].ml-slider-input').length;
      const sliderValCount = document.querySelectorAll('output.ml-slider-val').length;
      const progressBarCount = document.querySelectorAll('[role="progressbar"]').length;
      const hasSkipLink = Boolean(document.querySelector('a.ml-skip-link[href="#main-content"]') && document.getElementById('main-content'));
      const liveEl = document.querySelector('[aria-live="polite"]');
      const hasAriaLive = Boolean(liveEl && liveEl.textContent.trim().length > 0);
      const hasStopBtn = Array.from(document.querySelectorAll('button')).some(b => b.textContent.trim() === 'Stop');
      const hasResetBtn = Array.from(document.querySelectorAll('button')).some(b => b.textContent.trim() === 'Reset');

      // Interactive test 2: LLM Resample
      tabs[3].click();
      await wait(90);
      const llmBefore = document.querySelector('.ml-demo-card')?.innerText || '';
      const btn = Array.from(document.querySelectorAll('button')).find(b => b.textContent.includes('Resample'));
      if (btn) btn.click();
      await wait(90);
      const llmAfter = document.querySelector('.ml-demo-card')?.innerText || '';
      const llmChanged = Boolean(btn) && llmBefore !== llmAfter;

      // Mobile ergonomics check: tab bar stays compact single-row scrollable on narrow viewports
      const tabBar = document.querySelector('[role="tablist"]');
      const tabBarHeight = tabBar ? Math.round(tabBar.getBoundingClientRect().height) : 0;

      return {
        hasWebDevice,
        tabCount: tabs.length,
        tabResults,
        cnnChanged,
        llmChanged,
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
      report.progressBarCount >= 3 &&
      report.hasSkipLink &&
      report.hasAriaLive &&
      report.hasStopBtn &&
      report.hasResetBtn;
    const vpOk =
      errs.length === 0 &&
      badHttp.length === 0 &&
      report.hasWebDevice &&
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
      console.log(`PASS ${vp.name.padEnd(24)} (${loadMs}ms) — 6/6 tabs (bar ${report.tabBarHeight}px), ${report.sliderCount} sliders, ${report.progressBarCount} progressbars, skip+live+stop+reset OK, 0 ov, 0 errs`);
    }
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
