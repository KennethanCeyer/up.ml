#!/usr/bin/env node
// Canonical brand asset generator for up.ml.
// Uses the authoritative sculptural up wing emblem across README logos (Light/Dark),
// Website Header BrandMark.upx, favicon.svg, apple-touch-icon.png (180x180), and og-image.png (1200x630).

import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const CANONICAL_WING_PATH =
  "M80.00 110.20 C75.77 108.92 72.14 105.84 69.50 102.33 C69.22 96.58 74.02 91.11 73.79 85.28 C73.58 79.96 70.34 75.10 69.89 69.71 C68.95 72.60 69.64 76.32 70.03 79.40 C50.80 77.66 32.51 68.21 19.53 53.98 C6.89 40.11 -0.33 20.56 2.75 1.82 C7.57 12.27 15.21 21.27 24.47 28.16 C31.84 33.65 41.47 35.33 48.14 41.60 C54.73 47.78 61.34 56.27 71.12 56.25 C75.00 51.69 75.21 43.36 83.89 41.99 C86.36 41.60 90.04 40.38 90.20 44.08 C88.11 43.00 86.67 45.97 85.96 47.56 C84.59 50.59 87.68 56.95 88.88 56.25 C98.66 56.27 105.27 47.78 111.86 41.60 C118.53 35.33 128.16 33.65 135.53 28.16 C144.79 21.27 152.43 12.27 157.25 1.82 C160.33 20.56 153.11 40.11 140.47 53.98 C127.49 68.21 109.20 77.66 89.97 79.40 C90.36 76.32 91.05 72.60 90.11 69.71 C89.66 75.10 86.42 79.96 86.21 85.28 C85.98 91.11 90.78 96.58 90.50 102.33 C87.86 105.84 84.23 108.92 80.00 110.20 Z";

function buildReadmeLogoSvg(fillHex) {
  return [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 112" fill="none" role="img" aria-label="up.ml logo">`,
    `  <path fill="${fillHex}" d="${CANONICAL_WING_PATH}"/>`,
    `</svg>`,
    "",
  ].join("\n");
}

function buildFaviconSvg() {
  return [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 160" fill="none">`,
    `  <style>`,
    `    .bg { fill: #101216; }`,
    `    .mark { fill: #ffffff; }`,
    `    @media (prefers-color-scheme: dark) {`,
    `      .bg { fill: #000000; }`,
    `      .mark { fill: #ffffff; }`,
    `    }`,
    `  </style>`,
    `  <rect class="bg" width="160" height="160" rx="34"/>`,
    `  <g transform="translate(14 34) scale(0.825)">`,
    `    <path class="mark" d="${CANONICAL_WING_PATH}"/>`,
    `  </g>`,
    `</svg>`,
    "",
  ].join("\n");
}

function buildBrandMarkUpx() {
  return [
    `// Canonical sculptural up wing emblem shared across the up ecosystem.`,
    `export func BrandMark({ size = 20 }) {`,
    `  const w = Math.round(size * 1.4);`,
    `  return (`,
    `    <svg`,
    `      width={w}`,
    `      height={size}`,
    `      viewBox="0 0 160 112"`,
    `      fill="none"`,
    `      xmlns="http://www.w3.org/2000/svg"`,
    `      aria-hidden="true"`,
    `      style={{ display: "block", flexShrink: 0 }}`,
    `    >`,
    `      <path fill="currentColor" d="${CANONICAL_WING_PATH}" />`,
    `    </svg>`,
    `  );`,
    `}`,
    "",
  ].join("\n");
}

function buildAppleTouchHtml() {
  return `<!doctype html><html><body style="margin:0;background:#101216;width:180px;height:180px;display:flex;align-items:center;justify-content:center;">
  <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 112" width="132" height="92" fill="none">
    <path fill="#ffffff" d="${CANONICAL_WING_PATH}"/>
  </svg>
</body></html>`;
}

function embedGilroyFaces() {
  const dir = path.join(ROOT, "website", "public", "fonts");
  const files = [
    ["400", "Gilroy-Regular.woff"],
    ["500 600", "Gilroy-Medium.woff"],
    ["700 800", "Gilroy-Bold.woff"],
  ];
  return files.map(([w, fn]) => {
    const fp = path.join(dir, fn);
    if (!fs.existsSync(fp)) return "";
    const b64 = fs.readFileSync(fp).toString("base64");
    return `@font-face { font-family: 'Gilroy'; font-weight: ${w}; font-style: normal; src: url('data:font/woff;base64,${b64}') format('woff'); }`;
  }).filter(Boolean).join("\n  ");
}

function buildOgImageHtml() {
  return `<!doctype html><html><head><meta charset="utf-8" />
<style>
  ${embedGilroyFaces()}
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    width: 1200px; height: 630px; background: #000000; color: #ffffff;
    font-family: 'Gilroy', -apple-system, BlinkMacSystemFont, sans-serif;
    display: flex; flex-direction: column; justify-content: space-between;
    padding: 72px 84px;
  }
  .top {
    display: flex; justify-content: space-between; align-items: center;
    font-family: 'Roboto Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    color: #8c8c8c; font-size: 18px; letter-spacing: 0.08em;
  }
  .center { display: flex; align-items: center; gap: 52px; }
  .wordmark { font-size: 92px; font-weight: 700; letter-spacing: -0.04em; line-height: 1; color: #ffffff; }
  .tagline { margin-top: 22px; font-size: 27px; font-weight: 400; color: #a1a1aa; line-height: 1.45; max-width: 740px; }
  .bottom {
    display: flex; justify-content: space-between; align-items: center;
    padding-top: 28px; border-top: 1px solid #262626;
    font-family: 'Roboto Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 18px; color: #8c8c8c;
  }
  .pill { border: 1px solid #333333; border-radius: 8px; padding: 8px 18px; color: #ffffff; font-size: 17px; }
</style></head><body>
  <div class="top">
    <span>UP ECOSYSTEM</span>
    <span>ml.uplang.dev</span>
  </div>
  <div class="center">
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 112" width="184" height="129" fill="none" style="flex-shrink:0;">
      <path fill="#ffffff" d="${CANONICAL_WING_PATH}"/>
    </svg>
    <div>
      <div class="wordmark">up.ml</div>
      <div class="tagline">Native autograd, model graphs, checkpointing, LLM inference, and edge serving compiled with LLVM 18.</div>
    </div>
  </div>
  <div class="bottom">
    <span>Autograd / .upgraph + ONNX / Llama, Qwen, Gemma / Edge Serving</span>
    <span class="pill">up pkg add up.ml</span>
  </div>
</body></html>`;
}

async function renderPngs() {
  const { execFileSync } = await import("node:child_process");
  const os = await import("node:os");
  const executablePath = [
    "/var/lib/agy-daemon/.cache/ms-playwright/chromium-1259/chrome-linux64/chrome",
    "/var/lib/agy-daemon/.cache/ms-playwright/chromium-1259/chrome-linux/chrome",
    "/usr/bin/chromium",
    "/usr/bin/google-chrome",
  ].find((p) => fs.existsSync(p));
  if (!executablePath) {
    throw new Error("No headless Chromium binary found to render apple-touch-icon.png and og-image.png");
  }
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "upml-brand-"));
  try {
    const iconHtml = path.join(tmpDir, "apple-touch-icon.html");
    const ogHtml = path.join(tmpDir, "og-image.html");
    fs.writeFileSync(iconHtml, buildAppleTouchHtml(), "utf8");
    fs.writeFileSync(ogHtml, buildOgImageHtml(), "utf8");

    execFileSync(executablePath, [
      "--headless=new",
      "--no-sandbox",
      "--disable-gpu",
      "--hide-scrollbars",
      "--window-size=180,180",
      `--screenshot=${path.join(ROOT, "website/public/apple-touch-icon.png")}`,
      `file://${iconHtml}`,
    ], { stdio: "pipe" });

    execFileSync(executablePath, [
      "--headless=new",
      "--no-sandbox",
      "--disable-gpu",
      "--hide-scrollbars",
      "--window-size=1200,630",
      `--screenshot=${path.join(ROOT, "website/public/og-image.png")}`,
      `file://${ogHtml}`,
    ], { stdio: "pipe" });
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

async function main() {
  fs.mkdirSync(path.join(ROOT, "docs/assets"), { recursive: true });
  fs.mkdirSync(path.join(ROOT, "website/public"), { recursive: true });
  fs.mkdirSync(path.join(ROOT, "website/src/components"), { recursive: true });

  fs.writeFileSync(path.join(ROOT, "docs/assets/logo_dark.svg"), buildReadmeLogoSvg("#ffffff"), "utf8");
  fs.writeFileSync(path.join(ROOT, "docs/assets/logo_light.svg"), buildReadmeLogoSvg("#101216"), "utf8");
  fs.writeFileSync(path.join(ROOT, "website/public/favicon.svg"), buildFaviconSvg(), "utf8");
  fs.writeFileSync(path.join(ROOT, "website/src/components/BrandMark.upx"), buildBrandMarkUpx(), "utf8");

  await renderPngs();
  console.log("[brand] generated canonical wing logo_dark.svg, logo_light.svg, favicon.svg, apple-touch-icon.png, og-image.png, and BrandMark.upx");
}

main().catch((e) => {
  console.error("[brand] fatal:", e);
  process.exit(1);
});
