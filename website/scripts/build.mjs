import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

const rootDir = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
const distDir = path.join(rootDir, "dist");
const ssrDir = path.join(rootDir, ".ssr");
const cacheDir = path.join(rootDir, ".cache");
const SITE_URL = "https://ml.uplang.dev";

function isExecutable(p) {
  try { fs.accessSync(p, fs.constants.X_OK); return true; } catch { return false; }
}

async function resolveBundler() {
  for (const c of [process.env.UPTRANS_BIN, process.env.UPX_BIN, path.join(os.homedir(), ".local/bin/uptrans"), path.join(cacheDir, "uptrans"), "/usr/local/bin/uptrans"].filter(Boolean)) {
    if (isExecutable(c)) return c;
  }
  fs.mkdirSync(cacheDir, { recursive: true });
  const target = path.join(cacheDir, "uptrans");
  const resp = await fetch("https://github.com/KennethanCeyer/uptrans/releases/download/v0.1.0/uptrans-linux-x86_64", { redirect: "follow" });
  if (!resp.ok) throw new Error("Failed to download uptrans: " + resp.status);
  fs.writeFileSync(target, Buffer.from(await resp.arrayBuffer()), { mode: 0o755 });
  fs.chmodSync(target, 0o755);
  return target;
}

async function main() {
  const bin = await resolveBundler();
  fs.rmSync(distDir, { recursive: true, force: true });
  fs.rmSync(ssrDir, { recursive: true, force: true });
  execFileSync(bin, ["web", "bundle", "src/main.upx", "-o", "dist", "--minify", "--sourcemap", "--html", "index.html", "--public-dir", "public", "--no-check"], { cwd: rootDir, stdio: "inherit" });
  execFileSync(bin, ["emit-js", "src", "-o", ".ssr", "--no-check"], { cwd: rootDir, stdio: "inherit" });
  const ssrMod = await import(pathToFileURL(path.join(ssrDir, "ssr.js")).href);
  const rendered = ssrMod.renderRoute("/");
  let html = fs.readFileSync(path.join(distDir, "index.html"), "utf8");
  html = html.replace("<!--SSR_OUTLET-->", rendered);
  // Make asset links relative so the exact same dist/ works on both GitHub Pages (/up.ml/) and custom subdomain (ml.uplang.dev)!
  html = html.replaceAll('href="/assets/', 'href="./assets/').replaceAll('src="/assets/', 'src="./assets/');
  fs.writeFileSync(path.join(distDir, "index.html"), html, "utf8");
  const today = new Date().toISOString().slice(0, 10);
  fs.writeFileSync(path.join(distDir, "sitemap.xml"), `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n  <url><loc>${SITE_URL}/</loc><lastmod>${today}</lastmod><priority>1.0</priority></url>\n</urlset>\n`, "utf8");
  console.log("[build] built ml.uplang.dev into dist/");
}

main().catch((e) => { console.error(e); process.exit(1); });
