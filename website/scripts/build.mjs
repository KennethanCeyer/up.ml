import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const distDir = path.join(rootDir, "dist");
const ssrDir = path.join(rootDir, ".ssr");
const cacheDir = path.join(rootDir, ".cache");
const SITE_URL = "https://ml.uplang.dev";
const UPTRANS_RELEASE_URL =
  process.env.UPTRANS_DOWNLOAD_URL ||
  `https://github.com/KennethanCeyer/uptrans/releases/download/v0.3.18/${uptransAssetName()}`;

function uptransAssetName() {
  if (process.platform === "win32") return "uptrans-windows-x86_64.exe";
  if (process.platform === "darwin") return process.arch === "arm64" ? "uptrans-darwin-aarch64" : "uptrans-darwin-x86_64";
  return process.arch === "arm64" ? "uptrans-linux-aarch64" : "uptrans-linux-x86_64";
}

function isExecutable(p) {
  try { fs.accessSync(p, process.platform === "win32" ? fs.constants.F_OK : fs.constants.X_OK); return true; } catch { return false; }
}

async function resolveBundler() {
  const isWin = process.platform === "win32";
  const binName = isWin ? "uptrans.exe" : "uptrans";
  const candidates = [
    process.env.UPTRANS_BIN,
    path.join(os.homedir(), ".local", "bin", binName),
    isWin && process.env.LOCALAPPDATA ? path.join(process.env.LOCALAPPDATA, "up", "bin", binName) : null,
    path.join(cacheDir, binName),
    isWin ? null : "/usr/local/bin/uptrans",
  ].filter(Boolean);
  for (const c of candidates) {
    if (isExecutable(c)) return c;
  }
  try {
    const found = execFileSync(isWin ? "where" : "which", [binName], { encoding: "utf8" }).split(/\r?\n/)[0].trim();
    if (found && isExecutable(found)) return found;
  } catch {}
  fs.mkdirSync(cacheDir, { recursive: true });
  const target = path.join(cacheDir, binName);
  const resp = await fetch(UPTRANS_RELEASE_URL, { redirect: "follow" });
  if (!resp.ok) throw new Error("Failed to download uptrans: " + resp.status);
  fs.writeFileSync(target, Buffer.from(await resp.arrayBuffer()), { mode: 0o755 });
  fs.chmodSync(target, 0o755);
  return target;
}

function escapeAttr(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll('"', "&quot;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function injectSeo(templateHtml, route, ssrHtml, meta) {
  const canonical = `${SITE_URL}${route === "/" ? "/" : route}`;
  const jsonLd = JSON.stringify({
    "@context": "https://schema.org",
    "@type": route === "/" ? "SoftwareApplication" : "TechArticle",
    name: meta.title,
    headline: meta.title,
    description: meta.description,
    url: canonical,
    inLanguage: "en",
    applicationCategory: "DeveloperApplication",
    operatingSystem: "Linux, macOS, Windows",
    license: "https://www.apache.org/licenses/LICENSE-2.0",
    codeRepository: "https://github.com/KennethanCeyer/up.ml",
  });

  let html = templateHtml;
  html = html.replace(/<title>[^<]*<\/title>/, `<title>${escapeAttr(meta.title)}</title>`);
  html = html.replace(
    /<meta name="description" content="[^"]*"\s*\/>/,
    `<meta name="description" content="${escapeAttr(meta.description)}" />`
  );
  html = html.replace(
    /<link rel="canonical" href="[^"]*"\s*\/>/,
    `<link rel="canonical" href="${escapeAttr(canonical)}" />`
  );
  html = html.replace(
    /<meta property="og:title" content="[^"]*"\s*\/>/,
    `<meta property="og:title" content="${escapeAttr(meta.title)}" />`
  );
  html = html.replace(
    /<meta property="og:description" content="[^"]*"\s*\/>/,
    `<meta property="og:description" content="${escapeAttr(meta.description)}" />`
  );
  html = html.replace(
    /<meta property="og:url" content="[^"]*"\s*\/>/,
    `<meta property="og:url" content="${escapeAttr(canonical)}" />`
  );
  html = html.replace(
    /<meta name="twitter:title" content="[^"]*"\s*\/>/,
    `<meta name="twitter:title" content="${escapeAttr(meta.title)}" />`
  );
  html = html.replace(
    /<meta name="twitter:description" content="[^"]*"\s*\/>/,
    `<meta name="twitter:description" content="${escapeAttr(meta.description)}" />`
  );
  html = html.replace(
    "<!--SEO_EXTRA-->",
    `<script type="application/ld+json">${jsonLd}</script>`
  );
  html = html.replace("<!--SSR_OUTLET-->", ssrHtml);
  return html;
}

async function main() {
  const bin = await resolveBundler();
  fs.rmSync(distDir, { recursive: true, force: true });
  fs.rmSync(ssrDir, { recursive: true, force: true });

  console.log(`[build] bundling client app with ${bin}`);
  execFileSync(
    bin,
    [
      "web",
      "bundle",
      "src/main.upx",
      "-o",
      "dist",
      "--minify",
      "--sourcemap",
      "--html",
      "index.html",
      "--public-dir",
      "public",
    ],
    { cwd: rootDir, stdio: "inherit" }
  );

  console.log("[build] emitting SSR modules via emit-js (up.ml src + website src)");
  execFileSync(bin, ["emit-js", "../src", "-o", ".ssr/src"], {
    cwd: rootDir,
    stdio: "inherit",
  });
  execFileSync(bin, ["emit-js", "src", "-o", ".ssr/website/src"], {
    cwd: rootDir,
    stdio: "inherit",
  });

  const ssrMod = await import(pathToFileURL(path.join(ssrDir, "website/src/ssr.js")).href);
  const routes = ssrMod.getPrerenderRoutes();
  const baseHtml = fs.readFileSync(path.join(distDir, "index.html"), "utf8");

  for (const r of routes) {
    const rendered = ssrMod.renderRoute(r.path);
    const fullHtml = injectSeo(baseHtml, r.path, rendered, r);
    const outFile =
      r.path === "/"
        ? path.join(distDir, "index.html")
        : path.join(distDir, r.path.replace(/^\/+/, ""), "index.html");
    fs.mkdirSync(path.dirname(outFile), { recursive: true });
    fs.writeFileSync(outFile, fullHtml, "utf8");
  }

  const today = new Date().toISOString().slice(0, 10);
  const sitemapUrls = routes
    .map((r) => {
      const loc = `${SITE_URL}${r.path === "/" ? "/" : r.path}`;
      const prio = r.path === "/" ? "1.0" : r.path.startsWith("/docs") ? "0.8" : "0.9";
      return `  <url>\n    <loc>${loc}</loc>\n    <lastmod>${today}</lastmod>\n    <priority>${prio}</priority>\n  </url>`;
    })
    .join("\n");
  fs.writeFileSync(
    path.join(distDir, "sitemap.xml"),
    `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${sitemapUrls}\n</urlset>\n`,
    "utf8"
  );

  // Verify bundled CSS contains zero unresolved @import directives
  const assetsDir = path.join(distDir, "assets");
  if (fs.existsSync(assetsDir)) {
    for (const file of fs.readdirSync(assetsDir)) {
      if (file.endsWith(".css")) {
        const css = fs.readFileSync(path.join(assetsDir, file), "utf8");
        if (/@import\b/i.test(css)) {
          throw new Error(`Unresolved @import directive found in dist/assets/${file}`);
        }
      }
    }
  }

  // Build-time HTML entity audit across source .upx, pre-rendered HTML, and client JS bundles
  verifyNoEntityLeaks(path.join(rootDir, "src"), distDir);

  console.log(`[build] pre-rendered ${routes.length} SSR route(s) + sitemap.xml into dist/ (0 entity leaks)`);
}

function walkFiles(dir, ext) {
  const out = [];
  if (!fs.existsSync(dir)) return out;
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, ent.name);
    if (ent.isDirectory()) out.push(...walkFiles(full, ext));
    else if (ent.name.endsWith(ext)) out.push(full);
  }
  return out;
}

function verifyNoEntityLeaks(srcDir, distRoot) {
  const namedEnt = /(?:&(?:amp|lt|gt|quot|apos|nbsp|mdash|ndash|middot|copy|rarr|larr|times|bull|hellip);)/g;
  const doubleEsc = /&amp;(?:amp|lt|gt|quot|apos|nbsp|mdash|ndash|middot|copy|rarr|larr|times|bull|hellip|#\d+|#x[0-9a-fA-F]+);/g;
  const failures = [];

  for (const f of walkFiles(srcDir, ".upx")) {
    const txt = fs.readFileSync(f, "utf8");
    const m = txt.match(namedEnt);
    if (m) failures.push(`${path.relative(rootDir, f)}: raw HTML entity in .upx (${m[0]})`);
  }

  for (const f of walkFiles(distRoot, ".html")) {
    const html = fs.readFileSync(f, "utf8");
    const m = html.match(doubleEsc);
    if (m) failures.push(`${path.relative(rootDir, f)}: double-escaped HTML entity (${m[0]})`);
  }

  for (const f of walkFiles(path.join(distRoot, "assets"), ".js")) {
    const js = fs.readFileSync(f, "utf8");
    const dm = js.match(doubleEsc);
    if (dm) failures.push(`${path.relative(rootDir, f)}: double-escaped entity in JS (${dm[0]})`);
    // Catch literal HTML entities embedded in prose/UI strings (excluding single-entity HTML escaper tokens like "&amp;")
    const uiEnt = /"(?:[^"\\\n\r]|\\.)*(?:&(?:amp|lt|gt|quot|apos|nbsp|mdash|ndash|middot|copy|rarr|larr|times|bull|hellip);)(?:[^"\\\n\r]|\\.)*"/g;
    const escToken = /^"&(?:amp|lt|gt|quot|apos);"$/;
    const rtShimLine = /htmlEscape:\s*\(s\)\s*=>/;
    for (const line of js.split(/\r?\n/)) {
      if (rtShimLine.test(line)) continue;
      let match;
      uiEnt.lastIndex = 0;
      while ((match = uiEnt.exec(line)) !== null) {
        if (!escToken.test(match[0])) {
          failures.push(`${path.relative(rootDir, f)}: literal HTML entity in JS UI string (${match[0].slice(0, 80)})`);
          break;
        }
      }
      if (failures.length > 0) break;
    }
  }

  if (failures.length > 0) {
    throw new Error("HTML entity audit failed:\n  - " + failures.join("\n  - "));
  }
}

main().catch((e) => {
  console.error("[build] fatal:", e);
  process.exit(1);
});
