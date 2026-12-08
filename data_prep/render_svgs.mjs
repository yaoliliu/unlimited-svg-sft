// Batch render SVGs to PNGs using headless Google Chrome via Playwright.
// Usage: node render_svgs.mjs jobs.json
// jobs.json: [{"svg": "/path/to/in.svg", "png": "/path/to/out.png", "size": 512, "pad2048": false}, ...]
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { chromium } = require(
  path.join(
    process.env.HOME,
    ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright"
  )
);

const jobsPath = process.argv[2];
const concurrency = Number(process.argv[3] || 4);
const jobs = JSON.parse(fs.readFileSync(jobsPath, "utf8"));

const browser = await chromium.launch({
  executablePath: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  headless: true,
  args: ["--no-sandbox", "--disable-gpu"],
});

let cursor = 0;
let done = 0;

async function worker() {
  const page = await browser.newPage();
  while (true) {
    const idx = cursor++;
    if (idx >= jobs.length) break;
    const job = jobs[idx];
    const size = job.size || 512;
    await page.setViewportSize({ width: size, height: size });
    const svgText = fs.readFileSync(job.svg, "utf8");
    const bg = job.bg || "#ffffff";
    await page.setContent(
      `<!doctype html><html><body style="margin:0;padding:0;background:${bg};width:${size}px;height:${size}px;overflow:hidden">${svgText}</body></html>`,
      { waitUntil: "load" }
    );
    await page.evaluate((s) => {
      const el = document.querySelector("svg");
      if (el) {
        el.setAttribute("width", String(s));
        el.setAttribute("height", String(s));
        el.style.display = "block";
      }
    }, size);
    fs.mkdirSync(path.dirname(job.png), { recursive: true });
    await page.screenshot({ path: job.png, type: "png" });
    done++;
    if (done % 25 === 0 || done === jobs.length) {
      console.log(`Rendered ${done}/${jobs.length}`);
    }
  }
  await page.close();
}

await Promise.all(Array.from({ length: Math.min(concurrency, Math.max(1, jobs.length)) }, () => worker()));
await browser.close();
