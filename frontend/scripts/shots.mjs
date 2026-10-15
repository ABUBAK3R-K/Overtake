// Screenshot views for design review (brief §2/§9): every path at 1440, 1024
// and 390 px in both themes. Uses the installed Chrome, no browser download.
//
//   node scripts/shots.mjs "/2023_bahrain/race?lap=20&driver=VER" [--themes dark,light] [--widths 1440,1024,390]
// Writes frontend/shots/<name>-<width>-<theme>.png. Needs the app on :8000.
import { chromium } from "playwright";
import { mkdirSync } from "node:fs";

const args = process.argv.slice(2);
const opt = (name, def) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args.splice(i, 2)[1] : def;
};
const themes = opt("themes", "dark,light").split(",");
const widths = opt("widths", "1440,1024,390").split(",").map(Number);
const base = opt("base", "http://127.0.0.1:8000");
const waitCall = opt("wait-call", "1") === "1";
const extraWait = Number(opt("extra-wait", "0"));
const waitGone = opt("wait-gone", "");
const height = Number(opt("height", "0"));
const waitFor = opt("wait-for", "");
const paths = args.length ? args : ["/2023_bahrain/race?lap=20&driver=VER"];
mkdirSync("shots", { recursive: true });

const browser = await chromium.launch({ channel: "chrome" });
for (const path of paths) {
  const name = path.replace(/^\//, "").replace(/[/?&=]+/g, "_").slice(0, 60);
  for (const theme of themes) {
    for (const width of widths) {
      const ctx = await browser.newContext({
        viewport: { width, height: height || (width < 600 ? 844 : width < 1200 ? 768 : 900) },
        deviceScaleFactor: 1,
      });
      await ctx.addInitScript((t) => {
        localStorage.setItem("overtake-theme", t);
        localStorage.setItem("overtake-tour-done", "1");
      }, theme);
      const page = await ctx.newPage();
      const errors = [];
      page.on("pageerror", (e) => errors.push(e.message));
      page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
      await page.goto(base + path, { waitUntil: "networkidle" });
      if (waitCall) {
        await page
          .waitForFunction(() => {
            const el = document.querySelector('[aria-label="The call"]');
            return el && !/Working on lap/.test(el.textContent ?? "");
          }, null, { timeout: 90_000 })
          .catch(() => errors.push("call did not finish in 90 s"));
      }
      if (waitFor) {
        await page
          .waitForFunction((t) => document.querySelector("main")?.textContent?.includes(t), waitFor, { timeout: 240_000 })
          .catch(() => errors.push(`"${waitFor}" did not appear in 240 s`));
      }
      if (waitGone) {
        await page
          .waitForFunction((t) => !t.split("|").some((x) => document.querySelector("main")?.textContent?.includes(x)), waitGone, { timeout: 180_000 })
          .catch(() => errors.push(`still showing "${waitGone}" after 180 s`));
      }
      await page.waitForTimeout(900 + extraWait);
      const file = `shots/${name}-${width}-${theme}.png`;
      await page.screenshot({ path: file, fullPage: width < 600 });
      console.log(file, errors.length ? `ERRORS: ${errors.join(" | ")}` : "");
      await ctx.close();
    }
  }
}
await browser.close();
