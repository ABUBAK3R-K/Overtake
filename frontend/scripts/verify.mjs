// Pass-3/4 checks for the Race view:
//  1. tabular figures really are tabular in Instrument Sans
//  2. axe-core (WCAG 2 A/AA) in both themes
//  3. spoiler boundary: no request ever asks for a lap after the cursor
//  4. keyboard: arrows, shift+arrows, view keys, Ctrl+K; URL and Back button
//   node scripts/verify.mjs      (app on :8000)
import AxeBuilder from "@axe-core/playwright";
import { chromium } from "playwright";

const base = process.env.VERIFY_BASE ?? "http://127.0.0.1:8000";
// VERIFY_RACE=2026_singapore node scripts/verify.mjs   (default 2023_bahrain)
// 2025+ races are ingested from OpenF1 without car telemetry, so their Driver view shows a message instead.
const RACE = process.env.VERIFY_RACE ?? "2023_bahrain";
const NO_TELEMETRY = Number(RACE.slice(0, 4)) >= 2025;
const browser = await chromium.launch({ channel: "chrome" });
let failed = 0;
const check = (ok, msg) => (console.log(`${ok ? "PASS" : "FAIL"} ${msg}`), ok || failed++);

async function open(theme, path = `/${RACE}/race?lap=10&driver=${process.env.VERIFY_DRIVER ?? "VER"}`) {
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  await ctx.addInitScript((t) => {
    localStorage.setItem("overtake-theme", t);
    localStorage.setItem("overtake-tour-done", "1");
    // Record the lap the UI is on at the moment each request leaves.
    window.__requests = [];
    const orig = window.fetch;
    window.fetch = (input, init) => {
      const url = typeof input === "string" ? input : input.url;
      window.__requests.push({ url, lap: window.__overtake?.getState().lap });
      return orig(input, init);
    };
  }, theme);
  const page = await ctx.newPage();
  await page.goto(base + path, { waitUntil: "networkidle" });
  return { ctx, page };
}

// 1. tabular figures (Instrument Sans: digits are tabular by default; measure after the font loads)
{
  const { ctx, page } = await open("dark");
  const w = await page.evaluate(async () => {
    await document.fonts.ready;
    const m = (t, stretch) => {
      const s = document.createElement("span");
      s.style.cssText = `font-family:"Instrument Sans Variable";font-size:40px;position:absolute;font-stretch:${stretch}`;
      s.textContent = t;
      document.querySelector("main").append(s);
      const r = s.getBoundingClientRect().width;
      s.remove();
      return r;
    };
    return { loaded: document.fonts.check('40px "Instrument Sans Variable"'), n1: m("11111", "100%"), n8: m("88888", "100%"), c1: m("11111", "82%"), c8: m("88888", "82%") };
  });
  check(w.loaded && Math.abs(w.n1 - w.n8) < 0.5 && Math.abs(w.c1 - w.c8) < 0.5,
    `tabular figures: 11111=${w.n1.toFixed(1)} 88888=${w.n8.toFixed(1)}; condensed ${w.c1.toFixed(1)}/${w.c8.toFixed(1)}`);
  await ctx.close();
}

// 2. axe in both themes
for (const theme of ["dark", "light"]) {
  const { ctx, page } = await open(theme);
  await page.waitForFunction(() => !/Working on lap/.test(document.querySelector('[aria-label="The call"]')?.textContent ?? "Working on lap"), null, { timeout: 90000 }).catch(() => {});
  const res = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"]).analyze();
  for (const v of res.violations)
    console.log(`  axe ${theme}: ${v.id} (${v.impact}) x${v.nodes.length}: ${v.nodes.slice(0, 3).map((n) => n.target.join(" ")).join(" | ")}${v.id === "color-contrast" ? " :: " + v.nodes.slice(0, 3).map((n) => n.any[0]?.message.slice(0, 110)).join(" || ") : ""}`);
  check(res.violations.length === 0, `axe ${theme}: ${res.violations.length} violation types`);
  await ctx.close();
}

// 2b. axe on every other page, after its content has loaded
const PAGES = [
  ["/", "Every race"],
  [`/${RACE}/strategy?lap=20&driver=${process.env.VERIFY_DRIVER ?? "VER"}`, "Plans, best first"],
  [`/${RACE}/simulation?lap=20&driver=${process.env.VERIFY_DRIVER ?? "VER"}`, "Finishing position, plan by plan"],
  [`/${RACE}/tyre?lap=20&driver=${process.env.VERIFY_DRIVER ?? "VER"}`, "ending at"],
  [`/${RACE}/driver?lap=20&driver=${process.env.VERIFY_DRIVER ?? "VER"}`, NO_TELEMETRY ? "No car telemetry" : "Positive time lost"],
  [`/${RACE}/model?lap=20&driver=${process.env.VERIFY_DRIVER ?? "VER"}`, "Every decision point"],
];
for (const [path, ready] of PAGES) {
  for (const theme of ["dark", "light"]) {
    const { ctx, page } = await open(theme, path);
    await page.waitForFunction((t) => document.body.textContent.includes(t), ready, { timeout: 180000 }).catch(() => {});
    await page.waitForTimeout(600);
    const res = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"]).analyze();
    for (const v of res.violations)
      console.log(`  axe ${theme} ${path}: ${v.id} (${v.impact}) x${v.nodes.length}: ${v.nodes.slice(0, 2).map((n) => n.target.join(" ")).join(" | ")}${v.id === "color-contrast" ? " :: " + v.nodes.slice(0, 2).map((n) => n.any[0]?.message.slice(0, 120)).join(" || ") : ""}`);
    check(res.violations.length === 0, `axe ${theme} ${path}: ${res.violations.length} violation types`);
    await ctx.close();
  }
}

// 3 + 4. spoiler boundary under scrubbing, playback and keyboard; URL state
{
  const { ctx, page } = await open("dark");
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("Shift+ArrowRight");
  let lap = await page.evaluate(() => window.__overtake.getState().lap);
  check(lap === 16, `keyboard: Right then Shift+Right from lap 10 -> ${lap}`);
  await page.keyboard.press("Space");
  await page.waitForTimeout(3300);
  await page.keyboard.press("Space");
  lap = await page.evaluate(() => window.__overtake.getState().lap);
  check(lap >= 18 && lap <= 20, `playback 1x for 3.3 s advanced to lap ${lap}`);
  // drag on the timeline from 30% to 60% (of this race: the lap count is known once the race list has loaded)
  await page.waitForFunction(() => window.__overtake.getState().totalLaps > 0, null, { timeout: 30000 });
  const totalLaps = await page.evaluate(() => window.__overtake.getState().totalLaps);
  const box = await page.locator('[role="slider"][aria-label="Lap"]').boundingBox();
  await page.mouse.move(box.x + box.width * 0.3, box.y + box.height / 2);
  await page.mouse.down();
  for (let i = 1; i <= 15; i++) await page.mouse.move(box.x + box.width * (0.3 + i * 0.02), box.y + box.height / 2);
  await page.mouse.up();
  await page.waitForTimeout(1500);
  lap = await page.evaluate(() => window.__overtake.getState().lap);
  check(Math.abs(lap - Math.round(totalLaps * 0.6)) <= 3, `drag on the timeline landed on lap ${lap} (60% of ${totalLaps})`);

  const reqs = await page.evaluate(() => window.__requests);
  const lapOf = (u) => {
    const to = u.match(/to_lap=(\d+)/);
    if (to) return Number(to[1]);
    const m = u.match(/\/api\/(?:replay|strategy|simulation|lap-prediction|tyre|corner-analysis)\/[^?]*?\/(\d+)(?:\?|$)/);
    return m ? Number(m[1]) : null;
  };
  const ahead = reqs.filter((r) => lapOf(r.url) != null && lapOf(r.url) > r.lap);
  check(ahead.length === 0, `spoiler boundary: ${reqs.length} requests, ${ahead.length} asked for a lap after the cursor${ahead.length ? ": " + ahead.slice(0, 3).map((r) => `${r.url} @lap ${r.lap}`).join(", ") : ""}`);

  await page.waitForTimeout(400);
  check(new URL(page.url()).searchParams.get("lap") === String(lap), `URL carries the lap (${page.url().split("?")[1]})`);
  await page.keyboard.press("2");
  await page.waitForTimeout(300);
  check(page.url().includes("/strategy"), "key 2 switches to Strategy and the URL follows");
  await page.goBack();
  await page.waitForTimeout(500);
  const view = await page.evaluate(() => window.__overtake.getState().view);
  check(view === "race", `Back returns to the Race view (${view})`);
  const t0 = Date.now();
  await page.keyboard.press("Control+k");
  const opened = await page.getByPlaceholder("Type a race, a driver, a lap number or a view").waitFor({ timeout: 3000 }).then(() => true, () => false);
  check(opened, `Ctrl+K opens the command palette (${Date.now() - t0} ms)`);
  await page.keyboard.type("lap 5");
  await page.keyboard.press("Enter");
  await page.waitForTimeout(300);
  lap = await page.evaluate(() => window.__overtake.getState().lap);
  check(lap === 5, `palette "lap 5" jumps to lap ${lap}`);
  await ctx.close();
}

await browser.close();
console.log(failed ? `${failed} check(s) failed` : "all checks passed");
process.exit(failed ? 1 : 0);
