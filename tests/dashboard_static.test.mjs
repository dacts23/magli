import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import foundations from "../docs/_extra/dashboard/content/foundations.mjs";
import eilers from "../docs/_extra/dashboard/content/eilers.mjs";
import wood from "../docs/_extra/dashboard/content/wood.mjs";

const html = readFileSync(new URL("../docs/_extra/dashboard/index.html", import.meta.url), "utf8");
const app = readFileSync(new URL("../docs/_extra/dashboard/app.mjs", import.meta.url), "utf8");

test("standalone HTML uses relative application assets and data URLs", () => {
  assert.ok(html.includes('src="./app.mjs"'));
  assert.ok(html.includes('href="./dashboard.css"'));
  for (const guide of ["foundations", "eilers", "wood"]) {
    assert.ok(app.includes(`data: "./data/${guide}.json"`));
  }
  assert.ok(app.includes("escapeHtml(lesson.equation)"));
});

test("no-JavaScript fallback contains every lesson title and comprehension check", () => {
  assert.match(html, /<noscript>[\s\S]*#app\s*\{\s*display:\s*none/);
  const readable = html.replaceAll("&#039;", "'").replaceAll("&quot;", '"').replaceAll("&lt;", "<").replaceAll("&gt;", ">").replaceAll("&amp;", "&");
  for (const lesson of [...foundations, ...eilers, ...wood]) {
    assert.ok(readable.includes(lesson.title), `missing fallback title: ${lesson.title}`);
    for (const check of lesson.checks) {
      assert.ok(readable.includes(check.question), `missing fallback check: ${check.question}`);
    }
  }
  assert.ok(readable.includes("method='REML'"));
});

test("render_dashboard_fallback.mjs is idempotent", () => {
  const scriptPath = fileURLToPath(new URL("../docs/render_dashboard_fallback.mjs", import.meta.url));
  const indexPath = fileURLToPath(new URL("../docs/_extra/dashboard/index.html", import.meta.url));
  const before = readFileSync(indexPath, "utf8");
  execFileSync(process.execPath, [scriptPath], { stdio: "pipe" });
  const after = readFileSync(indexPath, "utf8");
  assert.equal(after, before);
});
