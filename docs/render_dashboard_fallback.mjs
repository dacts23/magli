import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import foundations from "./_extra/dashboard/content/foundations.mjs";
import eilers from "./_extra/dashboard/content/eilers.mjs";
import wood from "./_extra/dashboard/content/wood.mjs";

const indexPath = fileURLToPath(new URL("./_extra/dashboard/index.html", import.meta.url));
const escapeHtml = (value) => String(value).replace(/[&<>"']/g, (character) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;",
})[character]);

function renderGuide(id, title, lessons) {
  return `<section class="noscript-guide"><h2>${escapeHtml(title)}</h2>${lessons.map((lesson, index) => `<article id="noscript-${id}-${lesson.id}" class="noscript-lesson"><p class="eyebrow">Lesson ${index + 1}</p><h3>${escapeHtml(lesson.title)}</h3><p>${escapeHtml(lesson.lead)}</p><p><strong>Build on this:</strong> ${escapeHtml(lesson.prerequisite)}</p>${lesson.explanation.map((paragraph) => `<p>${escapeHtml(paragraph)}</p>`).join("")}<p class="noscript-equation"><strong>Equation:</strong> ${escapeHtml(lesson.equation)}</p><ul>${lesson.symbols.map((item) => `<li><strong>${escapeHtml(item.symbol)}</strong>: ${escapeHtml(item.meaning)}</li>`).join("")}</ul><pre><code>${escapeHtml(lesson.code)}</code></pre><details><summary>Comprehension check: ${escapeHtml(lesson.check.question)}</summary><ol>${lesson.check.options.map((option) => `<li>${escapeHtml(option)}</li>`).join("")}</ol><p>${escapeHtml(lesson.check.explanation)}</p></details></article>`).join("")}</section>`;
}

const fallback = `<noscript>
  <style>#app { display: none; }</style>
  <main class="noscript-card">
    <p class="eyebrow">Static lesson library</p>
    <h1>Learn GAMs from the ground up</h1>
    <p>JavaScript is disabled, so interactive controls are unavailable. All lesson explanations, equations, code, and checks remain readable below. Return to the <a href="../index.html">documentation home</a>.</p>
    ${renderGuide("foundations", "Shared foundations", foundations)}
    ${renderGuide("eilers", "Eilers & Marx", eilers)}
    ${renderGuide("wood", "Wood", wood)}
  </main>
</noscript>`;

const source = readFileSync(indexPath, "utf8");
const pattern = /<noscript>[\s\S]*?<\/noscript>/;
if (!pattern.test(source)) throw new Error("Could not find the dashboard noscript block");
const updated = source.replace(pattern, () => fallback);
writeFileSync(indexPath, updated, "utf8");
console.log("Rendered static lesson fallback for 22 lessons");
