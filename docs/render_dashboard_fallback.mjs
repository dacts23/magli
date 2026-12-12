import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import foundations from "./_extra/dashboard/content/foundations.mjs";
import eilers from "./_extra/dashboard/content/eilers.mjs";
import wood from "./_extra/dashboard/content/wood.mjs";

const indexPath = fileURLToPath(new URL("./_extra/dashboard/index.html", import.meta.url));
const escapeHtml = (value) => String(value).replace(/[&<>"']/g, (character) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;",
})[character]);

function renderExplanation(explanation) {
  return explanation.map((chunk) => {
    if (typeof chunk === "string") return `<p>${escapeHtml(chunk)}</p>`;
    return `<section><h4>${escapeHtml(chunk.heading)}</h4>${chunk.body.map((p) => `<p>${escapeHtml(p)}</p>`).join("")}</section>`;
  }).join("");
}

function renderChecks(checks) {
  return checks.map((check, i) => {
    const label = check.kind === "predict" ? "Predict" : "Watch out";
    const feedbackList = check.optionFeedback.map((fb, idx) => `<li><strong>Option ${idx + 1}:</strong> ${escapeHtml(fb)}</li>`).join("");
    return `<details><summary>Check ${i + 1} (${label}): ${escapeHtml(check.question)}</summary><ol>${check.options.map((option) => `<li>${escapeHtml(option)}</li>`).join("")}</ol><p><strong>Answer:</strong> Option ${check.answer + 1}</p><ul>${feedbackList}</ul></details>`;
  }).join("");
}

function renderGuide(id, title, lessons) {
  return `<section class="noscript-guide"><h2>${escapeHtml(title)}</h2>${lessons.map((lesson, index) => {
    const tryThis = lesson.tryThis?.length ? `<p><strong>Try this:</strong></p><ol>${lesson.tryThis.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ol>` : "";
    const reading = lesson.equationReading ? `<p><strong>In plain words:</strong> ${escapeHtml(lesson.equationReading)}</p>` : "";
    const worked = lesson.workedExample ? `<details><summary>${escapeHtml(lesson.workedExample.title)}</summary><ol>${lesson.workedExample.steps.map((s) => `<li>${escapeHtml(s)}</li>`).join("")}</ol></details>` : "";
    return `<article id="noscript-${id}-${lesson.id}" class="noscript-lesson"><p class="eyebrow">Lesson ${index + 1}</p><h3>${escapeHtml(lesson.title)}</h3><p>${escapeHtml(lesson.lead)}</p><p><strong>Build on this:</strong> ${escapeHtml(lesson.prerequisite)}</p>${tryThis}${renderExplanation(lesson.explanation)}${reading}<p class="noscript-equation"><strong>Equation:</strong> ${escapeHtml(lesson.equation)}</p><ul>${lesson.symbols.map((item) => `<li><strong>${escapeHtml(item.symbol)}</strong>: ${escapeHtml(item.meaning)}</li>`).join("")}</ul>${worked}<pre><code>${escapeHtml(lesson.code)}</code></pre>${renderChecks(lesson.checks)}</article>`;
  }).join("")}</section>`;
}

const totalLessons = foundations.length + eilers.length + wood.length;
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
console.log(`Rendered static lesson fallback for ${totalLessons} lessons`);
