import { mountVisual } from "./plots.mjs";

const GUIDES = {
  foundations: {
    title: "Shared foundations",
    shortTitle: "Foundations",
    description: "Regression and linear algebra from zero, using pictures before formalism.",
    start: "data",
    module: "./content/foundations.mjs",
    data: "./data/foundations.json",
    reference: "../math/foundations.html",
  },
  eilers: {
    title: "Eilers & Marx",
    shortTitle: "Eilers & Marx",
    description: "Build B-splines, penalize differences, inspect the SVD, and search the GCV grid.",
    start: "workflow",
    module: "./content/eilers.mjs",
    data: "./data/eilers.json",
    reference: "../math/eilers.html",
  },
  wood: {
    title: "Wood",
    shortTitle: "Wood",
    description: "Follow basis construction, constraint absorption, Cholesky solves, and REML optimization.",
    start: "workflow",
    module: "./content/wood.mjs",
    data: "./data/wood.json",
    reference: "../math/wood.html",
  },
};

const STORAGE_KEY = "magli-learning-progress-v1";
const guideCache = new Map();

export function parseRoute(hash) {
  if (!hash || hash === "#" || hash === "#/") return { guide: "home", lessonId: null };
  const parts = hash.replace(/^#\//, "").split("/");
  if (parts.length !== 2 || !GUIDES[parts[0]] || !parts[1]) {
    return { guide: "home", lessonId: null };
  }
  try {
    return { guide: parts[0], lessonId: decodeURIComponent(parts[1]) };
  } catch {
    return { guide: "home", lessonId: null };
  }
}

export function routeFor(guide, lessonId) {
  return GUIDES[guide] ? `#/${guide}/${encodeURIComponent(lessonId)}` : "#/";
}

export function readProgress(storage) {
  const fallback = { theme: null, completed: {} };
  try {
    const parsed = JSON.parse(storage.getItem(STORAGE_KEY) || "null");
    if (!parsed || Array.isArray(parsed) || typeof parsed !== "object") return fallback;
    const completed = {};
    if (parsed.completed && !Array.isArray(parsed.completed) && typeof parsed.completed === "object") {
      for (const [guide, lessons] of Object.entries(parsed.completed)) {
        if (GUIDES[guide] && Array.isArray(lessons)) {
          const valid = lessons.filter((id) => typeof id === "string");
          if (valid.length) completed[guide] = [...new Set(valid)];
        }
      }
    }
    return {
      theme: ["light", "dark"].includes(parsed.theme) ? parsed.theme : null,
      completed,
    };
  } catch {
    return fallback;
  }
}

export function validateLessons(lessons) {
  const errors = [];
  const seen = new Set();
  const requiredText = ["id", "title", "lead", "prerequisite", "equation", "code"];
  for (const [index, lesson] of lessons.entries()) {
    const label = lesson?.id || `lesson ${index + 1}`;
    if (seen.has(lesson.id)) errors.push(`${label}: duplicate id`);
    seen.add(lesson.id);
    for (const field of requiredText) {
      if (typeof lesson[field] !== "string" || !lesson[field].trim()) errors.push(`${label}: missing ${field}`);
    }
    if (!lesson.visual || typeof lesson.visual !== "object") errors.push(`${label}: missing visual`);
    if (!Array.isArray(lesson.explanation) || !lesson.explanation.length) errors.push(`${label}: missing explanation`);
    if (!Array.isArray(lesson.symbols) || !lesson.symbols.length) errors.push(`${label}: missing symbols`);
    const check = lesson.check;
    if (!check?.question || !Array.isArray(check.options) || check.options.length < 2 || !Number.isInteger(check.answer) || !check.options[check.answer] || !check.explanation) {
      errors.push(`${label}: invalid check`);
    }
    const searchable = JSON.stringify(lesson).toLowerCase();
    if (/\b\d+\s*(minutes?|mins?|hours?)\b/.test(searchable)) errors.push(`${label}: time estimate is not allowed`);
  }
  return errors;
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;",
  })[character]);
}

function browserProgress() {
  try {
    return readProgress(window.localStorage);
  } catch {
    return { theme: null, completed: {} };
  }
}

function saveProgress(progress) {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(progress));
  } catch {
    // Progress is optional; private browsing and file restrictions must not block lessons.
  }
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const button = document.getElementById("theme-toggle");
  button?.setAttribute("aria-label", `Switch to ${theme === "dark" ? "light" : "dark"} theme`);
}

function typesetMath() {
  if (window.MathJax?.typesetPromise) {
    window.MathJax.typesetPromise().catch(() => {});
  }
}

function homeMarkup() {
  const cards = ["eilers", "wood"].map((guide) => {
    const meta = GUIDES[guide];
    return `<article class="guide-card ${guide}">
      <p class="eyebrow">Dedicated interactive guide</p>
      <h3>${meta.title}</h3>
      <p>${meta.description}</p>
      <ul><li>Linked plots, matrices, and equations</li><li>Real numerical states from magli</li><li>Checks with immediate explanations</li></ul>
      <a class="button" href="${routeFor(guide, meta.start)}">Start the ${meta.shortTitle} guide <span aria-hidden="true">→</span></a>
    </article>`;
  }).join("");
  return `<section class="home-hero">
    <div class="home-hero-inner"><p class="eyebrow">The magli visual learning lab</p>
      <h1>Understand the model<br>one decision at a time.</h1>
      <p>Start with a scatterplot. Finish by explaining the penalized solver, smoothing choice, and diagnostics—without needing prior regression or linear algebra.</p>
      <div class="hero-formula"><span>prediction</span><strong>=</strong><span>intercept + smooth effects</span></div>
    </div>
  </section>
  <div class="home-content">
    <div class="section-heading"><h2>First, build the mental toolkit</h2><p>Shared foundations prepare you for either backend. Every idea returns later in the fitting workflow.</p></div>
    <article class="foundation-card">
      <div><p class="eyebrow">Beginner track · no prerequisites</p><h3>Learn the language of fitting</h3><p>Move from observations and residuals to vectors, matrices, projections, stable solves, and flexible curves.</p><a class="button" href="${routeFor("foundations", "data")}">Start with a scatterplot <span aria-hidden="true">→</span></a></div>
      <div class="lesson-pills" aria-label="Foundation lessons"><span>1 · Data &amp; prediction</span><span>2 · Regression from zero</span><span>3 · Vectors &amp; matrices</span><span>4 · Least squares visually</span><span>5 · Stable matrix solves</span><span>6 · Basis functions</span></div>
    </article>
    <div class="section-heading" style="margin-top:34px"><h2>Then follow your backend</h2><p>Each guide teaches its own workflow independently, using real magli output and one running example.</p></div>
    <div class="guide-grid">${cards}</div>
  </div>`;
}

function loadingMarkup(guide) {
  return `<section class="loading-screen" aria-live="polite"><span class="loading-mark" aria-hidden="true"></span><p>Loading the ${GUIDES[guide].shortTitle} guide…</p></section>`;
}

async function loadGuide(guide) {
  if (!guideCache.has(guide)) {
    const meta = GUIDES[guide];
    const promise = Promise.all([
      import(meta.module),
      fetch(meta.data).then((response) => {
        if (!response.ok) throw new Error(`Could not load ${meta.data}`);
        return response.json();
      }),
    ]).then(([content, data]) => {
      const errors = validateLessons(content.default);
      if (errors.length) throw new Error(errors.join("\n"));
      return { lessons: content.default, data };
    });
    guideCache.set(guide, promise);
  }
  return guideCache.get(guide);
}

function navMarkup(guide, lessons, currentId, completed) {
  const done = completed[guide] || [];
  return `<aside class="lesson-sidebar">
    <p class="eyebrow">Your learning path</p><h2>${GUIDES[guide].shortTitle}</h2>
    <div class="sidebar-progress">${done.length} of ${lessons.length} marked complete<div class="progress-track"><span style="width:${(done.length / lessons.length) * 100}%"></span></div></div>
    <nav class="lesson-nav" aria-label="Guide lessons">${lessons.map((lesson, index) => `<a class="lesson-link ${done.includes(lesson.id) ? "done" : ""}" href="${routeFor(guide, lesson.id)}" aria-label="${escapeHtml(lesson.title)}${done.includes(lesson.id) ? " (completed)" : ""}" ${lesson.id === currentId ? 'aria-current="page"' : ""}><span class="lesson-number">${done.includes(lesson.id) ? "✓" : index + 1}</span><span>${escapeHtml(lesson.title)}</span></a>`).join("")}</nav>
    <a class="reference-link" href="${GUIDES[guide].reference}">Read the reference chapter ↗</a>
  </aside>`;
}

function lessonMarkup(guide, lessons, lesson, completed) {
  const index = lessons.findIndex((item) => item.id === lesson.id);
  const previous = lessons[index - 1];
  const next = lessons[index + 1];
  const done = (completed[guide] || []).includes(lesson.id);
  return `${navMarkup(guide, lessons, lesson.id, completed)}
    <div class="lesson-main"><article class="lesson-article">
      <header class="lesson-header"><p class="eyebrow">Step ${index + 1} of ${lessons.length} · ${GUIDES[guide].shortTitle}</p><h1>${escapeHtml(lesson.title)}</h1><p class="lesson-lead">${escapeHtml(lesson.lead)}</p><div class="prerequisite"><span aria-hidden="true">↳</span><span><strong>Build on this:</strong> ${escapeHtml(lesson.prerequisite)}</span></div></header>
      <div class="demo-grid">
        <section class="visual-card" aria-labelledby="visual-title"><div class="visual-head"><h2 id="visual-title">${escapeHtml(lesson.visual.title)}</h2><span class="eyebrow">Try it</span></div><div id="lesson-visual"></div>${lesson.visual.note ? `<p class="visual-note">${escapeHtml(lesson.visual.note)}</p>` : ""}</section>
        <aside class="explanation-card"><p class="eyebrow">Read the picture first</p><h2>What is happening?</h2>${lesson.explanation.map((paragraph) => `<p>${escapeHtml(paragraph)}</p>`).join("")}</aside>
      </div>
      <div class="lesson-details">
        <section class="equation-card"><p class="eyebrow">Now connect the symbols</p><h2>The same idea as an equation</h2><div class="equation">\\[${lesson.equation}\\]</div><dl class="symbol-list">${lesson.symbols.map((item) => `<div><dt>${escapeHtml(item.symbol)}</dt><dd>${escapeHtml(item.meaning)}</dd></div>`).join("")}</dl></section>
        <section class="code-card"><div class="code-head"><div><p class="eyebrow">In magli</p><h2>The corresponding code</h2></div><button class="copy-button" id="copy-code" type="button">Copy</button></div><pre><code id="lesson-code">${escapeHtml(lesson.code)}</code></pre><p class="visual-note">The visual uses real generated output from this workflow. Read the code after the picture makes sense.</p></section>
      </div>
      <section class="check-card"><p class="eyebrow">Check your understanding</p><h2>Pause and predict</h2><form id="lesson-check"><fieldset><legend>${escapeHtml(lesson.check.question)}</legend>${lesson.check.options.map((option, optionIndex) => `<label class="check-option"><input type="radio" name="answer" value="${optionIndex}">${escapeHtml(option)}</label>`).join("")}</fieldset><div class="check-actions"><button class="button secondary" type="submit">Check answer</button><button class="button ghost" id="toggle-complete" type="button" aria-pressed="${done}">${done ? "✓ Completed" : "Mark lesson complete"}</button></div><p id="check-feedback" class="feedback" role="status" aria-live="polite"></p></form></section>
      <footer class="lesson-footer">${previous ? `<a class="button secondary" href="${routeFor(guide, previous.id)}">← Previous</a>` : `<a class="button secondary" href="#/">← Learning home</a>`}<span></span>${next ? `<a class="button" href="${routeFor(guide, next.id)}">Next: ${escapeHtml(next.title)} →</a>` : `<a class="button" href="#/">Back to learning home →</a>`}</footer>
    </article></div>`;
}

function bindLesson(guide, lessons, lesson, data) {
  const visualContainer = document.getElementById("lesson-visual");
  mountVisual(visualContainer, lesson.visual, data);

  document.getElementById("copy-code")?.addEventListener("click", async (event) => {
    try {
      await navigator.clipboard.writeText(lesson.code);
      event.currentTarget.textContent = "Copied";
    } catch {
      event.currentTarget.textContent = "Select code above";
    }
  });

  const refreshCompletion = (markComplete) => {
    const progress = browserProgress();
    const completed = new Set(progress.completed[guide] || []);
    if (markComplete) completed.add(lesson.id);
    else completed.delete(lesson.id);
    progress.completed[guide] = [...completed];
    saveProgress(progress);
    return renderRoute();
  };

  document.getElementById("toggle-complete")?.addEventListener("click", () => {
    const done = (browserProgress().completed[guide] || []).includes(lesson.id);
    refreshCompletion(!done);
  });

  document.getElementById("lesson-check")?.addEventListener("submit", (event) => {
    event.preventDefault();
    const selected = new FormData(event.currentTarget).get("answer");
    const feedback = document.getElementById("check-feedback");
    if (selected === null) {
      feedback.className = "feedback incorrect";
      feedback.textContent = "Choose an answer first.";
      return;
    }
    const correct = Number(selected) === lesson.check.answer;
    const message = `${correct ? "Correct. " : "Not quite. "}${lesson.check.explanation}`;
    if (correct) {
      refreshCompletion(true).then(() => {
        const updatedFeedback = document.getElementById("check-feedback");
        updatedFeedback.className = "feedback correct";
        updatedFeedback.textContent = message;
      });
    } else {
      feedback.className = "feedback incorrect";
      feedback.textContent = message;
    }
  });
}

async function renderRoute() {
  const app = document.getElementById("app");
  const requestedHash = window.location.hash;
  const { guide, lessonId } = parseRoute(requestedHash);
  if (guide === "home") {
    app.innerHTML = homeMarkup();
    document.title = "Learn GAMs from the ground up · magli";
    typesetMath();
    return;
  }
  app.innerHTML = loadingMarkup(guide);
  try {
    const { lessons, data } = await loadGuide(guide);
    if (window.location.hash !== requestedHash) return;
    const lesson = lessons.find((item) => item.id === lessonId) || lessons[0];
    if (lesson.id !== lessonId) {
      window.location.replace(routeFor(guide, lesson.id));
      return;
    }
    app.innerHTML = `<div class="lesson-layout">${lessonMarkup(guide, lessons, lesson, browserProgress().completed)}</div>`;
    document.title = `${lesson.title} · ${GUIDES[guide].shortTitle} · magli`;
    bindLesson(guide, lessons, lesson, data);
    typesetMath();
  } catch (error) {
    if (window.location.hash !== requestedHash) return;
    guideCache.delete(guide);
    app.innerHTML = `<article class="error-card"><p class="eyebrow">Could not open this lesson</p><h1>Something did not load</h1><p>${escapeHtml(error.message)}</p><p>Serve the built documentation over HTTP rather than opening the HTML file directly, then try again.</p><p><a class="button" href="#/">Return to learning home</a> <a class="button secondary" href="../index.html">Open documentation</a></p></article>`;
  }
}

if (typeof document !== "undefined") {
  const progress = browserProgress();
  const systemDark = window.matchMedia?.("(prefers-color-scheme: dark)").matches;
  applyTheme(progress.theme || (systemDark ? "dark" : "light"));
  document.getElementById("theme-toggle")?.addEventListener("click", () => {
    const current = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
    const next = current === "dark" ? "light" : "dark";
    applyTheme(next);
    saveProgress({ ...browserProgress(), theme: next });
  });
  window.addEventListener("hashchange", renderRoute);
  renderRoute();
}
