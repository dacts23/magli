import { escapeHtml, mountVisual } from "./plots.mjs";

const GUIDES = {
  foundations: {
    title: "Shared foundations",
    shortTitle: "Foundations",
    description: "Regression and linear algebra from zero, using pictures and tiny arithmetic before formalism.",
    start: "data",
    module: "./content/foundations.mjs",
    data: "./data/foundations.json",
    reference: "../math/foundations.html",
    pills: [
      { id: "data", label: "1 · Data & residuals" },
      { id: "regression", label: "2 · Line & squaring" },
      { id: "curves-and-overfitting", label: "3 · Overfitting" },
      { id: "basis", label: "4 · Basis blocks" },
      { id: "penalties", label: "5 · Penalties (λ)" },
      { id: "vectors", label: "6 · Spreadsheets & Xβ" },
      { id: "transpose-and-normal-eq", label: "7 · Why XᵀX works" },
      { id: "least-squares", label: "8 · Projection" },
      { id: "stability", label: "9 · Stable solves" },
    ],
  },
  eilers: {
    title: "Eilers & Marx",
    shortTitle: "Eilers & Marx",
    description: "Build B-splines, penalize differences, inspect the SVD, model interactions, and search the GCV grid.",
    start: "workflow",
    module: "./content/eilers.mjs",
    data: "./data/eilers.json",
    reference: "../math/eilers.html",
  },
  wood: {
    title: "Wood",
    shortTitle: "Wood",
    description: "Follow continuous and knot bases, constraint absorption, Cholesky solves, REML optimization, and inference.",
    start: "workflow",
    module: "./content/wood.mjs",
    data: "./data/wood.json",
    reference: "../math/wood.html",
  },
};

const STORAGE_KEY = "magli-learning-progress-v1";
const guideCache = new Map();

function hasGuide(guide) {
  return typeof guide === "string" && Object.hasOwn(GUIDES, guide);
}

export function parseRoute(hash) {
  if (!hash || hash === "#" || hash === "#/") return { guide: "home", lessonId: null };
  const parts = hash.replace(/^#\//, "").split("/");
  if (parts.length !== 2 || !hasGuide(parts[0]) || !parts[1]) {
    return { guide: "home", lessonId: null };
  }
  try {
    return { guide: parts[0], lessonId: decodeURIComponent(parts[1]) };
  } catch {
    return { guide: "home", lessonId: null };
  }
}

export function routeFor(guide, lessonId) {
  return hasGuide(guide) ? `#/${guide}/${encodeURIComponent(lessonId)}` : "#/";
}

export function readProgress(storage) {
  const fallback = { theme: null, completed: {} };
  try {
    const parsed = JSON.parse(storage.getItem(STORAGE_KEY) || "null");
    if (!parsed || Array.isArray(parsed) || typeof parsed !== "object") return fallback;
    const completed = {};
    if (parsed.completed && !Array.isArray(parsed.completed) && typeof parsed.completed === "object") {
      for (const [guide, lessons] of Object.entries(parsed.completed)) {
        if (hasGuide(guide) && Array.isArray(lessons)) {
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

function isNonEmptyString(value) {
  return typeof value === "string" && value.trim().length > 0;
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
      if (!isNonEmptyString(lesson[field])) errors.push(`${label}: missing ${field}`);
    }
    if (!lesson.visual || typeof lesson.visual !== "object") errors.push(`${label}: missing visual`);

    if (!Array.isArray(lesson.explanation) || !lesson.explanation.length) {
      errors.push(`${label}: missing explanation`);
    } else {
      for (const chunk of lesson.explanation) {
        if (typeof chunk === "string") {
          if (!chunk.trim()) errors.push(`${label}: empty explanation paragraph`);
        } else if (!chunk || !isNonEmptyString(chunk.heading) || !Array.isArray(chunk.body) || !chunk.body.length || chunk.body.some((p) => !isNonEmptyString(p))) {
          errors.push(`${label}: invalid explanation section`);
        }
      }
    }

    if (!Array.isArray(lesson.symbols) || !lesson.symbols.length || lesson.symbols.some((s) => !isNonEmptyString(s?.symbol) || !isNonEmptyString(s?.meaning))) {
      errors.push(`${label}: missing symbols`);
    }

    if (lesson.tryThis !== undefined) {
      if (!Array.isArray(lesson.tryThis) || !lesson.tryThis.length || lesson.tryThis.some((item) => !isNonEmptyString(item))) {
        errors.push(`${label}: invalid tryThis`);
      }
    }
    if (lesson.equationReading !== undefined && !isNonEmptyString(lesson.equationReading)) {
      errors.push(`${label}: invalid equationReading`);
    }
    if (lesson.workedExample !== undefined) {
      const we = lesson.workedExample;
      if (!we || !isNonEmptyString(we.title) || !Array.isArray(we.steps) || !we.steps.length || we.steps.some((step) => !isNonEmptyString(step))) {
        errors.push(`${label}: invalid workedExample`);
      }
    }

    if (!Array.isArray(lesson.checks) || !lesson.checks.length) {
      errors.push(`${label}: missing checks`);
    } else {
      lesson.checks.forEach((check, checkIndex) => {
        const tag = `${label}: check ${checkIndex + 1}`;
        if (!check || !["predict", "misconception"].includes(check.kind)) errors.push(`${tag}: invalid kind`);
        if (!isNonEmptyString(check?.question)) errors.push(`${tag}: missing question`);
        if (!Array.isArray(check?.options) || check.options.length < 3 || check.options.some((opt) => !isNonEmptyString(opt))) {
          errors.push(`${tag}: invalid options`);
        } else {
          const normalized = check.options.map((opt) => opt.trim().toLowerCase());
          if (new Set(normalized).size !== normalized.length) errors.push(`${tag}: duplicate options`);
        }
        if (!Number.isInteger(check?.answer) || !check?.options?.[check.answer]) {
          errors.push(`${tag}: invalid answer`);
        }
        if (!Array.isArray(check?.optionFeedback) || check.optionFeedback.length !== check?.options?.length || check.optionFeedback.some((fb) => !isNonEmptyString(fb))) {
          errors.push(`${tag}: invalid optionFeedback`);
        }
      });
    }

    const searchable = JSON.stringify(lesson).toLowerCase();
    if (/\b\d+\s*(minutes?|mins?|hours?)\b/.test(searchable)) errors.push(`${label}: time estimate is not allowed`);
  }
  return errors;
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

function renderExplanation(explanation) {
  return explanation.map((chunk) => {
    if (typeof chunk === "string") return `<p>${escapeHtml(chunk)}</p>`;
    return `<section class="explanation-beat"><h3>${escapeHtml(chunk.heading)}</h3>${chunk.body.map((paragraph) => `<p>${escapeHtml(paragraph)}</p>`).join("")}</section>`;
  }).join("");
}

function homeMarkup(completed = {}) {
  const pills = GUIDES.foundations.pills.map((pill) => `<a class="lesson-pill" href="${routeFor("foundations", pill.id)}">${escapeHtml(pill.label)}</a>`).join("");
  const cards = ["eilers", "wood"].map((guide) => {
    const meta = GUIDES[guide];
    const saved = (completed[guide] || []).length;
    return `<article class="guide-card ${guide}">
      <p class="eyebrow">Dedicated interactive guide${saved ? ` · ${saved} completed` : ""}</p>
      <h3>${meta.title}</h3>
      <p>${meta.description}</p>
      <ul><li>Linked plots, matrices, and equations</li><li>Real numerical states from magli</li><li>Coaching checks with step-by-step feedback</li></ul>
      <a class="button" href="${routeFor(guide, meta.start)}">Start the ${meta.shortTitle} guide <span aria-hidden="true">→</span></a>
    </article>`;
  }).join("");
  const foundationSaved = (completed.foundations || []).length;
  return `<section class="home-hero">
    <div class="home-hero-inner"><p class="eyebrow">The magli visual learning lab</p>
      <h1>Understand the model<br>one decision at a time.</h1>
      <p>Start with a scatterplot. Build up to overfitting, basis blocks, transposing spreadsheets, normal equations, and full penalized solvers—without needing prior regression or linear algebra.</p>
      <div class="hero-formula"><span>prediction</span><strong>=</strong><span>intercept + smooth effects</span></div>
    </div>
  </section>
  <div class="home-content">
    <div class="section-heading"><h2>First, build the mental toolkit</h2><p>Shared foundations prepare you for either backend. Every idea returns later in the fitting workflow.</p></div>
    <article class="foundation-card">
      <div><p class="eyebrow">Beginner track · no prerequisites${foundationSaved ? ` · ${foundationSaved} completed` : ""}</p><h3>Learn the language of fitting</h3><p>Move from dots and squared errors to overfitting, local curves, penalties, matrix transposes, why XᵀX works, projection, and stable solves.</p><a class="button" href="${routeFor("foundations", "data")}">Start with a scatterplot <span aria-hidden="true">→</span></a></div>
      <div class="lesson-pills" aria-label="Foundation lessons">${pills}</div>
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

function validDoneIds(lessons, completedIds = []) {
  const validIds = new Set(lessons.map((item) => item.id));
  return [...new Set(completedIds.filter((id) => validIds.has(id)))];
}

function navMarkup(guide, lessons, currentId, completed) {
  const done = validDoneIds(lessons, completed[guide]);
  const pct = Math.min(100, Math.max(0, (done.length / lessons.length) * 100));
  return `<aside class="lesson-sidebar">
    <p class="eyebrow">Your learning path</p><h2>${GUIDES[guide].shortTitle}</h2>
    <div class="sidebar-progress"><span id="progress-text">${done.length} of ${lessons.length} marked complete</span><div class="progress-track"><span id="progress-fill" style="width:${pct}%"></span></div></div>
    <nav class="lesson-nav" aria-label="Guide lessons">${lessons.map((lesson, index) => `<a class="lesson-link ${done.includes(lesson.id) ? "done" : ""}" data-lesson-id="${escapeHtml(lesson.id)}" data-index="${index + 1}" href="${routeFor(guide, lesson.id)}" aria-label="${escapeHtml(lesson.title)}${done.includes(lesson.id) ? " (completed)" : ""}" ${lesson.id === currentId ? 'aria-current="page"' : ""}><span class="lesson-number">${done.includes(lesson.id) ? "✓" : index + 1}</span><span>${escapeHtml(lesson.title)}</span></a>`).join("")}</nav>
    <a class="reference-link" href="${GUIDES[guide].reference}">Read the reference chapter ↗</a>
  </aside>`;
}

function checksMarkup(lesson, done) {
  const items = lesson.checks.map((check, checkIndex) => {
    const badgeLabel = check.kind === "predict" ? "Predict" : "Watch out";
    return `<form class="lesson-check-form" data-check-index="${checkIndex}">
      <div class="check-meta"><span class="check-badge ${check.kind}">${badgeLabel}</span><span class="check-count">Question ${checkIndex + 1} of ${lesson.checks.length}</span></div>
      <fieldset><legend>${escapeHtml(check.question)}</legend>${check.options.map((option, optionIndex) => `<label class="check-option"><input type="radio" name="answer" value="${optionIndex}">${escapeHtml(option)}</label>`).join("")}</fieldset>
      <div class="check-actions"><button class="button secondary" type="submit">Check answer</button></div>
      <p class="feedback" role="status" aria-live="polite"></p>
    </form>`;
  }).join("");
  return `<section class="check-card" aria-labelledby="check-heading">
    <div class="check-header">
      <div><p class="eyebrow">Check your understanding</p><h2 id="check-heading">Pause, predict, and catch traps</h2></div>
      <span id="checks-solved-count" class="check-solved-pill">${done ? lesson.checks.length : 0} of ${lesson.checks.length} solved</span>
    </div>
    <div class="check-list">${items}</div>
    <div class="check-complete-bar"><button class="button ghost ${done ? "complete" : ""}" id="toggle-complete" type="button" aria-pressed="${done}">${done ? "✓ Completed" : "Mark lesson complete"}</button></div>
  </section>`;
}

function lessonMarkup(guide, lessons, lesson, completed) {
  const index = lessons.findIndex((item) => item.id === lesson.id);
  const previous = lessons[index - 1];
  const next = lessons[index + 1];
  const done = validDoneIds(lessons, completed[guide]).includes(lesson.id);
  const tryThis = lesson.tryThis?.length
    ? `<aside class="try-this" aria-label="Guided experiments"><p class="eyebrow">Try this</p><ol>${lesson.tryThis.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ol></aside>`
    : "";
  const equationReading = lesson.equationReading
    ? `<p class="equation-reading"><strong>In plain words:</strong> ${escapeHtml(lesson.equationReading)}</p>`
    : "";
  const workedExample = lesson.workedExample
    ? `<details class="worked-example"><summary>${escapeHtml(lesson.workedExample.title)}</summary><ol>${lesson.workedExample.steps.map((step) => `<li>${escapeHtml(step)}</li>`).join("")}</ol></details>`
    : "";
  return `${navMarkup(guide, lessons, lesson.id, completed)}
    <div class="lesson-main"><article class="lesson-article">
      <header class="lesson-header"><p class="eyebrow">Step ${index + 1} of ${lessons.length} · ${GUIDES[guide].shortTitle}</p><h1 tabindex="-1">${escapeHtml(lesson.title)}</h1><p class="lesson-lead">${escapeHtml(lesson.lead)}</p><div class="prerequisite"><span aria-hidden="true">↳</span><span><strong>Build on this:</strong> ${escapeHtml(lesson.prerequisite)}</span></div></header>
      <section class="visual-card" aria-labelledby="visual-title">
        <div class="visual-head"><h2 id="visual-title">${escapeHtml(lesson.visual.title)}</h2><span class="eyebrow">Interactive lab</span></div>
        ${tryThis}
        <div id="lesson-visual"></div>
        ${lesson.visual.note ? `<p class="visual-note">${escapeHtml(lesson.visual.note)}</p>` : ""}
      </section>
      <section class="explanation-card"><p class="eyebrow">Read the intuition step by step</p><h2>What is happening?</h2><div class="reading-column">${renderExplanation(lesson.explanation)}</div></section>
      <div class="lesson-details">
        <section class="equation-card"><p class="eyebrow">Now connect the symbols</p><h2>The same idea as an equation</h2>${equationReading}<div class="equation">\\[${escapeHtml(lesson.equation)}\\]</div><h3>Symbols &amp; key terms</h3><dl class="symbol-list">${lesson.symbols.map((item) => `<div><dt>${escapeHtml(item.symbol)}</dt><dd>${escapeHtml(item.meaning)}</dd></div>`).join("")}</dl>${workedExample}</section>
        <section class="code-card"><div class="code-head"><div><p class="eyebrow">In magli</p><h2>The corresponding code</h2></div><button class="copy-button" id="copy-code" type="button">Copy</button></div><pre><code id="lesson-code">${escapeHtml(lesson.code)}</code></pre><p class="visual-note">The visual uses real generated output from this workflow. Read the code after the picture makes sense.</p></section>
      </div>
      ${checksMarkup(lesson, done)}
      <footer class="lesson-footer">${previous ? `<a class="button secondary" href="${routeFor(guide, previous.id)}">← Previous</a>` : `<a class="button secondary" href="#/">← Learning home</a>`}<span></span>${next ? `<a class="button" href="${routeFor(guide, next.id)}">Next: ${escapeHtml(next.title)} →</a>` : `<a class="button" href="#/">Back to learning home →</a>`}</footer>
    </article></div>`;
}

function bindLesson(guide, lessons, lesson, data) {
  const visualContainer = document.getElementById("lesson-visual");
  mountVisual(visualContainer, lesson.visual, data);

  document.getElementById("copy-code")?.addEventListener("click", async (event) => {
    const button = event.currentTarget;
    try {
      await navigator.clipboard.writeText(lesson.code);
      button.textContent = "Copied";
    } catch {
      button.textContent = "Select code above";
    }
  });

  const updateCompletionUi = (doneList) => {
    const validDone = validDoneIds(lessons, doneList);
    const doneSet = new Set(validDone);
    const pct = Math.min(100, Math.max(0, (validDone.length / lessons.length) * 100));
    const progressText = document.getElementById("progress-text");
    const progressFill = document.getElementById("progress-fill");
    if (progressText) progressText.textContent = `${validDone.length} of ${lessons.length} marked complete`;
    if (progressFill) progressFill.style.width = `${pct}%`;

    document.querySelectorAll(".lesson-link[data-lesson-id]").forEach((link) => {
      const id = link.dataset.lessonId;
      const isDone = doneSet.has(id);
      const item = lessons.find((entry) => entry.id === id);
      link.classList.toggle("done", isDone);
      const badge = link.querySelector(".lesson-number");
      if (badge) badge.textContent = isDone ? "✓" : link.dataset.index;
      if (item) link.setAttribute("aria-label", `${item.title}${isDone ? " (completed)" : ""}`);
    });

    const toggle = document.getElementById("toggle-complete");
    if (toggle) {
      const isCurrentDone = doneSet.has(lesson.id);
      toggle.setAttribute("aria-pressed", String(isCurrentDone));
      toggle.classList.toggle("complete", isCurrentDone);
      toggle.textContent = isCurrentDone ? "✓ Completed" : "Mark lesson complete";
    }
  };

  const setLessonCompleted = (markComplete) => {
    const progress = browserProgress();
    const completed = new Set(validDoneIds(lessons, progress.completed[guide]));
    if (markComplete) completed.add(lesson.id);
    else completed.delete(lesson.id);
    progress.completed[guide] = [...completed];
    saveProgress(progress);
    updateCompletionUi(progress.completed[guide]);
  };

  const isInitiallyDone = validDoneIds(lessons, browserProgress().completed[guide]).includes(lesson.id);
  const solvedChecks = new Set(isInitiallyDone ? lesson.checks.map((_, idx) => idx) : []);

  document.getElementById("toggle-complete")?.addEventListener("click", () => {
    const done = validDoneIds(lessons, browserProgress().completed[guide]).includes(lesson.id);
    const solvedPill = document.getElementById("checks-solved-count");
    if (done) {
      solvedChecks.clear();
      if (solvedPill) solvedPill.textContent = `0 of ${lesson.checks.length} solved`;
    } else {
      lesson.checks.forEach((_, idx) => solvedChecks.add(idx));
      if (solvedPill) solvedPill.textContent = `${lesson.checks.length} of ${lesson.checks.length} solved`;
    }
    setLessonCompleted(!done);
  });
  document.querySelectorAll(".lesson-check-form").forEach((form) => {
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      const checkIndex = Number(form.dataset.checkIndex);
      const check = lesson.checks[checkIndex];
      const selected = new FormData(form).get("answer");
      const feedback = form.querySelector(".feedback");
      if (selected === null) {
        feedback.className = "feedback incorrect";
        feedback.textContent = "Choose an option first.";
        return;
      }
      const chosen = Number(selected);
      const correct = chosen === check.answer;
      const detail = check.optionFeedback[chosen];
      if (correct) {
        feedback.className = "feedback correct";
        feedback.textContent = `Correct — ${detail}`;
        form.dataset.solved = "true";
        solvedChecks.add(checkIndex);
        const solvedPill = document.getElementById("checks-solved-count");
        if (solvedPill) solvedPill.textContent = `${solvedChecks.size} of ${lesson.checks.length} solved`;
        if (solvedChecks.size === lesson.checks.length) {
          setLessonCompleted(true);
        }
      } else {
        feedback.className = "feedback incorrect";
        feedback.textContent = `Not quite — ${detail} Try another option.`;
      }
    });
  });
}

async function renderRoute() {
  const app = document.getElementById("app");
  const requestedHash = window.location.hash;
  const { guide, lessonId } = parseRoute(requestedHash);
  if (guide === "home") {
    app.innerHTML = homeMarkup(browserProgress().completed);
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
    document.querySelector(".lesson-header h1")?.focus({ preventScroll: true });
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
