import test from "node:test";
import assert from "node:assert/strict";

import {
  parseRoute,
  routeFor,
  readProgress,
  validateLessons,
} from "../docs/_extra/dashboard/app.mjs";
import foundations from "../docs/_extra/dashboard/content/foundations.mjs";
import eilers from "../docs/_extra/dashboard/content/eilers.mjs";
import wood from "../docs/_extra/dashboard/content/wood.mjs";
import {
  SUPPORTED_VISUALS,
  leastSquares,
  mountVisual,
  sumSquaredErrors,
  differencePenaltyNorm,
} from "../docs/_extra/dashboard/plots.mjs";

test("parseRoute accepts home and guide lessons", () => {
  assert.deepEqual(parseRoute(""), { guide: "home", lessonId: null });
  assert.deepEqual(parseRoute("#/"), { guide: "home", lessonId: null });
  assert.deepEqual(parseRoute("#/foundations/data"), {
    guide: "foundations",
    lessonId: "data",
  });
  assert.deepEqual(parseRoute("#/eilers/grid-search"), {
    guide: "eilers",
    lessonId: "grid-search",
  });
  assert.deepEqual(parseRoute("#/wood/null-space"), {
    guide: "wood",
    lessonId: "null-space",
  });
});

test("routeFor creates relative deep links and guards reject prototype keys and invalid paths", () => {
  assert.equal(routeFor("foundations", "least squares"), "#/foundations/least%20squares");
  assert.equal(routeFor("unknown", "x"), "#/");
  assert.equal(routeFor("toString", "x"), "#/");
  assert.equal(routeFor("constructor", "x"), "#/");
  for (const hash of [
    "#/wood",
    "#/unknown/x",
    "#/toString/x",
    "#/__proto__/x",
    "#/wood/a/b",
    "#/wood/%E0%A4%A",
  ]) {
    assert.deepEqual(parseRoute(hash), { guide: "home", lessonId: null });
  }
});

function storageWith(value) {
  return { getItem: () => value };
}

test("readProgress falls back safely for absent, malformed, and wrong-shaped data", () => {
  assert.deepEqual(readProgress(storageWith(null)), { theme: null, completed: {} });
  assert.deepEqual(readProgress(storageWith("not-json")), { theme: null, completed: {} });
  assert.deepEqual(readProgress(storageWith("[]")), { theme: null, completed: {} });
  assert.deepEqual(readProgress(storageWith('{"completed":{"wood":"yes"}}')), {
    theme: null,
    completed: {},
  });
});

test("readProgress sanitizes theme, prototype keys, and completed lesson IDs", () => {
  const saved = JSON.stringify({
    theme: "dark",
    completed: { eilers: ["splines", 4, "gcv"], wood: "invalid", toString: ["x"] },
  });
  assert.deepEqual(readProgress(storageWith(saved)), {
    theme: "dark",
    completed: { eilers: ["splines", "gcv"] },
  });
});

const validLesson = {
  id: "example",
  title: "A useful lesson",
  lead: "Start with a question.",
  prerequisite: "No previous knowledge.",
  visual: { kind: "scatter", title: "Data" },
  equation: "y = x",
  symbols: [{ symbol: "y", meaning: "response" }],
  explanation: ["Read the picture."],
  code: "model.fit(x, y)",
  checks: [
    {
      kind: "predict",
      question: "What is y?",
      options: ["Response value", "Input feature", "Step size"],
      answer: 0,
      optionFeedback: [
        "Right: y is the response.",
        "Input feature is x.",
        "Step size is not y.",
      ],
    },
  ],
};

test("validateLessons accepts complete ordered content", () => {
  assert.deepEqual(validateLessons([validLesson]), []);
});

test("validateLessons rejects duplicate IDs, invalid checks, missing elements, and time estimates", () => {
  const incomplete = { ...validLesson, id: "duplicate", code: "" };
  const timed = { ...validLesson, id: "timed", lead: "Takes 5 minutes" };
  const badChecks = {
    ...validLesson,
    id: "bad-checks",
    checks: [
      {
        kind: "predict",
        question: "Pick one?",
        options: ["Same", "same", "Other"],
        answer: 9,
        optionFeedback: ["One", "Two"],
      },
    ],
  };
  const errors = validateLessons([validLesson, incomplete, incomplete, timed, badChecks]);
  assert.ok(errors.some((error) => error.includes("duplicate")));
  assert.ok(errors.some((error) => error.includes("code")));
  assert.ok(errors.some((error) => error.includes("time estimate")));
  assert.ok(errors.some((error) => error.includes("duplicate options")));
  assert.ok(errors.some((error) => error.includes("invalid answer")));
  assert.ok(errors.some((error) => error.includes("invalid optionFeedback")));
});

test("foundations teaches the approved extended beginner sequence", () => {
  assert.deepEqual(foundations.map((lesson) => lesson.id), [
    "data",
    "regression",
    "curves-and-overfitting",
    "basis",
    "penalties",
    "vectors",
    "transpose-and-normal-eq",
    "least-squares",
    "stability",
  ]);
  assert.deepEqual(validateLessons(foundations), []);
  for (const lesson of foundations) {
    assert.ok(SUPPORTED_VISUALS.has(lesson.visual.kind), lesson.visual.kind);
  }
});

test("least-squares helpers match a hand-calculated exact line", () => {
  const fit = leastSquares([0, 1, 2], [1, 3, 5]);
  assert.equal(fit.intercept, 1);
  assert.equal(fit.slope, 2);
  assert.equal(sumSquaredErrors([0, 1, 2], [1, 3, 5], fit.intercept, fit.slope), 0);
});

test("residual error is the sum of squared vertical gaps", () => {
  assert.equal(sumSquaredErrors([0, 1], [1, 4], 1, 1), 4);
});

test("backend guides contain their complete independent workflows", () => {
  assert.deepEqual(eilers.map((lesson) => lesson.id), [
    "workflow",
    "splines",
    "penalty",
    "svd",
    "gcv",
    "grid-search",
    "constraints",
    "tensor-products",
    "diagnostics",
  ]);
  assert.deepEqual(wood.map((lesson) => lesson.id), [
    "workflow",
    "basis-continuous",
    "basis-knot",
    "null-space",
    "centering",
    "cholesky",
    "reml",
    "inference",
    "diagnostics",
  ]);
  for (const lessons of [eilers, wood]) {
    assert.deepEqual(validateLessons(lessons), []);
    for (const lesson of lessons) {
      assert.ok(SUPPORTED_VISUALS.has(lesson.visual.kind), lesson.visual.kind);
    }
  }
  assert.ok(!JSON.stringify([eilers, wood]).toLowerCase().includes("backend comparison"));
});

test("comprehension checks have balanced answer positions and no length-tell bias", () => {
  const tracks = [foundations, eilers, wood];
  const globalCounts = [0, 0, 0];
  let globalTotal = 0;
  let strictlyLongest = 0;

  for (const track of tracks) {
    const checks = track.flatMap((lesson) => lesson.checks);
    const counts = [0, 0, 0];
    let maxRun = 0;
    let currentRun = 0;
    let prev = -1;

    for (const check of checks) {
      assert.equal(check.options.length, 3);
      counts[check.answer] += 1;
      globalCounts[check.answer] += 1;
      globalTotal += 1;

      currentRun = check.answer === prev ? currentRun + 1 : 1;
      prev = check.answer;
      maxRun = Math.max(maxRun, currentRun);

      const ansLen = check.options[check.answer].length;
      const maxDistractorLen = Math.max(
        ...check.options.filter((_, idx) => idx !== check.answer).map((opt) => opt.length),
      );
      assert.ok(
        ansLen / maxDistractorLen <= 1.5,
        `answer too long relative to distractors in "${check.question}"`,
      );
      if (ansLen > maxDistractorLen) strictlyLongest += 1;
    }

    assert.ok(maxRun <= 2, `consecutive identical answer run ${maxRun} exceeded 2`);
    const floorCount = Math.floor(checks.length / 3) - 1;
    const ceilCount = Math.ceil(checks.length / 3) + 1;
    for (const c of counts) {
      assert.ok(c >= floorCount && c <= ceilCount, `imbalanced per-track counts: ${counts}`);
    }
  }

  for (const c of globalCounts) {
    assert.ok(
      Math.abs(c / globalTotal - 1 / 3) <= 0.10,
      `imbalanced global counts: ${globalCounts}`,
    );
  }
  assert.ok(
    strictlyLongest / globalTotal <= 1 / 3 + 0.12,
    `strictly longest answer rate too high: ${strictlyLongest}/${globalTotal}`,
  );
});

test("second differences charge curvature but leave a straight line unchanged", () => {
  const secondDifference = [[1, -2, 1]];
  assert.equal(differencePenaltyNorm(secondDifference, [1, 2, 3]), 0);
  assert.equal(differencePenaltyNorm(secondDifference, [1, 2, 4]), 1);
});

test("basisModel preserves exact coefficients on initial render, dropdown switch, and reset", () => {
  const makeElement = (initialValue = "") => {
    const listeners = {};
    return {
      value: initialValue,
      innerHTML: "",
      addEventListener(type, fn) {
        (listeners[type] ||= []).push(fn);
      },
      trigger(type) {
        for (const fn of listeners[type] || []) fn();
      },
    };
  };
  const elements = {
    "#basis-index": makeElement("0"),
    "#basis-coefficient": makeElement("0.5"),
    "#basis-coefficient-output": makeElement(""),
    "#reset-basis": makeElement(""),
    ".plot-slot": makeElement(""),
  };
  const container = {
    innerHTML: "",
    querySelector(selector) {
      return elements[selector] || null;
    },
  };
  const exactCoefs = [0.528, -0.371];
  const data = {
    dataset: { x: [0, 1], y: [0.528, -0.371] },
    states: {
      basis: {
        grid: [0, 1],
        columns: [[1, 0], [0, 1]],
        coefficients: [...exactCoefs],
      },
    },
  };
  mountVisual(container, { kind: "basis" }, data);
  // Exact 0.528 (not snapped to 0.55) -> output shows 0.53 and SVG <path> contains 0.528
  assert.equal(elements["#basis-coefficient-output"].value, "0.53");

  // Switching dropdown without dragging slider must preserve exact -0.371
  elements["#basis-index"].value = "1";
  elements["#basis-index"].trigger("change");
  assert.equal(elements["#basis-coefficient-output"].value, "-0.37");
  assert.equal(Number(elements["#basis-coefficient"].value), -0.371);

  // Dragging slider updates selected coefficient, and reset restores exact -0.371
  elements["#basis-coefficient"].value = "1.25";
  elements["#basis-coefficient"].trigger("input");
  assert.equal(elements["#basis-coefficient-output"].value, "1.25");
  elements["#reset-basis"].trigger("click");
  assert.equal(Number(elements["#basis-coefficient"].value), -0.371);
  assert.equal(elements["#basis-coefficient-output"].value, "-0.37");
});

test("copy-code click handler captures button before await", async () => {
  const { readFileSync } = await import("node:fs");
  const source = readFileSync(
    new URL("../docs/_extra/dashboard/app.mjs", import.meta.url),
    "utf8",
  );
  const match = source.match(
    /getElementById\("copy-code"\)\?\.addEventListener\("click",\s*(async\s*\(event\)\s*=>\s*\{[\s\S]*?\n\s*\})\);/,
  );
  assert.ok(match, "Could not locate copy-code click listener in app.mjs");
  assert.ok(
    !match[1].slice(match[1].indexOf("await")).includes("event.currentTarget"),
    "copy-code handler must not read event.currentTarget after await",
  );

  const runWith = async (writeText) => {
    const button = { textContent: "Copy" };
    const event = { currentTarget: button };
    const fn = new Function(
      "lesson",
      "navigator",
      `return (${match[1]});`,
    )({ code: "print(1)" }, { clipboard: { writeText } });
    const promise = fn(event);
    event.currentTarget = null;
    await promise;
    return button.textContent;
  };

  assert.equal(await runWith(() => Promise.resolve()), "Copied");
  assert.equal(await runWith(() => Promise.reject(new Error("denied"))), "Select code above");
});

test("fitExplorer shows n·RSS for gcv, hides it for score, and plots auto λ* at optimum.lam", () => {
  const makeElement = (initialValue = "") => {
    const listeners = {};
    return {
      value: initialValue,
      innerHTML: "",
      addEventListener(type, fn) {
        (listeners[type] ||= []).push(fn);
      },
      trigger(type) {
        for (const fn of listeners[type] || []) fn();
      },
    };
  };
  const runFit = (criterion, criterionLabel) => {
    const elements = {
      "#fit-index": makeElement("0"),
      "#fit-index-output": makeElement(""),
      "#jump-auto": makeElement(""),
      "#fit-metrics": makeElement(""),
      ".fit-slot": makeElement(""),
      ".score-slot": makeElement(""),
    };
    const container = {
      innerHTML: "",
      querySelector(selector) {
        return elements[selector] || null;
      },
      querySelectorAll() {
        return [];
      },
    };
    const data = {
      dataset: { x: [0, 0.5, 1], y: [0, 1, 0] },
      states: {
        optimum: { lam: 2.0, gcv: 0.25, score: 1.5, k: 8 },
        diagnostics: { grid: [0, 0.5, 1] },
        fits: [
          { lam: 0.1, edf: 5.0, gcv: 0.5, score: 2.0, rss: 0.4, k: 8, prediction: [0, 0.8, 0] },
          { lam: 1.0, edf: 3.0, gcv: 0.3, score: 1.6, rss: 0.5, k: 8, prediction: [0, 0.9, 0] },
          { lam: 10.0, edf: 2.0, gcv: 0.4, score: 1.8, rss: 0.7, k: 8, prediction: [0, 0.5, 0] },
        ],
      },
    };
    mountVisual(container, { kind: "fit-explorer", stateKey: "fits", criterion, criterionLabel, filterK: true }, data);
    return elements;
  };
  const gcvEl = runFit("gcv", "GCV");
  assert.ok(gcvEl["#fit-metrics"].innerHTML.includes("n·RSS"));
  const scoreEl = runFit("score", "REML");
  assert.ok(!scoreEl["#fit-metrics"].innerHTML.includes("n·RSS"));
  const lineMatch = scoreEl[".score-slot"].innerHTML.match(/<line x1="([\d.]+)" y1="48" x2="([\d.]+)"[^>]*stroke="var\(--success\)"/);
  assert.ok(lineMatch, "Missing auto λ* dashed vertical line");
  const expectedX = 48 + ((Math.log10(2.0) - (-1)) / 2) * (620 - 96);
  assert.ok(Math.abs(Number(lineMatch[1]) - expectedX) < 0.5);

  // When optimum.lam <= 0 on a log-scaled x-axis, fall back to autoIndex without NaN/Infinity
  const zeroOptEl = (() => {
    const elements = {
      "#fit-index": makeElement("0"),
      "#fit-index-output": makeElement(""),
      "#jump-auto": makeElement(""),
      "#fit-metrics": makeElement(""),
      ".fit-slot": makeElement(""),
      ".score-slot": makeElement(""),
    };
    const container = {
      innerHTML: "",
      querySelector(selector) {
        return elements[selector] || null;
      },
      querySelectorAll() {
        return [];
      },
    };
    const data = {
      dataset: { x: [0, 0.5, 1], y: [0, 1, 0] },
      states: {
        optimum: { lam: 0.0, gcv: 0.25, score: 1.5, k: 8 },
        diagnostics: { grid: [0, 0.5, 1] },
        fits: [
          { lam: 0.1, edf: 5.0, gcv: 0.5, score: 2.0, rss: 0.4, k: 8, prediction: [0, 0.8, 0] },
          { lam: 1.0, edf: 3.0, gcv: 0.3, score: 1.6, rss: 0.5, k: 8, prediction: [0, 0.9, 0] },
          { lam: 10.0, edf: 2.0, gcv: 0.4, score: 1.8, rss: 0.7, k: 8, prediction: [0, 0.5, 0] },
        ],
      },
    };
    mountVisual(container, { kind: "fit-explorer", stateKey: "fits", criterion: "gcv", criterionLabel: "GCV", filterK: true }, data);
    return elements[".score-slot"].innerHTML;
  })();
  assert.ok(!zeroOptEl.includes("NaN") && !zeroOptEl.includes("Infinity"));
  const fallbackMatch = zeroOptEl.match(/<line x1="([\d.]+)" y1="48" x2="([\d.]+)"[^>]*stroke="var\(--success\)"/);
  assert.ok(fallbackMatch && Math.abs(Number(fallbackMatch[1]) - (48 + 0.5 * (620 - 96))) < 0.5);
});

test("toggle-complete click listener updates checks-solved-count in both directions", async () => {
  const { readFileSync } = await import("node:fs");
  const source = readFileSync(
    new URL("../docs/_extra/dashboard/app.mjs", import.meta.url),
    "utf8",
  );
  const match = source.match(
    /getElementById\("toggle-complete"\)\?\.addEventListener\("click",\s*(\(\)\s*=>\s*\{[\s\S]*?\n\s*\})\);/,
  );
  assert.ok(match, "Could not locate toggle-complete click listener in app.mjs");
  let completed = [];
  const solvedPill = { textContent: "0 of 3 solved" };
  const solvedChecks = new Set();
  const lesson = { id: "intro", checks: [{}, {}, {}] };
  const fn = new Function(
    "validDoneIds",
    "lessons",
    "browserProgress",
    "guide",
    "lesson",
    "solvedChecks",
    "document",
    "setLessonCompleted",
    `return (${match[1]});`,
  )(
    (_l, ids) => ids,
    [lesson],
    () => ({ completed: { foundations: completed } }),
    "foundations",
    lesson,
    solvedChecks,
    { getElementById: (id) => (id === "checks-solved-count" ? solvedPill : null) },
    (mark) => { completed = mark ? [lesson.id] : []; },
  );
  fn();
  assert.equal(solvedPill.textContent, "3 of 3 solved");
  assert.equal(solvedChecks.size, 3);
  fn();
  assert.equal(solvedPill.textContent, "0 of 3 solved");
  assert.equal(solvedChecks.size, 0);
});
