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

test("routeFor creates relative deep links and parseRoute rejects invalid paths", () => {
  assert.equal(routeFor("foundations", "least squares"), "#/foundations/least%20squares");
  assert.equal(routeFor("unknown", "x"), "#/");
  for (const hash of ["#/wood", "#/unknown/x", "#/wood/a/b", "#/wood/%E0%A4%A"]) {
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

test("readProgress sanitizes theme and completed lesson IDs", () => {
  const saved = JSON.stringify({
    theme: "dark",
    completed: { eilers: ["splines", 4, "gcv"], wood: "invalid" },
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
  check: {
    question: "What is y?",
    options: ["Response", "Noise"],
    answer: 0,
    explanation: "y is the response.",
  },
};

test("validateLessons accepts complete ordered content", () => {
  assert.deepEqual(validateLessons([validLesson]), []);
});

test("validateLessons rejects duplicate IDs, missing teaching elements, and time estimates", () => {
  const incomplete = { ...validLesson, id: "duplicate", code: "" };
  const timed = { ...validLesson, id: "timed", lead: "Takes 5 minutes" };
  const errors = validateLessons([validLesson, incomplete, incomplete, timed]);
  assert.ok(errors.some((error) => error.includes("duplicate")));
  assert.ok(errors.some((error) => error.includes("code")));
  assert.ok(errors.some((error) => error.includes("time estimate")));
});

test("foundations teaches the approved beginner sequence with complete lessons", () => {
  assert.deepEqual(foundations.map((lesson) => lesson.id), [
    "data", "regression", "vectors", "least-squares", "stability", "basis",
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
    "workflow", "splines", "penalty", "svd", "gcv", "grid-search", "constraints", "diagnostics",
  ]);
  assert.deepEqual(wood.map((lesson) => lesson.id), [
    "workflow", "basis", "null-space", "centering", "cholesky", "reml", "inference", "diagnostics",
  ]);
  for (const lessons of [eilers, wood]) {
    assert.deepEqual(validateLessons(lessons), []);
    for (const lesson of lessons) {
      assert.ok(SUPPORTED_VISUALS.has(lesson.visual.kind), lesson.visual.kind);
    }
  }
  assert.ok(!JSON.stringify([eilers, wood]).toLowerCase().includes("backend comparison"));
});

test("second differences charge curvature but leave a straight line unchanged", () => {
  const secondDifference = [[1, -2, 1]];
  assert.equal(differencePenaltyNorm(secondDifference, [1, 2, 3]), 0);
  assert.equal(differencePenaltyNorm(secondDifference, [1, 2, 4]), 1);
});
