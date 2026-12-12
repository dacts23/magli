# Interactive Learning Dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Clean up magli's documentation and ship a standalone beginner-friendly interactive dashboard with separate Eilers and Wood learning guides.

**Architecture:** Keep Sphinx/Furo for reference documentation and deploy a custom static HTML/CSS/JavaScript application from `docs/_extra/dashboard/` to `/dashboard/`. Generate numerical teaching states with magli into committed JSON; keep browser logic focused on navigation, visualization, and small instructional calculations.

**Tech Stack:** Sphinx, Furo, MathJax, HTML, CSS, SVG, JavaScript modules, Python, NumPy, pytest, Node.js built-in tests.

**Spec:** `docs/superpowers/specs/2026-12-11-interactive-learning-dashboard-design.md`

## Global Constraints

- No estimated completion times and no side-by-side backend comparison.
- No frontend framework, application server, arbitrary Python execution, or JavaScript port of magli's solvers.
- Assume no prior regression or linear algebra knowledge.
- Keep the existing library implementation and unrelated working-tree changes untouched.
- Every lesson needs a visual, plain-language equation explanation, magli code, and a comprehension check.
- Support keyboard use, mobile layouts, light/dark themes, and reduced motion.

## Review Focus

- Deep links and relative assets must work under `/magli/dashboard/`, not only at a domain root; pin with routing/static tests in Tasks 3 and 6.
- Disabled JavaScript or unavailable MathJax must leave readable lesson text; pin with static content and browser checks in Tasks 4–6.
- Stored progress may be absent or malformed and must fall back safely; pin with state tests in Task 3.
- Generated numerical states must be finite and the selected Eilers candidate must minimize the supplied GCV values; pin in Task 2.
- Mobile and dark-mode content must not overflow or lose plot/equation contrast; pin with browser checks in Task 6.

---

### Task 1: Documentation correctness, readability, comparison removal, and Furo rendering

**Files:**
- Modify: `docs/conf.py`, `docs/_static/custom.css`, `docs/index.rst`, `docs/math.rst`, `docs/math/foundations.rst`, `docs/math/eilers.rst`, `docs/math/wood.rst`, `docs/api.rst`, `docs/quickstart.rst`, `docs/gridsearch.rst`, `docs/constraints.rst`, `docs/examples.rst`, `README.md`
- Delete: `docs/math/comparison.rst`
- Delete if orphaned: `docs/_static/images/eilers_vs_wood_comparison.png`

**Interfaces:** Produces warning-free reference documentation and leaves dashboard link insertion for Task 6.

- [ ] Build the current docs with `sphinx-build -b html -W --keep-going docs docs/_build/html`; record existing failures as the baseline.
- [ ] Remove the comparison chapter, its toctree/guide/reference entries, the API comparison table, and the README Part IV documentation link. Remove only the dedicated documentation comparison, not ordinary backend examples.
- [ ] Audit and correct RST code, math, links, headings, tables, and technically inaccurate claims against the current source. Fix the `docs/examples.rst` monotonic example indentation and convert the fragile constraint grid table to a readable list table.
- [ ] Improve readability with shorter paragraphs, clearer reading paths, consistent terminology, and prerequisite links without duplicating the forthcoming beginner lessons.
- [ ] Set distinct light/dark Pygments styles and add minimal Furo-variable CSS for overflow, tables, figures, captions, focus, and dark-mode image legibility.
- [ ] Rebuild with `sphinx-build -b html -W docs docs/_build/html`; expect success and no stale comparison references.

### Task 2: Verified numerical teaching data

**Files:**
- Create: `docs/generate_dashboard_data.py`
- Create: `docs/_extra/dashboard/data/foundations.json`, `eilers.json`, `wood.json`
- Test: `tests/test_dashboard_data.py`

**Interfaces:**
- Produces `generate_all() -> dict[str, dict]` and `main() -> None`; each guide JSON contains `dataset`, named `states`, and lesson-specific series keyed by stable IDs consumed by dashboard content.
- Eilers states cover basis counts and λ values with predictions, RSS, EDF, and GCV; Wood states cover fixed λ values and the fitted REML result with predictions and summary statistics.

- [ ] Write failing tests asserting deterministic generation, finite arrays, positive λ values, required guide/state keys, and an Eilers optimum that equals `min(gcv)` among generated candidates.
- [ ] Run `pytest tests/test_dashboard_data.py -q`; expect failure because the generator does not exist.
- [ ] Implement a small deterministic generator using public magli model APIs for fits and NumPy for elementary teaching matrices. Include asserts for penalized-fit identities and keep grids/prediction arrays compact.
- [ ] Run the generator and tests; expect deterministic JSON and passing assertions.

### Task 3: Standalone application shell, visual system, routing, and safe stored state

**Files:**
- Create: `docs/_extra/dashboard/index.html`, `dashboard.css`, `app.mjs`, `plots.mjs`
- Test: `tests/dashboard_app.test.mjs`

**Interfaces:**
- Produces hash routes `#/`, `#/foundations/<lesson-id>`, `#/eilers/<lesson-id>`, and `#/wood/<lesson-id>`.
- Exports pure `parseRoute(hash)`, `routeFor(guide, lessonId)`, and `readProgress(storage)` helpers; exports reusable SVG plot renderers consumed by all guides.
- Loads `data/*.json` relative to `index.html`; stores only theme and per-guide completed lesson IDs.

- [ ] Write Node tests for valid/invalid routes, relative route generation, and missing/malformed storage fallback; run `node --test tests/dashboard_app.test.mjs` and expect failure.
- [ ] Implement the polished responsive shell, guide landing page, lesson navigation, theme toggle, previous/next controls, local progress, accessible SVG helpers, and reduced-motion styles.
- [ ] Add a readable no-JavaScript fallback and MathJax initialization that does not block lesson text.
- [ ] Run Node tests and syntax checks; expect passing tests.

### Task 4: Shared foundations lessons and interactions

**Files:**
- Create: `docs/_extra/dashboard/content/foundations.mjs`
- Modify: `docs/_extra/dashboard/app.mjs`, `plots.mjs` only for shared renderer needs
- Test: `tests/dashboard_app.test.mjs`

**Interfaces:** Exports an ordered foundations lesson array whose IDs match the generated foundations JSON and the common lesson renderer.

- [ ] Add content-invariant tests requiring unique IDs, ordered lessons, visual/explanation/equation/code/check fields, and no time estimates.
- [ ] Implement the six approved foundations lessons with interactive residuals, slope/intercept least squares, vector/matrix weighted sums, projection and normal equations, conditioning intuition, and weighted basis sums.
- [ ] Run Node tests; expect all content and routing tests to pass.

### Task 5: Dedicated Eilers and Wood guides

**Files:**
- Create: `docs/_extra/dashboard/content/eilers.mjs`, `wood.mjs`
- Modify: `docs/_extra/dashboard/app.mjs`, `plots.mjs` only for shared renderer needs
- Test: `tests/dashboard_app.test.mjs`

**Interfaces:** Export ordered Eilers and Wood lesson arrays using the Task 2 state IDs and common lesson renderer.

- [ ] Extend content-invariant tests to both guides, including all eight approved lessons per guide and the absence of backend-comparison content.
- [ ] Implement Eilers B-spline, penalty, augmented SVD, EDF/GCV, grid-search, constraints/weights, and diagnostics interactions using generated states.
- [ ] Implement Wood basis/penalty, null-space, centering, QR/Cholesky, REML/GCV path, covariance/F-test, and diagnostics interactions using generated states.
- [ ] Run Node tests and the Task 2 numerical tests; expect all to pass.

### Task 6: Documentation integration, browser verification, and final checks

**Files:**
- Modify: `docs/conf.py`, `docs/index.rst`, `docs/quickstart.rst`, `docs/math.rst`, `docs/examples.rst`, `README.md`
- Modify if needed: `.github/workflows/test.yml` to run the Node content/routing tests when Node is available
- Modify: generated graph outputs via `graphify update .`

**Interfaces:** Publishes the standalone app at `dashboard/index.html` within the existing GitHub Pages artifact.

- [ ] Add `html_extra_path = ["_extra"]` and relative dashboard links from the agreed documentation entry points and README.
- [ ] Build with `sphinx-build -b html -W docs docs/_build/html`; verify `docs/_build/html/dashboard/index.html` exists and the Sphinx homepage remains intact.
- [ ] Browser-smoke-test every guide, all controls, direct links, browser back/forward, malformed/empty stored state, console errors, keyboard operation, reduced motion, light/dark themes, and narrow mobile widths. Fix defects and rerun affected checks.
- [ ] Run `node --test tests/dashboard_app.test.mjs`, `pytest`, and the warning-free Sphinx build; all must pass.
- [ ] Run `graphify update .` and inspect the final diff for unintended changes or remaining comparison references.
