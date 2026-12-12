export const SUPPORTED_VISUALS = new Set([
  "scatter", "mean-model", "regression", "matrix", "projection", "conditioning", "basis",
  "workflow", "eilers-basis", "penalty", "solver", "fit-explorer", "grid-search",
  "constraints", "diagnostics", "wood-basis", "null-space", "centering", "inference",
]);

function extent(values) {
  const min = Math.min(...values);
  const max = Math.max(...values);
  return min === max ? [min - 1, max + 1] : [min, max];
}

export function linePath(points, xDomain, yDomain, width = 620, height = 310, padding = 42) {
  if (!points.length) return "";
  const sx = (x) => padding + ((x - xDomain[0]) / (xDomain[1] - xDomain[0])) * (width - 2 * padding);
  const sy = (y) => height - padding - ((y - yDomain[0]) / (yDomain[1] - yDomain[0])) * (height - 2 * padding);
  return points.map((point, index) => `${index ? "L" : "M"}${sx(point.x).toFixed(2)},${sy(point.y).toFixed(2)}`).join(" ");
}

export function leastSquares(x, y) {
  if (!x.length) return { intercept: 0, slope: 0 };
  const meanX = x.reduce((sum, value) => sum + value, 0) / x.length;
  const meanY = y.reduce((sum, value) => sum + value, 0) / y.length;
  const denominator = x.reduce((sum, value) => sum + (value - meanX) ** 2, 0);
  const slope = denominator === 0 ? 0 : x.reduce((sum, value, index) => sum + (value - meanX) * (y[index] - meanY), 0) / denominator;
  return { intercept: meanY - slope * meanX, slope };
}

export function sumSquaredErrors(x, y, intercept, slope) {
  return x.reduce((sum, value, index) => sum + (y[index] - intercept - slope * value) ** 2, 0);
}

function scatterSvg({ x, y, lines = [], residuals = false, basis = [], grid = null, labels = {} }) {
  const width = 620;
  const height = 310;
  const padding = 42;
  const basisColumns = grid && basis.length === grid.length
    ? basis[0].map((_, column) => basis.map((row) => row[column]))
    : basis;
  const allX = [...x, ...(grid || [])];
  const allY = [...y, ...lines.flatMap((line) => line.values), ...basisColumns.flat()];
  const xDomain = extent(allX);
  const yDomain = extent(allY);
  const sx = (value) => padding + ((value - xDomain[0]) / (xDomain[1] - xDomain[0])) * (width - 2 * padding);
  const sy = (value) => height - padding - ((value - yDomain[0]) / (yDomain[1] - yDomain[0])) * (height - 2 * padding);
  const horizontal = [0.2, 0.4, 0.6, 0.8].map((fraction) => {
    const py = padding + fraction * (height - 2 * padding);
    return `<line class="grid-line" x1="${padding}" y1="${py}" x2="${width - padding}" y2="${py}"/>`;
  }).join("");
  const points = x.map((value, index) => {
    const residual = residuals && lines[0] ? `<line class="residual-line" x1="${sx(value)}" y1="${sy(y[index])}" x2="${sx(value)}" y2="${sy(lines[0].values[index])}"/>` : "";
    return `${residual}<circle class="data-point" cx="${sx(value)}" cy="${sy(y[index])}" r="4"><title>x=${value.toFixed(3)}, y=${y[index].toFixed(3)}</title></circle>`;
  }).join("");
  const curves = lines.map((line) => `<path d="${linePath((line.grid || grid || x).map((gx, i) => ({ x: gx, y: line.values[i] })), xDomain, yDomain)}" fill="none" class="${line.className || "fit-line"}" stroke-width="${line.width || 4}" stroke-linecap="round" ${line.dash ? `stroke-dasharray="${line.dash}"` : ""}/>`).join("");
  const basisCurves = grid ? basisColumns.map((column) => `<path d="${linePath(grid.map((gx, i) => ({ x: gx, y: column[i] })), xDomain, yDomain)}" fill="none" class="basis-line" stroke-width="3"/>`).join("") : "";
  return `<svg class="plot" viewBox="0 0 ${width} ${height}" role="img" aria-label="${labels.aria || "Observations and fitted curves"}">
    <rect x="${padding}" y="${padding}" width="${width - 2 * padding}" height="${height - 2 * padding}" fill="none" class="axis"/>
    ${horizontal}${basisCurves}${curves}${points}
    <text x="${width / 2}" y="${height - 5}" text-anchor="middle">${labels.x || "input x"}</text>
    <text x="13" y="${height / 2}" text-anchor="middle" transform="rotate(-90 13 ${height / 2})">${labels.y || "response y"}</text>
  </svg>`;
}

function emptySvg(message) {
  return `<svg class="plot" viewBox="0 0 620 220" role="img" aria-label="${message}"><text x="310" y="110" text-anchor="middle">${message}</text></svg>`;
}

function metric(label, value, id = "") {
  return `<div class="metric"><small>${label}</small><strong ${id ? `id="${id}"` : ""}>${typeof value === "number" ? value.toPrecision(4) : value}</strong></div>`;
}

function rangeControl(id, label, min, max, step, value) {
  return `<label for="${id}">${label}<output id="${id}-output">${value}</output></label><input id="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${value}">`;
}

function meanModel(container, data) {
  const { x, y } = data.dataset;
  const mean = y.reduce((sum, value) => sum + value, 0) / y.length;
  const prediction = x.map(() => mean);
  container.innerHTML = `<div class="plot-slot"></div><div class="control-panel"><label class="check-option"><input id="show-residuals" type="checkbox">Show residual gaps</label><div class="metric-row">${metric("prediction", mean.toFixed(3))}${metric("observations", x.length)}${metric("RSS", sumSquaredErrors(x, y, mean, 0).toFixed(3))}</div></div>`;
  const draw = () => {
    const residuals = container.querySelector("#show-residuals").checked;
    container.querySelector(".plot-slot").innerHTML = scatterSvg({ x, y, lines: [{ values: prediction }], residuals });
  };
  container.querySelector("#show-residuals").addEventListener("change", draw);
  draw();
}

function regressionModel(container, data) {
  const { x, y } = data.dataset;
  const best = leastSquares(x, y);
  container.innerHTML = `<div class="plot-slot"></div><div class="control-panel">${rangeControl("intercept", "Intercept β₀", -2, 2, .05, 0)}${rangeControl("slope", "Slope β₁", -3, 3, .05, 0)}<label class="check-option"><input id="show-residuals" type="checkbox" checked>Show residuals</label><button class="button secondary" id="best-line" type="button">Use least-squares coefficients</button><div class="metric-row">${metric("RSS", 0, "rss-value")}${metric("best β₀", best.intercept.toFixed(3))}${metric("best β₁", best.slope.toFixed(3))}</div></div>`;
  const interceptInput = container.querySelector("#intercept");
  const slopeInput = container.querySelector("#slope");
  const draw = () => {
    const intercept = Number(interceptInput.value);
    const slope = Number(slopeInput.value);
    container.querySelector("#intercept-output").value = intercept.toFixed(2);
    container.querySelector("#slope-output").value = slope.toFixed(2);
    container.querySelector("#rss-value").textContent = sumSquaredErrors(x, y, intercept, slope).toFixed(3);
    const values = x.map((value) => intercept + slope * value);
    container.querySelector(".plot-slot").innerHTML = scatterSvg({ x, y, lines: [{ values }], residuals: container.querySelector("#show-residuals").checked });
  };
  for (const selector of ["#intercept", "#slope", "#show-residuals"]) container.querySelector(selector).addEventListener("input", draw);
  container.querySelector("#best-line").addEventListener("click", () => {
    interceptInput.value = best.intercept;
    slopeInput.value = best.slope;
    draw();
  });
  draw();
}

function matrixModel(container, data) {
  const projection = data.states.projection;
  const X = projection.matrix.slice(0, 4);
  container.innerHTML = `<div class="matrix-wrap" id="matrix-output"></div><div class="control-panel">${rangeControl("beta0", "Intercept β₀", -2, 2, .1, 0)}${rangeControl("beta1", "Slope β₁", -3, 3, .1, 0)}<div id="prediction-output"></div></div>`;
  const draw = () => {
    const beta = [Number(container.querySelector("#beta0").value), Number(container.querySelector("#beta1").value)];
    container.querySelector("#beta0-output").value = beta[0].toFixed(1);
    container.querySelector("#beta1-output").value = beta[1].toFixed(1);
    const predictions = X.map((row) => row[0] * beta[0] + row[1] * beta[1]);
    container.querySelector("#matrix-output").innerHTML = `<p><strong>X</strong></p>${matrixTable(X, "Design matrix X")}`;
    container.querySelector("#prediction-output").innerHTML = `<p><strong>Xβ = predictions</strong></p>${matrixTable(predictions.map((value) => [value]), "Prediction vector")}`;
  };
  container.querySelector("#beta0").addEventListener("input", draw);
  container.querySelector("#beta1").addEventListener("input", draw);
  draw();
}

function projectionModel(container, data) {
  const state = data.states.projection;
  let projected = false;
  container.innerHTML = `<div class="control-panel"><button class="button secondary" id="project-button" type="button">Project onto the column space</button><div class="metric-row" id="projection-metrics"></div></div><div id="projection-tables"></div>`;
  const draw = () => {
    const beta = projected ? state.coefficients : [0, 0];
    const fitted = state.matrix.map((row) => row[0] * beta[0] + row[1] * beta[1]);
    const residual = state.y.map((value, index) => value - fitted[index]);
    const orthogonality = [0, 1].map((column) => state.matrix.reduce((sum, row, index) => sum + row[column] * residual[index], 0));
    container.querySelector("#projection-metrics").innerHTML = `${metric("β₀", beta[0].toFixed(3))}${metric("β₁", beta[1].toFixed(3))}${metric("max |Xᵀr|", Math.max(...orthogonality.map(Math.abs)).toExponential(2))}`;
    container.querySelector("#projection-tables").innerHTML = `<div class="lesson-details"><div><p><strong>Residual vector</strong></p>${matrixTable(residual.map((value) => [value]), "Residuals")}</div><div><p><strong>Xᵀr</strong></p>${matrixTable(orthogonality.map((value) => [value]), "Orthogonality conditions")}</div></div>`;
    container.querySelector("#project-button").textContent = projected ? "Return to zero coefficients" : "Project onto the column space";
  };
  container.querySelector("#project-button").addEventListener("click", () => { projected = !projected; draw(); });
  draw();
}

function symmetricEigen2(matrix) {
  const [[a, b], [c, d]] = matrix;
  const discriminant = Math.sqrt((a - d) ** 2 + 4 * b * c);
  return [(a + d + discriminant) / 2, Math.max((a + d - discriminant) / 2, Number.MIN_VALUE)];
}

function conditioningModel(container) {
  const x = [-1, -.6, -.2, .2, .6, 1];
  container.innerHTML = `<div id="condition-matrix"></div><div class="control-panel">${rangeControl("delta", "log₁₀(column difference δ)", -6, 0, 1, 0)}<div class="metric-row" id="condition-metrics"></div></div>`;
  const draw = () => {
    const exponent = Number(container.querySelector("#delta").value);
    const delta = 10 ** exponent;
    container.querySelector("#delta-output").value = delta.toExponential(0);
    const X = x.map((value) => [value, value + delta]);
    const XtX = [[0, 0], [0, 0]];
    for (let a = 0; a < 2; a += 1) for (let b = 0; b < 2; b += 1) XtX[a][b] = X.reduce((sum, row) => sum + row[a] * row[b], 0);
    const eigen = symmetricEigen2(XtX);
    const normalCondition = eigen[0] / eigen[1];
    container.querySelector("#condition-matrix").innerHTML = matrixTable(X, "Two nearly duplicated design columns");
    container.querySelector("#condition-metrics").innerHTML = `${metric("δ", delta.toExponential(1))}${metric("κ(X)", Math.sqrt(normalCondition).toExponential(2))}${metric("κ(XᵀX)", normalCondition.toExponential(2))}`;
  };
  container.querySelector("#delta").addEventListener("input", draw);
  draw();
}

function basisModel(container, data) {
  const state = data.states.basis;
  const coefficients = [...state.coefficients];
  const { x, y } = data.dataset;
  container.innerHTML = `<div class="plot-slot"></div><div class="control-panel"><label for="basis-index">Basis function to adjust</label><select id="basis-index">${coefficients.map((_, index) => `<option value="${index}">B${index + 1}(x)</option>`).join("")}</select>${rangeControl("basis-coefficient", "Coefficient β", -2, 2, .05, coefficients[0])}<button class="button secondary" id="reset-basis" type="button">Restore generated coefficients</button></div>`;
  const select = container.querySelector("#basis-index");
  const slider = container.querySelector("#basis-coefficient");
  const draw = () => {
    const selected = Number(select.value);
    coefficients[selected] = Number(slider.value);
    container.querySelector("#basis-coefficient-output").value = coefficients[selected].toFixed(2);
    const prediction = state.grid.map((_, row) => state.columns[row].reduce((sum, value, column) => sum + value * coefficients[column], 0));
    container.querySelector(".plot-slot").innerHTML = scatterSvg({ x, y, grid: state.grid, basis: state.columns, lines: [{ values: prediction, grid: state.grid }] });
  };
  select.addEventListener("change", () => { slider.value = coefficients[Number(select.value)]; draw(); });
  slider.addEventListener("input", draw);
  container.querySelector("#reset-basis").addEventListener("click", () => {
    state.coefficients.forEach((value, index) => { coefficients[index] = value; });
    slider.value = coefficients[Number(select.value)];
    draw();
  });
  draw();
}

export function differencePenaltyNorm(difference, coefficients) {
  return Math.sqrt(difference.reduce((total, row) => {
    const value = row.reduce((sum, coefficient, index) => sum + coefficient * coefficients[index], 0);
    return total + value ** 2;
  }, 0));
}

function curveSvg({ x, y, selectedIndex = 0, xLabel = "λ", yLabel = "score", logX = true }) {
  const width = 620;
  const height = 260;
  const padding = 48;
  const transformed = logX ? x.map(Math.log10) : [...x];
  const xDomain = extent(transformed);
  const yDomain = extent(y);
  const points = transformed.map((value, index) => ({ x: value, y: y[index] }));
  const sx = (value) => padding + ((value - xDomain[0]) / (xDomain[1] - xDomain[0])) * (width - 2 * padding);
  const sy = (value) => height - padding - ((value - yDomain[0]) / (yDomain[1] - yDomain[0])) * (height - 2 * padding);
  return `<svg class="plot" viewBox="0 0 ${width} ${height}" role="img" aria-label="${yLabel} across ${xLabel}">
    <rect x="${padding}" y="${padding}" width="${width - 2 * padding}" height="${height - 2 * padding}" fill="none" class="axis"/>
    <path d="${linePath(points, xDomain, yDomain, width, height, padding)}" fill="none" class="fit-line" stroke-width="3"/>
    ${points.map((point, index) => `<circle cx="${sx(point.x)}" cy="${sy(point.y)}" r="${index === selectedIndex ? 7 : 3}" fill="${index === selectedIndex ? "var(--accent)" : "var(--brand)"}"><title>λ=${x[index].toExponential(2)}, ${yLabel}=${y[index].toPrecision(5)}</title></circle>`).join("")}
    <text x="${width / 2}" y="${height - 6}" text-anchor="middle">${logX ? "log₁₀(" : ""}${xLabel}${logX ? ")" : ""}</text>
    <text x="14" y="${height / 2}" text-anchor="middle" transform="rotate(-90 14 ${height / 2})">${yLabel}</text>
  </svg>`;
}

function intervalPlot(data, state, predictionIntervals = false) {
  const lower = predictionIntervals ? state.prediction_lower : state.lower;
  const upper = predictionIntervals ? state.prediction_upper : state.upper;
  return scatterSvg({
    x: data.dataset.x,
    y: data.dataset.y,
    grid: state.grid,
    lines: [
      { values: upper, grid: state.grid, className: "truth-line", dash: "7 5", width: 2 },
      { values: lower, grid: state.grid, className: "truth-line", dash: "7 5", width: 2 },
      { values: state.prediction, grid: state.grid },
    ],
  });
}

function workflowModel(container, visual) {
  container.innerHTML = `<div class="workflow-nav">${visual.steps.map((step, index) => `<button class="button secondary" type="button" data-step="${index}" aria-pressed="${index === 0}">${step.label}</button>`).join("")}</div><div class="workflow-detail" role="status"></div>`;
  const draw = (index) => {
    const step = visual.steps[index];
    container.querySelectorAll("[data-step]").forEach((button) => button.setAttribute("aria-pressed", Number(button.dataset.step) === index));
    container.querySelector(".workflow-detail").innerHTML = `<h3>${step.title}</h3><p>${step.text}</p>`;
  };
  container.querySelectorAll("[data-step]").forEach((button) => button.addEventListener("click", () => draw(Number(button.dataset.step))));
  draw(0);
}

function fitExplorer(container, data, visual) {
  const optimum = data.states.optimum;
  const states = visual.filterK ? data.states[visual.stateKey].filter((state) => state.k === optimum.k) : data.states[visual.stateKey];
  container.innerHTML = `<div class="plot-pair"><div class="fit-slot"></div><div class="score-slot"></div></div><div class="control-panel">${rangeControl("fit-index", "Candidate", 0, states.length - 1, 1, 0)}<div class="metric-row" id="fit-metrics"></div></div>`;
  const slider = container.querySelector("#fit-index");
  const draw = () => {
    const index = Number(slider.value);
    const state = states[index];
    slider.nextElementSibling;
    container.querySelector("#fit-index-output").value = `λ = ${state.lam.toExponential(2)}`;
    container.querySelector(".fit-slot").innerHTML = scatterSvg({ x: data.dataset.x, y: data.dataset.y, grid: data.states.diagnostics.grid, lines: [{ values: state.prediction, grid: data.states.diagnostics.grid }] });
    container.querySelector(".score-slot").innerHTML = curveSvg({ x: states.map((item) => item.lam), y: states.map((item) => item[visual.criterion]), selectedIndex: index, yLabel: visual.criterionLabel });
    container.querySelector("#fit-metrics").innerHTML = `${metric("λ", state.lam.toExponential(2))}${metric("EDF", state.edf.toFixed(3))}${metric(visual.criterionLabel, state[visual.criterion].toFixed(4))}${metric("RSS", state.rss.toFixed(4))}${metric("auto λ", optimum.lam.toExponential(2))}${metric("auto score", optimum[visual.criterion].toFixed(4))}`;
  };
  slider.addEventListener("input", draw);
  draw();
}

function penaltyModel(container, data) {
  container.innerHTML = `<details><summary>Inspect the second-difference matrix</summary>${matrixTable(data.states.penalty.difference, "Second-difference operator")}</details><div class="penalty-fit"></div>`;
  fitExplorer(container.querySelector(".penalty-fit"), data, { stateKey: "fits", criterion: "gcv", criterionLabel: "GCV", filterK: true });
}

function gridSearchModel(container, data) {
  const states = data.states.fits;
  const optimum = data.states.optimum;
  const ks = [...new Set(states.map((state) => state.k))];
  const lambdas = [...new Set(states.map((state) => state.lam))];
  const minGcv = Math.min(...states.map((state) => state.gcv));
  const maxGcv = Math.max(...states.map((state) => state.gcv));
  container.innerHTML = `<div class="matrix-wrap"><table class="grid-search-table" aria-label="GCV candidate grid"><thead><tr><th>K / λ</th>${lambdas.map((lam) => `<th>${lam.toExponential(0)}</th>`).join("")}</tr></thead><tbody>${ks.map((k) => `<tr><th>${k}</th>${lambdas.map((lam) => {
    const state = states.find((item) => item.k === k && item.lam === lam);
    const strength = 1 - (state.gcv - minGcv) / (maxGcv - minGcv || 1);
    return `<td><button type="button" data-state="${state.id}" class="${state.id === optimum.id ? "best-cell" : ""}" style="--strength:${strength.toFixed(3)}" title="K=${k}, λ=${lam.toExponential(2)}, GCV=${state.gcv.toFixed(5)}">${state.gcv.toFixed(3)}</button></td>`;
  }).join("")}</tr>`).join("")}</tbody></table></div><div class="plot-slot"></div><div class="metric-row" id="grid-metrics"></div>`;
  const draw = (id) => {
    const state = states.find((item) => item.id === id);
    container.querySelectorAll("[data-state]").forEach((button) => button.setAttribute("aria-pressed", button.dataset.state === id));
    container.querySelector(".plot-slot").innerHTML = scatterSvg({ x: data.dataset.x, y: data.dataset.y, grid: data.states.diagnostics.grid, lines: [{ values: state.prediction, grid: data.states.diagnostics.grid }] });
    container.querySelector("#grid-metrics").innerHTML = `${metric("K", state.k)}${metric("λ", state.lam.toExponential(2))}${metric("GCV", state.gcv.toFixed(4))}${metric("EDF", state.edf.toFixed(3))}${metric("RSS", state.rss.toFixed(4))}${metric("selected", state.id === optimum.id ? "optimum" : "candidate")}`;
  };
  container.querySelectorAll("[data-state]").forEach((button) => button.addEventListener("click", () => draw(button.dataset.state)));
  draw(optimum.id);
}

function solverModel(container, visual, data) {
  const state = data.states.solver;
  container.innerHTML = `<div class="solver-nav">${visual.steps.map((step, index) => `<button class="button secondary" type="button" data-step="${index}" aria-pressed="${index === 0}">${step.label}</button>`).join("")}</div><div class="solver-detail" role="status"></div><div class="solver-matrix"></div>`;
  const draw = (index) => {
    const step = visual.steps[index];
    container.querySelectorAll("[data-step]").forEach((button) => button.setAttribute("aria-pressed", Number(button.dataset.step) === index));
    container.querySelector(".solver-detail").innerHTML = `<h3>${step.title}</h3><p>${step.text}</p>`;
    const values = state[step.key];
    const matrix = Array.isArray(values[0]) ? values : values.map((value) => [value]);
    container.querySelector(".solver-matrix").innerHTML = matrixTable(matrix, step.title);
  };
  container.querySelectorAll("[data-step]").forEach((button) => button.addEventListener("click", () => draw(Number(button.dataset.step))));
  draw(0);
}

function woodBasisModel(container, data) {
  const state = data.states.basis;
  const names = Object.keys(state.families);
  container.innerHTML = `<div class="plot-slot"></div><div class="control-panel"><label for="basis-family">Basis family</label><select id="basis-family">${names.map((name) => `<option value="${name}">${name}</option>`).join("")}</select><div class="metric-row" id="family-metrics"></div></div>`;
  const select = container.querySelector("#basis-family");
  const draw = () => {
    const family = state.families[select.value];
    container.querySelector(".plot-slot").innerHTML = scatterSvg({ x: data.dataset.x, y: data.dataset.y, grid: state.grid, lines: [{ values: family.prediction, grid: state.grid }] });
    container.querySelector("#family-metrics").innerHTML = `${metric("basis", select.value)}${metric("EDF", family.edf.toFixed(3))}${metric("k", 8)}`;
  };
  select.addEventListener("change", draw);
  draw();
}

function nullSpaceModel(container, data) {
  const D = data.states.penalty.difference;
  const size = D[0].length;
  const vectors = {
    constant: Array(size).fill(1),
    linear: Array.from({ length: size }, (_, index) => index),
    curved: Array.from({ length: size }, (_, index) => index ** 2),
  };
  container.innerHTML = `<div class="solver-nav">${Object.keys(vectors).map((name) => `<button class="button secondary" type="button" data-vector="${name}">${name}</button>`).join("")}</div><div id="null-vector"></div><div class="metric-row" id="null-metrics"></div>`;
  const draw = (name) => {
    const vector = vectors[name];
    const differences = D.map((row) => row.reduce((sum, value, index) => sum + value * vector[index], 0));
    container.querySelectorAll("[data-vector]").forEach((button) => button.setAttribute("aria-pressed", button.dataset.vector === name));
    container.querySelector("#null-vector").innerHTML = `<div class="lesson-details"><div><p><strong>β: ${name}</strong></p>${matrixTable(vector.map((value) => [value]), "Coefficient pattern")}</div><div><p><strong>D₂β</strong></p>${matrixTable(differences.map((value) => [value]), "Second differences")}</div></div>`;
    container.querySelector("#null-metrics").innerHTML = `${metric("pattern", name)}${metric("||D₂β||", differencePenaltyNorm(D, vector).toFixed(3))}${metric("null space?", differencePenaltyNorm(D, vector) === 0 ? "yes" : "no")}`;
  };
  container.querySelectorAll("[data-vector]").forEach((button) => button.addEventListener("click", () => draw(button.dataset.vector)));
  draw("constant");
}

function centeringModel(container, data) {
  const state = data.states.centering;
  let after = true;
  container.innerHTML = `<div class="plot-slot"></div><div class="control-panel"><button class="button secondary" id="centering-toggle" type="button">Show before means</button><div id="centering-means"></div></div>`;
  const draw = () => {
    container.querySelector(".plot-slot").innerHTML = scatterSvg({ x: [], y: [], grid: state.grid, basis: state.columns, labels: { aria: "Projected basis columns", y: "basis value" } });
    const means = after ? state.after_means : state.before_means;
    container.querySelector("#centering-means").innerHTML = `<p><strong>${after ? "After" : "Before"} projection: column means</strong></p>${matrixTable(means.map((value) => [value]), "Basis column means")}`;
    container.querySelector("#centering-toggle").textContent = after ? "Show before means" : "Show after means";
  };
  container.querySelector("#centering-toggle").addEventListener("click", () => { after = !after; draw(); });
  draw();
}

function constraintsModel(container, data) {
  container.innerHTML = `<div class="plot-slot"></div><div class="control-panel"><label for="constraint-demo">Demonstration</label><select id="constraint-demo"><option value="constraints">Monotonic shape penalty</option><option value="weights">Outlier observation weights</option></select><div class="solver-nav"><button class="button secondary" id="ordinary-fit" type="button">Ordinary fit</button><button class="button" id="adjusted-fit" type="button">Use additional information</button></div><div class="metric-row" id="constraint-metrics"></div></div>`;
  let adjusted = true;
  const draw = () => {
    const kind = container.querySelector("#constraint-demo").value;
    const state = data.states[kind];
    const shape = kind === "constraints";
    const ordinary = shape ? state.unconstrained : state.unweighted;
    const modified = shape ? state.constrained : state.weighted;
    container.querySelector(".plot-slot").innerHTML = scatterSvg({ x: state.x, y: state.y, grid: state.grid, lines: [{ values: ordinary, grid: state.grid, className: "truth-line", dash: adjusted ? "6 5" : "", width: adjusted ? 2 : 4 }, { values: modified, grid: state.grid, width: adjusted ? 4 : 2 }] });
    container.querySelector("#ordinary-fit").setAttribute("aria-pressed", !adjusted);
    container.querySelector("#adjusted-fit").setAttribute("aria-pressed", adjusted);
    container.querySelector("#constraint-metrics").innerHTML = shape ? `${metric("constraint", "mono_inc")}${metric("showing", adjusted ? "constrained" : "unconstrained")}${metric("penalty", "active set")}` : `${metric("outliers", state.outliers.length)}${metric("showing", adjusted ? "weighted" : "unweighted")}${metric("min weight", Math.min(...state.weights).toFixed(3))}`;
  };
  container.querySelector("#constraint-demo").addEventListener("change", draw);
  container.querySelector("#ordinary-fit").addEventListener("click", () => { adjusted = false; draw(); });
  container.querySelector("#adjusted-fit").addEventListener("click", () => { adjusted = true; draw(); });
  draw();
}

function diagnosticsModel(container, data) {
  const state = data.states.diagnostics;
  container.innerHTML = `<div class="plot-slot"></div><div class="control-panel"><label for="diagnostic-view">Diagnostic view</label><select id="diagnostic-view"><option value="fit">Observations and fitted curve</option><option value="residual">Residuals versus fitted</option><option value="interval">Mean confidence interval</option><option value="prediction">New-observation prediction interval</option></select><div class="metric-row" id="diagnostic-metrics"></div></div>`;
  const select = container.querySelector("#diagnostic-view");
  const draw = () => {
    const view = select.value;
    if (view === "residual") {
      const ordered = state.fitted.map((value, index) => ({ fitted: value, residual: state.residual[index] })).sort((a, b) => a.fitted - b.fitted);
      container.querySelector(".plot-slot").innerHTML = scatterSvg({ x: ordered.map((item) => item.fitted), y: ordered.map((item) => item.residual), lines: [{ values: ordered.map(() => 0), className: "truth-line", dash: "6 5" }], labels: { x: "fitted response", y: "residual" } });
    } else if (view === "fit") {
      container.querySelector(".plot-slot").innerHTML = scatterSvg({ x: data.dataset.x, y: data.dataset.y, grid: state.grid, lines: [{ values: state.prediction, grid: state.grid }] });
    } else {
      container.querySelector(".plot-slot").innerHTML = intervalPlot(data, state, view === "prediction");
    }
    container.querySelector("#diagnostic-metrics").innerHTML = `${metric("view", view)}${metric("EDF", data.states.optimum.edf.toFixed(3))}${metric("λ", data.states.optimum.lam.toExponential(2))}`;
  };
  select.addEventListener("change", draw);
  draw();
}

function inferenceModel(container, data) {
  const state = data.states.inference;
  container.innerHTML = `<div class="plot-slot"></div><div class="control-panel"><label for="interval-type">Interval interpretation</label><select id="interval-type"><option value="confidence">Mean confidence interval</option><option value="prediction">New-observation prediction interval</option></select><div class="metric-row" id="inference-metrics"></div></div>`;
  const select = container.querySelector("#interval-type");
  const draw = () => {
    container.querySelector(".plot-slot").innerHTML = intervalPlot(data, state, select.value === "prediction");
    container.querySelector("#inference-metrics").innerHTML = `${metric("approx. F", state.f_statistics[0].toFixed(3))}${metric("p-value", state.p_values[0].toExponential(2))}${metric("max coefficient SE", Math.max(...state.coefficient_se).toFixed(3))}`;
  };
  select.addEventListener("change", draw);
  draw();
}

export function mountVisual(container, visual, data) {
  const renderers = {
    scatter: () => { container.innerHTML = scatterSvg({ x: data.dataset.x, y: data.dataset.y, labels: visual }); },
    "mean-model": () => meanModel(container, data),
    regression: () => regressionModel(container, data),
    matrix: () => matrixModel(container, data),
    projection: () => projectionModel(container, data),
    conditioning: () => conditioningModel(container),
    basis: () => basisModel(container, data),
    workflow: () => workflowModel(container, visual),
    "eilers-basis": () => {
      const transformed = {
        ...data,
        states: {
          ...data.states,
          basis: { ...data.states.basis, coefficients: data.states.basis.coefficients.slice(1) },
        },
      };
      basisModel(container, transformed);
    },
    penalty: () => penaltyModel(container, data),
    solver: () => solverModel(container, visual, data),
    "fit-explorer": () => fitExplorer(container, data, visual),
    "grid-search": () => gridSearchModel(container, data),
    constraints: () => constraintsModel(container, data),
    diagnostics: () => diagnosticsModel(container, data),
    "wood-basis": () => woodBasisModel(container, data),
    "null-space": () => nullSpaceModel(container, data),
    centering: () => centeringModel(container, data),
    inference: () => inferenceModel(container, data),
  };
  if (renderers[visual.kind]) renderers[visual.kind]();
  else container.innerHTML = emptySvg("This visual becomes interactive in its lesson.");
}

export function matrixTable(matrix, label = "Matrix") {
  const rows = matrix.map((row) => `<tr>${row.map((value) => `<td class="${value < 0 ? "negative" : ""}">${Number(value).toFixed(3)}</td>`).join("")}</tr>`).join("");
  return `<div class="matrix-wrap"><table class="matrix" aria-label="${label}"><tbody>${rows}</tbody></table></div>`;
}
