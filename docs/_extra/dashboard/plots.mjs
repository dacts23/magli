export const SUPPORTED_VISUALS = new Set([
  "scatter", "mean-model", "regression", "matrix", "projection", "conditioning", "basis",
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
  const allX = [...x, ...(grid || [])];
  const allY = [...y, ...lines.flatMap((line) => line.values), ...basis.flat()];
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
  const basisCurves = grid ? basis.map((column) => `<path d="${linePath(grid.map((gx, i) => ({ x: gx, y: column[i] })), xDomain, yDomain)}" fill="none" class="basis-line" stroke-width="3"/>`).join("") : "";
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

export function mountVisual(container, visual, data) {
  const renderers = {
    scatter: () => { container.innerHTML = scatterSvg({ x: data.dataset.x, y: data.dataset.y, labels: visual }); },
    "mean-model": () => meanModel(container, data),
    regression: () => regressionModel(container, data),
    matrix: () => matrixModel(container, data),
    projection: () => projectionModel(container, data),
    conditioning: () => conditioningModel(container),
    basis: () => basisModel(container, data),
  };
  if (renderers[visual.kind]) renderers[visual.kind]();
  else container.innerHTML = emptySvg("This visual becomes interactive in its lesson.");
}

export function matrixTable(matrix, label = "Matrix") {
  const rows = matrix.map((row) => `<tr>${row.map((value) => `<td class="${value < 0 ? "negative" : ""}">${Number(value).toFixed(3)}</td>`).join("")}</tr>`).join("");
  return `<div class="matrix-wrap"><table class="matrix" aria-label="${label}"><tbody>${rows}</tbody></table></div>`;
}
