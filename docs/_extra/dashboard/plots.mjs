export const SUPPORTED_VISUALS = new Set([
  "scatter", "mean-model", "regression", "overfitting", "basis", "penalty-intro",
  "matrix", "transpose-normal", "projection", "conditioning",
  "workflow", "eilers-basis", "penalty", "solver", "fit-explorer", "grid-search",
  "constraints", "tensor-heatmap", "diagnostics",
  "wood-basis", "null-space", "centering", "inference",
]);

export function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;",
  })[character]);
}

function extent(values) {
  const finite = values.filter(Number.isFinite);
  if (!finite.length) return [-1, 1];
  const min = Math.min(...finite);
  const max = Math.max(...finite);
  return min === max ? [min - 1, max + 1] : [min, max];
}

function formatTick(value) {
  const rounded = Math.abs(value) < 1e-12 ? 0 : value;
  if (Math.abs(rounded) >= 100 || (Math.abs(rounded) > 0 && Math.abs(rounded) < 0.01)) {
    return rounded.toExponential(1);
  }
  return Number(rounded.toFixed(2)).toString();
}

export function linePath(points, xDomain, yDomain, width = 620, height = 310, padding = 48) {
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

export function differencePenaltyNorm(difference, coefficients) {
  return Math.sqrt(difference.reduce((total, row) => {
    const value = row.reduce((sum, coefficient, index) => sum + coefficient * coefficients[index], 0);
    return total + value ** 2;
  }, 0));
}

function legendMarkup(items = []) {
  if (!items.length) return "";
  return `<div class="legend">${items.map((item) => {
    const style = item.kind === "dashed" || item.kind === "ring" ? "" : `style="background:${escapeHtml(item.color || "var(--brand)")}"`;
    const cls = item.kind && item.kind !== "line" ? `class="${escapeHtml(item.kind)}"` : "";
    return `<span><i ${cls} ${style}></i>${escapeHtml(item.label)}</span>`;
  }).join("")}</div>`;
}

function scatterSvg({
  x = [],
  y = [],
  testX = [],
  testY = [],
  outliers = [],
  lines = [],
  band = null,
  residuals = false,
  basis = [],
  activeBasis = -1,
  grid = null,
  labels = {},
  legend = [],
}) {
  const width = 620;
  const height = 310;
  const padding = 48;
  const basisColumns = grid && basis.length === grid.length
    ? basis[0].map((_, column) => basis.map((row) => row[column]))
    : basis;
  const bandValues = band ? [...band.lower, ...band.upper] : [];
  const allX = [...x, ...testX, ...(grid || []), ...lines.flatMap((line) => line.grid || [])];
  const allY = [...y, ...testY, ...lines.flatMap((line) => line.values), ...basisColumns.flat(), ...bandValues];
  const xDomain = extent(allX);
  const yDomain = extent(allY);
  const sx = (value) => padding + ((value - xDomain[0]) / (xDomain[1] - xDomain[0])) * (width - 2 * padding);
  const sy = (value) => height - padding - ((value - yDomain[0]) / (yDomain[1] - yDomain[0])) * (height - 2 * padding);

  const ticks = [0, 0.5, 1];
  const gridLines = ticks.map((fraction) => {
    const py = padding + fraction * (height - 2 * padding);
    const px = padding + fraction * (width - 2 * padding);
    const xVal = xDomain[0] + fraction * (xDomain[1] - xDomain[0]);
    const yVal = yDomain[1] - fraction * (yDomain[1] - yDomain[0]);
    return `<line class="grid-line" x1="${padding}" y1="${py}" x2="${width - padding}" y2="${py}"/>
      <text x="${padding - 6}" y="${py + 4}" text-anchor="end">${escapeHtml(formatTick(yVal))}</text>
      <text x="${px}" y="${height - padding + 15}" text-anchor="middle">${escapeHtml(formatTick(xVal))}</text>`;
  }).join("");

  const zeroX = xDomain[0] <= 0 && xDomain[1] >= 0
    ? `<line class="zero-line" x1="${sx(0)}" y1="${padding}" x2="${sx(0)}" y2="${height - padding}"/>`
    : "";
  const zeroY = yDomain[0] <= 0 && yDomain[1] >= 0
    ? `<line class="zero-line" x1="${padding}" y1="${sy(0)}" x2="${width - padding}" y2="${sy(0)}"/>`
    : "";

  const bandSvg = band && (band.grid || grid)
    ? (() => {
        const bg = band.grid || grid;
        const top = bg.map((gx, i) => `${sx(gx).toFixed(2)},${sy(band.upper[i]).toFixed(2)}`);
        const bottom = [...bg].reverse().map((gx, revIdx) => {
          const i = bg.length - 1 - revIdx;
          return `${sx(gx).toFixed(2)},${sy(band.lower[i]).toFixed(2)}`;
        });
        return `<polygon class="band-fill" points="${[...top, ...bottom].join(" ")}"/>`;
      })()
    : "";

  const outlierSet = new Set(outliers);
  const points = x.map((value, index) => {
    const residual = residuals && lines[0]
      ? `<line class="residual-line" x1="${sx(value)}" y1="${sy(y[index])}" x2="${sx(value)}" y2="${sy(lines[0].values[index])}"/>`
      : "";
    const cls = outlierSet.has(index) ? "outlier-point" : "data-point";
    const r = outlierSet.has(index) ? 5.5 : 4;
    return `${residual}<circle class="${cls}" cx="${sx(value)}" cy="${sy(y[index])}" r="${r}"><title>x=${value.toFixed(3)}, y=${y[index].toFixed(3)}</title></circle>`;
  }).join("");

  const testPoints = testX.map((value, index) => `<circle class="test-point" cx="${sx(value)}" cy="${sy(testY[index])}" r="4.5"><title>unseen x=${value.toFixed(3)}, y=${testY[index].toFixed(3)}</title></circle>`).join("");

  const basisCurves = grid ? basisColumns.map((column, colIndex) => {
    const active = colIndex === activeBasis;
    return `<path d="${linePath(grid.map((gx, i) => ({ x: gx, y: column[i] })), xDomain, yDomain, width, height, padding)}" fill="none" class="${active ? "basis-active" : "basis-line"}" stroke-width="${active ? 3.5 : 2}"/>`;
  }).join("") : "";

  const curves = lines.map((line) => `<path d="${linePath((line.grid || grid || x).map((gx, i) => ({ x: gx, y: line.values[i] })), xDomain, yDomain, width, height, padding)}" fill="none" class="${escapeHtml(line.className || "fit-line")}" stroke-width="${line.width || 4}" stroke-linecap="round" ${line.dash ? `stroke-dasharray="${escapeHtml(line.dash)}"` : ""}/>`).join("");

  return `<svg class="plot" viewBox="0 0 ${width} ${height}" role="img" aria-label="${escapeHtml(labels.aria || "Observations and fitted curves")}">
    <rect x="${padding}" y="${padding}" width="${width - 2 * padding}" height="${height - 2 * padding}" fill="none" class="axis"/>
    ${gridLines}${zeroX}${zeroY}${bandSvg}${basisCurves}${curves}${points}${testPoints}
    <text x="${width / 2}" y="${height - 6}" text-anchor="middle">${escapeHtml(labels.x || "input x")}</text>
    <text x="14" y="${height / 2}" text-anchor="middle" transform="rotate(-90 14 ${height / 2})">${escapeHtml(labels.y || "response y")}</text>
  </svg>${legendMarkup(legend)}`;
}

function emptySvg(message) {
  return `<svg class="plot" viewBox="0 0 620 220" role="img" aria-label="${escapeHtml(message)}"><text x="310" y="110" text-anchor="middle">${escapeHtml(message)}</text></svg>`;
}

function metric(label, value, id = "") {
  const safeVal = typeof value === "number" ? value.toPrecision(4) : escapeHtml(value);
  return `<div class="metric"><small>${escapeHtml(label)}</small><strong ${id ? `id="${escapeHtml(id)}"` : ""}>${safeVal}</strong></div>`;
}

function rangeControl(id, label, min, max, step, value) {
  return `<label for="${escapeHtml(id)}">${escapeHtml(label)}<output id="${escapeHtml(id)}-output">${escapeHtml(value)}</output></label><input id="${escapeHtml(id)}" type="range" min="${min}" max="${max}" step="${step}" value="${value}">`;
}

function meanModel(container, data) {
  const { x, y } = data.dataset;
  const mean = y.reduce((sum, value) => sum + value, 0) / y.length;
  const prediction = x.map(() => mean);
  container.innerHTML = `<div class="plot-slot"></div><div class="control-panel"><label class="check-option"><input id="show-residuals" type="checkbox">Show residual gaps</label><div class="metric-row">${metric("prediction", mean.toFixed(3))}${metric("observations", x.length)}${metric("RSS", sumSquaredErrors(x, y, mean, 0).toFixed(3))}</div></div>`;
  const draw = () => {
    const residuals = container.querySelector("#show-residuals").checked;
    const legend = [
      { label: "Observations", kind: "dot", color: "var(--muted)" },
      { label: "Mean baseline ȳ", color: "var(--brand)" },
      ...(residuals ? [{ label: "Residuals y − ȳ", kind: "dashed" }] : []),
    ];
    container.querySelector(".plot-slot").innerHTML = scatterSvg({ x, y, lines: [{ values: prediction }], residuals, legend });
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
    const residuals = container.querySelector("#show-residuals").checked;
    const values = x.map((value) => intercept + slope * value);
    container.querySelector(".plot-slot").innerHTML = scatterSvg({
      x,
      y,
      lines: [{ values }],
      residuals,
      legend: [
        { label: "Observations", kind: "dot", color: "var(--muted)" },
        { label: "Candidate line", color: "var(--brand)" },
        ...(residuals ? [{ label: "Residual gaps", kind: "dashed" }] : []),
      ],
    });
  };
  for (const selector of ["#intercept", "#slope", "#show-residuals"]) container.querySelector(selector).addEventListener("input", draw);
  container.querySelector("#best-line").addEventListener("click", () => {
    interceptInput.value = best.intercept;
    slopeInput.value = best.slope;
    draw();
  });
  draw();
}

function overfittingModel(container, data) {
  const state = data.states.overfitting;
  const candidates = state.candidates;
  container.innerHTML = `<div class="plot-slot"></div><div class="control-panel">${rangeControl("flex-index", "Model flexibility step", 0, candidates.length - 1, 1, 2)}<div class="metric-row" id="overfit-metrics"></div></div>`;
  const slider = container.querySelector("#flex-index");
  const draw = () => {
    const idx = Number(slider.value);
    const cand = candidates[idx];
    container.querySelector("#flex-index-output").value = cand.label;
    container.querySelector(".plot-slot").innerHTML = scatterSvg({
      x: state.x_train,
      y: state.y_train,
      testX: state.x_test,
      testY: state.y_test,
      grid: state.grid,
      lines: [{ values: cand.prediction, grid: state.grid }],
      labels: { aria: "Training vs unseen points under changing flexibility" },
      legend: [
        { label: "Training dots (seen)", kind: "dot", color: "var(--muted)" },
        { label: "New test dots (unseen)", kind: "ring" },
        { label: "Fitted curve", color: "var(--brand)" },
      ],
    });
    container.querySelector("#overfit-metrics").innerHTML = `${metric("Stage", cand.label)}${metric("EDF", cand.edf.toFixed(2))}${metric("Train RSS", cand.train_rss.toFixed(3))}${metric("Unseen test RSS", cand.test_rss.toFixed(3))}`;
  };
  slider.addEventListener("input", draw);
  draw();
}

function penaltyIntroModel(container, data) {
  const state = data.states.penalty_intro;
  const candidates = state.candidates;
  container.innerHTML = `<div class="plot-slot"></div><div class="control-panel">${rangeControl("pen-index", "Penalty strength λ", 0, candidates.length - 1, 1, 2)}<div class="metric-row" id="penalty-intro-metrics"></div></div>`;
  const slider = container.querySelector("#pen-index");
  const draw = () => {
    const idx = Number(slider.value);
    const cand = candidates[idx];
    container.querySelector("#pen-index-output").value = `λ = ${cand.lam.toExponential(0)}`;
    container.querySelector(".plot-slot").innerHTML = scatterSvg({
      x: data.dataset.x,
      y: data.dataset.y,
      grid: state.grid,
      lines: [{ values: cand.prediction, grid: state.grid }],
      legend: [
        { label: "Observations", kind: "dot", color: "var(--muted)" },
        { label: `Penalized fit (λ=${cand.lam.toExponential(0)})`, color: "var(--brand)" },
      ],
    });
    container.querySelector("#penalty-intro-metrics").innerHTML = `${metric("λ", cand.lam.toExponential(1))}${metric("Data misfit (RSS)", cand.rss.toFixed(3))}${metric("Wiggliness", cand.wiggliness.toFixed(3))}${metric("Total cost (RSS + λ·W)", cand.total_cost.toFixed(3))}${metric("EDF", cand.edf.toFixed(2))}`;
  };
  slider.addEventListener("input", draw);
  draw();
}

function matrixModel(container, data) {
  const projection = data.states.projection;
  const X = projection.matrix.slice(0, 4);
  container.innerHTML = `<div class="matrix-wrap" id="matrix-output"></div><div class="control-panel">${rangeControl("beta0", "Intercept β₀", -2, 2, .1, 0.2)}${rangeControl("beta1", "Slope β₁", -3, 3, .1, 1.4)}<div class="formula-readout" id="row1-dot"></div><div id="prediction-output"></div></div>`;
  const draw = () => {
    const beta = [Number(container.querySelector("#beta0").value), Number(container.querySelector("#beta1").value)];
    container.querySelector("#beta0-output").value = beta[0].toFixed(1);
    container.querySelector("#beta1-output").value = beta[1].toFixed(1);
    const predictions = X.map((row) => row[0] * beta[0] + row[1] * beta[1]);
    container.querySelector("#matrix-output").innerHTML = `<p><strong>X</strong></p>${matrixTable(X, "Design matrix X")}`;
    container.querySelector("#row1-dot").textContent = `Row 1 receipt: (${X[0][0].toFixed(1)} × ${beta[0].toFixed(1)}) + (${X[0][1].toFixed(3)} × ${beta[1].toFixed(1)}) = ${predictions[0].toFixed(3)}`;
    container.querySelector("#prediction-output").innerHTML = `<p><strong>Xβ = predictions</strong></p>${matrixTable(predictions.map((value) => [value]), "Prediction vector")}`;
  };
  container.querySelector("#beta0").addEventListener("input", draw);
  container.querySelector("#beta1").addEventListener("input", draw);
  draw();
}

function transposeModel(container, data) {
  const state = data.states.transpose;
  let activeTab = "flip";
  let selectedCol = 0;
  let selectedCell = [0, 0];

  container.innerHTML = `<div class="workflow-nav"><button class="button secondary" type="button" data-tab="flip" aria-pressed="true">1 · What Xᵀ does (flip rows ↔ columns)</button><button class="button secondary" type="button" data-tab="square" aria-pressed="false">2 · Why XᵀX works (make it square)</button></div><div id="transpose-body"></div>`;

  const renderFlip = () => {
    const xRows = state.matrix.map((row) => `<tr>${row.map((val, c) => `<td class="${c === selectedCol ? (c === 0 ? "hi-brand" : "hi-accent") : ""}">${val.toFixed(1)}</td>`).join("")}</tr>`).join("");
    const xtRows = state.transpose.map((row, r) => `<tr>${row.map((val) => `<td class="${r === selectedCol ? (r === 0 ? "hi-brand" : "hi-accent") : ""}">${val.toFixed(1)}</td>`).join("")}</tr>`).join("");
    const label = selectedCol === 0 ? "Column 1 (all 1s)" : "Column 2 (x values)";
    container.querySelector("#transpose-body").innerHTML = `<div class="control-inline"><button class="button secondary" type="button" data-col="0" aria-pressed="${selectedCol === 0}">Highlight Column 1 (1s)</button><button class="button secondary" type="button" data-col="1" aria-pressed="${selectedCol === 1}">Highlight Column 2 (x)</button></div>
      <div class="formula-readout">${escapeHtml(label)} of <strong>X</strong> (4×2) becomes Row ${selectedCol + 1} of <strong>Xᵀ</strong> (2×4) — same numbers, laid on their side.</div>
      <div class="transpose-grid">
        <div><p><strong>X (4 rows × 2 cols)</strong></p><div class="matrix-wrap"><table class="matrix" aria-label="X matrix"><tbody>${xRows}</tbody></table></div></div>
        <div><p><strong>Xᵀ (2 rows × 4 cols)</strong></p><div class="matrix-wrap"><table class="matrix" aria-label="Transpose Xᵀ matrix"><tbody>${xtRows}</tbody></table></div></div>
      </div>`;
    container.querySelectorAll("[data-col]").forEach((btn) => btn.addEventListener("click", () => {
      selectedCol = Number(btn.dataset.col);
      render();
    }));
  };

  const renderSquare = () => {
    const [ri, cj] = selectedCell;
    const rowVec = state.transpose[ri];
    const colVec = state.matrix.map((r) => r[cj]);
    const terms = rowVec.map((v, k) => `${v.toFixed(0)}×${colVec[k].toFixed(0)}`).join(" + ");
    const dotVal = state.xtx[ri][cj];
    const xtxButtons = state.xtx.map((row, r) => `<tr>${row.map((val, c) => `<td><button type="button" class="matrix-cell-btn" data-cell="${r},${c}" aria-pressed="${r === ri && c === cj}">${val.toFixed(1)}</button></td>`).join("")}</tr>`).join("");
    container.querySelector("#transpose-body").innerHTML = `<svg class="plot" viewBox="0 0 620 115" role="img" aria-label="Shape diagram: 2 by 4 times 4 by 2 equals square 2 by 2">
        <rect x="24" y="24" width="136" height="58" rx="8" fill="var(--brand-soft)" stroke="var(--brand)" stroke-width="2"/>
        <text x="92" y="49" text-anchor="middle" style="fill:var(--brand-strong);font-weight:700;font-size:13px">Xᵀ</text>
        <text x="92" y="68" text-anchor="middle" style="fill:var(--ink);font-size:12px">2 × <tspan style="fill:var(--accent);font-weight:700">4</tspan></text>
        <text x="180" y="58" text-anchor="middle" style="fill:var(--ink);font-size:18px;font-weight:700">@</text>
        <rect x="200" y="10" width="76" height="88" rx="8" fill="var(--surface-soft)" stroke="var(--brand)" stroke-width="2"/>
        <text x="238" y="48" text-anchor="middle" style="fill:var(--brand-strong);font-weight:700;font-size:13px">X</text>
        <text x="238" y="67" text-anchor="middle" style="fill:var(--ink);font-size:12px"><tspan style="fill:var(--accent);font-weight:700">4</tspan> × 2</text>
        <text x="300" y="58" text-anchor="middle" style="fill:var(--ink);font-size:18px;font-weight:700">=</text>
        <rect x="324" y="24" width="96" height="58" rx="8" fill="var(--accent-soft)" stroke="var(--accent)" stroke-width="2"/>
        <text x="372" y="49" text-anchor="middle" style="fill:var(--accent);font-weight:700;font-size:13px">XᵀX</text>
        <text x="372" y="68" text-anchor="middle" style="fill:var(--ink);font-size:12px">2 × 2 square!</text>
        <text x="520" y="50" text-anchor="middle" style="fill:var(--muted);font-size:12px">Inner 4s match &amp; sum out</text>
        <text x="520" y="68" text-anchor="middle" style="fill:var(--muted);font-size:12px">→ 2 equations for 2 unknowns</text>
      </svg>
      <div class="formula-readout">Click any cell of <strong>XᵀX</strong>: cell (${ri + 1}, ${cj + 1}) = (Row ${ri + 1} of Xᵀ) · (Col ${cj + 1} of X) = ${terms} = <strong>${dotVal.toFixed(1)}</strong></div>
      <div class="transpose-grid">
        <div><p><strong>XᵀX (2×2 square)</strong></p><div class="matrix-wrap"><table class="matrix" aria-label="Square matrix XᵀX"><tbody>${xtxButtons}</tbody></table></div></div>
        <div><p><strong>Xᵀy (2×1)</strong></p>${matrixTable(state.xty.map((v) => [v]), "Xᵀy vector")}</div>
        <div><p><strong>Solved β̂</strong></p>${matrixTable(state.beta.map((v) => [v]), "Solved coefficients β̂")}</div>
      </div>`;
    container.querySelectorAll("[data-cell]").forEach((btn) => btn.addEventListener("click", () => {
      selectedCell = btn.dataset.cell.split(",").map(Number);
      render();
    }));
  };

  const render = () => {
    container.querySelectorAll("[data-tab]").forEach((btn) => btn.setAttribute("aria-pressed", btn.dataset.tab === activeTab));
    if (activeTab === "flip") renderFlip();
    else renderSquare();
  };

  container.querySelectorAll("[data-tab]").forEach((btn) => btn.addEventListener("click", () => {
    activeTab = btn.dataset.tab;
    render();
  }));
  render();
}

function projectionModel(container, data) {
  const state = data.states.projection;
  let projected = false;
  container.innerHTML = `<div class="plot-slot"></div><div class="control-panel"><button class="button secondary" id="project-button" type="button">Project onto the column space</button><div class="metric-row" id="projection-metrics"></div></div><div id="projection-tables"></div>`;
  const draw = () => {
    const beta = projected ? state.coefficients : [0, 0];
    const fitted = state.matrix.map((row) => row[0] * beta[0] + row[1] * beta[1]);
    const residual = state.y.map((value, index) => value - fitted[index]);
    const orthogonality = [0, 1].map((column) => state.matrix.reduce((sum, row, index) => sum + row[column] * residual[index], 0));
    container.querySelector(".plot-slot").innerHTML = scatterSvg({
      x: state.x,
      y: state.y,
      lines: [{ values: fitted }],
      residuals: true,
      legend: [
        { label: "Observations", kind: "dot", color: "var(--muted)" },
        { label: projected ? "Least-squares projection Xβ̂" : "Zero start (0, 0)", color: "var(--brand)" },
        { label: "Residual vector r", kind: "dashed" },
      ],
    });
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
  container.innerHTML = `<div id="condition-matrix"></div><div class="control-panel">${rangeControl("delta", "log₁₀(column difference δ)", -6, 0, 1, 0)}<div id="condition-bars" class="cond-bars"></div><div class="metric-row" id="condition-metrics"></div></div>`;
  const draw = () => {
    const exponent = Number(container.querySelector("#delta").value);
    const delta = 10 ** exponent;
    container.querySelector("#delta-output").value = delta.toExponential(0);
    const X = x.map((value) => [value, value + delta]);
    const XtX = [[0, 0], [0, 0]];
    for (let a = 0; a < 2; a += 1) for (let b = 0; b < 2; b += 1) XtX[a][b] = X.reduce((sum, row) => sum + row[a] * row[b], 0);
    const eigen = symmetricEigen2(XtX);
    const normalCondition = eigen[0] / eigen[1];
    const xCondition = Math.sqrt(normalCondition);
    const status = normalCondition < 1e4
      ? '<span class="status-badge ok">Well-conditioned</span>'
      : '<span class="status-badge warn">Sensitive / ill-conditioned</span>';
    const logX = Math.min(100, Math.max(4, (Math.log10(Math.max(xCondition, 1)) / 12) * 100));
    const logXtX = Math.min(100, Math.max(4, (Math.log10(Math.max(normalCondition, 1)) / 12) * 100));
    container.querySelector("#condition-matrix").innerHTML = matrixTable(X, "Two nearly duplicated design columns");
    container.querySelector("#condition-bars").innerHTML = `<div class="control-inline">${status}<span style="font-size:12px;color:var(--muted)">Log₁₀ condition scale (longer = more sensitive)</span></div>
      <div class="cond-bar-row"><span>κ(X)</span><div class="cond-bar-track"><div class="cond-bar-fill" style="width:${logX.toFixed(1)}%"></div></div><strong>${xCondition.toExponential(1)}</strong></div>
      <div class="cond-bar-row"><span>κ(XᵀX)</span><div class="cond-bar-track"><div class="cond-bar-fill accent" style="width:${logXtX.toFixed(1)}%"></div></div><strong>${normalCondition.toExponential(1)}</strong></div>`;
    container.querySelector("#condition-metrics").innerHTML = `${metric("δ", delta.toExponential(1))}${metric("κ(X)", xCondition.toExponential(2))}${metric("κ(XᵀX)", normalCondition.toExponential(2))}`;
  };
  container.querySelector("#delta").addEventListener("input", draw);
  draw();
}

function basisModel(container, data, isEilers = false) {
  const state = data.states.basis;
  const coefficients = [...state.coefficients];
  const intercept = isEilers && Number.isFinite(state.intercept) ? state.intercept : 0;
  const { x, y } = data.dataset;
  const weightedToggle = isEilers
    ? `<label class="check-option"><input id="weighted-basis" type="checkbox" checked>Show weighted bumps βⱼ Bⱼ(x) (uncheck for raw Bⱼ)</label>`
    : "";
  container.innerHTML = `<div class="plot-slot"></div><div class="control-panel"><label for="basis-index">Basis function to adjust</label><select id="basis-index">${coefficients.map((_, index) => `<option value="${index}">B${index + 1}(x)</option>`).join("")}</select>${rangeControl("basis-coefficient", "Coefficient β", -2, 2, .05, coefficients[0])}${weightedToggle}<button class="button secondary" id="reset-basis" type="button">Restore generated coefficients</button></div>`;
  const select = container.querySelector("#basis-index");
  const slider = container.querySelector("#basis-coefficient");
  const draw = () => {
    const selected = Number(select.value);
    coefficients[selected] = Number(slider.value);
    container.querySelector("#basis-coefficient-output").value = coefficients[selected].toFixed(2);
    const showWeighted = isEilers && container.querySelector("#weighted-basis")?.checked;
    const basisCurves = showWeighted
      ? state.columns.map((row) => row.map((val, col) => val * coefficients[col]))
      : state.columns;
    const prediction = state.grid.map((_, row) => intercept + state.columns[row].reduce((sum, value, column) => sum + value * coefficients[column], 0));
    container.querySelector(".plot-slot").innerHTML = scatterSvg({
      x,
      y,
      grid: state.grid,
      basis: basisCurves,
      activeBasis: selected,
      lines: [{ values: prediction, grid: state.grid }],
      legend: [
        { label: "Observations", kind: "dot", color: "var(--muted)" },
        { label: isEilers ? "Full fit β₀ + ΣβⱼBⱼ(x)" : "Weighted sum ΣβⱼBⱼ(x)", color: "var(--brand)" },
        { label: `Selected B${selected + 1}(x)${showWeighted ? "·β" : ""}`, color: "var(--accent)" },
      ],
    });
  };
  select.addEventListener("change", () => { slider.value = coefficients[Number(select.value)]; draw(); });
  slider.addEventListener("input", draw);
  container.querySelector("#weighted-basis")?.addEventListener("change", draw);
  container.querySelector("#reset-basis").addEventListener("click", () => {
    state.coefficients.forEach((value, index) => { coefficients[index] = value; });
    slider.value = coefficients[Number(select.value)];
    draw();
  });
  draw();
}

function curveSvg({ x, y, selectedIndex = 0, autoIndex = -1, xLabel = "λ", yLabel = "score", logX = true }) {
  const width = 620;
  const height = 260;
  const padding = 48;
  const transformed = logX ? x.map(Math.log10) : [...x];
  const xDomain = extent(transformed);
  const yDomain = extent(y);
  const points = transformed.map((value, index) => ({ x: value, y: y[index] }));
  const sx = (value) => padding + ((value - xDomain[0]) / (xDomain[1] - xDomain[0])) * (width - 2 * padding);
  const sy = (value) => height - padding - ((value - yDomain[0]) / (yDomain[1] - yDomain[0])) * (height - 2 * padding);

  const ticks = [0, 0.5, 1].map((fraction) => {
    const px = padding + fraction * (width - 2 * padding);
    const py = padding + fraction * (height - 2 * padding);
    const xVal = xDomain[0] + fraction * (xDomain[1] - xDomain[0]);
    const yVal = yDomain[1] - fraction * (yDomain[1] - yDomain[0]);
    return `<line class="grid-line" x1="${padding}" y1="${py}" x2="${width - padding}" y2="${py}"/>
      <text x="${padding - 6}" y="${py + 4}" text-anchor="end">${escapeHtml(formatTick(yVal))}</text>
      <text x="${px}" y="${height - padding + 15}" text-anchor="middle">${escapeHtml(formatTick(xVal))}</text>`;
  }).join("");

  const autoLine = autoIndex >= 0 && autoIndex < points.length
    ? `<line x1="${sx(points[autoIndex].x)}" y1="${padding}" x2="${sx(points[autoIndex].x)}" y2="${height - padding}" stroke="var(--success)" stroke-width="2" stroke-dasharray="5 4"/>
       <text x="${Math.min(width - padding - 26, Math.max(padding + 26, sx(points[autoIndex].x)))}" y="${padding - 6}" text-anchor="middle" style="fill:var(--success);font-weight:700">auto λ*</text>`
    : "";

  return `<svg class="plot" viewBox="0 0 ${width} ${height}" role="img" aria-label="${escapeHtml(yLabel)} across ${escapeHtml(xLabel)}">
    <rect x="${padding}" y="${padding}" width="${width - 2 * padding}" height="${height - 2 * padding}" fill="none" class="axis"/>
    ${ticks}${autoLine}
    <path d="${linePath(points, xDomain, yDomain, width, height, padding)}" fill="none" class="fit-line" stroke-width="3"/>
    ${points.map((point, index) => `<circle data-curve-index="${index}" cx="${sx(point.x)}" cy="${sy(point.y)}" r="${index === selectedIndex ? 7 : 4}" fill="${index === selectedIndex ? "var(--accent)" : "var(--brand)"}" style="cursor:pointer"><title>λ=${x[index].toExponential(2)}, ${escapeHtml(yLabel)}=${y[index].toPrecision(5)}</title></circle>`).join("")}
    <text x="${width / 2}" y="${height - 6}" text-anchor="middle">${logX ? "log₁₀(" : ""}${escapeHtml(xLabel)}${logX ? ")" : ""}</text>
    <text x="14" y="${height / 2}" text-anchor="middle" transform="rotate(-90 14 ${height / 2})">${escapeHtml(yLabel)}</text>
  </svg>`;
}

function intervalPlot(data, state, mode = "confidence") {
  const isPrediction = mode === "prediction";
  const isFrequentist = mode === "frequentist";
  const lower = isPrediction ? state.prediction_lower : (isFrequentist ? state.ve_lower : state.lower);
  const upper = isPrediction ? state.prediction_upper : (isFrequentist ? state.ve_upper : state.upper);
  const bandLabel = isPrediction
    ? "95% prediction band (new obs)"
    : (isFrequentist ? "95% frequentist CI (Ve)" : "95% confidence band (mean)");
  return scatterSvg({
    x: data.dataset.x,
    y: data.dataset.y,
    grid: state.grid,
    band: { grid: state.grid, lower, upper },
    lines: [
      { values: upper, grid: state.grid, className: "truth-line", dash: "7 5", width: 2 },
      { values: lower, grid: state.grid, className: "truth-line", dash: "7 5", width: 2 },
      { values: state.prediction, grid: state.grid },
    ],
    legend: [
      { label: "Observations", kind: "dot", color: "var(--muted)" },
      { label: "Fitted mean curve", color: "var(--brand)" },
      { label: bandLabel, kind: "dashed" },
    ],
  });
}

function workflowModel(container, visual) {
  let current = 0;
  const total = visual.steps.length;
  container.innerHTML = `<div class="workflow-nav">${visual.steps.map((step, index) => `<button class="button secondary" type="button" data-step="${index}" aria-pressed="${index === 0}">${escapeHtml(step.label)}</button>`).join("")}</div>
    <div class="control-inline"><button class="button secondary" type="button" id="wf-prev">← Prev step</button><span id="wf-counter" style="font-size:13px;color:var(--muted)"></span><button class="button secondary" type="button" id="wf-next">Next step →</button></div>
    <div class="workflow-detail" role="status" style="margin-top:12px"></div>`;
  const draw = (index) => {
    current = Math.max(0, Math.min(total - 1, index));
    const step = visual.steps[current];
    container.querySelectorAll("[data-step]").forEach((button) => button.setAttribute("aria-pressed", Number(button.dataset.step) === current));
    container.querySelector("#wf-counter").textContent = `Step ${current + 1} of ${total}`;
    container.querySelector("#wf-prev").disabled = current === 0;
    container.querySelector("#wf-next").disabled = current === total - 1;
    container.querySelector(".workflow-detail").innerHTML = `<h3>${escapeHtml(step.title)}</h3><p>${escapeHtml(step.text)}</p>`;
  };
  container.querySelectorAll("[data-step]").forEach((button) => button.addEventListener("click", () => draw(Number(button.dataset.step))));
  container.querySelector("#wf-prev").addEventListener("click", () => draw(current - 1));
  container.querySelector("#wf-next").addEventListener("click", () => draw(current + 1));
  draw(0);
}

function fitExplorer(container, data, visual, onUpdate = null) {
  const optimum = data.states.optimum;
  const states = visual.filterK ? data.states[visual.stateKey].filter((state) => state.k === optimum.k) : data.states[visual.stateKey];
  const autoIndex = states.reduce((bestIdx, item, idx) => (item[visual.criterion] < states[bestIdx][visual.criterion] ? idx : bestIdx), 0);
  container.innerHTML = `<div class="plot-pair"><div class="fit-slot"></div><div class="score-slot"></div></div><div class="control-panel">${rangeControl("fit-index", "Candidate", 0, states.length - 1, 1, 0)}<div class="control-inline"><button class="button secondary" id="jump-auto" type="button">Jump to auto λ*</button></div><div class="metric-row" id="fit-metrics"></div></div>`;
  const slider = container.querySelector("#fit-index");
  const draw = () => {
    const index = Number(slider.value);
    const state = states[index];
    container.querySelector("#fit-index-output").value = `λ = ${state.lam.toExponential(2)}`;
    container.querySelector(".fit-slot").innerHTML = scatterSvg({
      x: data.dataset.x,
      y: data.dataset.y,
      grid: data.states.diagnostics.grid,
      lines: [{ values: state.prediction, grid: data.states.diagnostics.grid }],
      legend: [
        { label: "Observations", kind: "dot", color: "var(--muted)" },
        { label: "Candidate fit", color: "var(--brand)" },
      ],
    });
    container.querySelector(".score-slot").innerHTML = curveSvg({
      x: states.map((item) => item.lam),
      y: states.map((item) => item[visual.criterion]),
      selectedIndex: index,
      autoIndex,
      yLabel: visual.criterionLabel,
    });
    container.querySelectorAll("[data-curve-index]").forEach((dot) => dot.addEventListener("click", () => {
      slider.value = Number(dot.dataset.curveIndex);
      draw();
    }));
    const extraMetrics = visual.criterion === "score"
      ? `${metric("n·RSS", (data.dataset.x.length * state.rss).toFixed(2))}`
      : "";
    container.querySelector("#fit-metrics").innerHTML = `${metric("λ", state.lam.toExponential(2))}${metric("EDF", state.edf.toFixed(3))}${metric(visual.criterionLabel, state[visual.criterion].toFixed(4))}${metric("RSS", state.rss.toFixed(4))}${extraMetrics}${metric("auto λ*", optimum.lam.toExponential(2))}${metric("auto score", optimum[visual.criterion].toFixed(4))}`;
    onUpdate?.(state);
  };
  slider.addEventListener("input", draw);
  container.querySelector("#jump-auto").addEventListener("click", () => {
    slider.value = autoIndex;
    draw();
  });
  draw();
}

function penaltyModel(container, data) {
  container.innerHTML = `<details><summary>Inspect the second-difference matrix D₂</summary>${matrixTable(data.states.penalty.difference, "Second-difference operator")}</details><div class="penalty-fit"></div><div class="formula-readout" id="penalty-coeff-readout"></div>`;
  fitExplorer(
    container.querySelector(".penalty-fit"),
    data,
    { stateKey: "fits", criterion: "gcv", criterionLabel: "GCV", filterK: true },
    (state) => {
      if (!state.coefficients || !state.second_diff) return;
      const penNorm = state.second_diff.reduce((sum, v) => sum + v * v, 0);
      const coefList = state.coefficients.slice(0, 6).map((v) => v.toFixed(2)).join(", ");
      const diffList = state.second_diff.slice(0, 5).map((v) => v.toFixed(2)).join(", ");
      container.querySelector("#penalty-coeff-readout").innerHTML = `<strong>Coefficients β₁…:</strong> [${escapeHtml(coefList)}, …] &nbsp;|&nbsp; <strong>D₂β:</strong> [${escapeHtml(diffList)}, …] &nbsp;|&nbsp; <strong>||D₂β||²:</strong> ${penNorm.toFixed(3)}`;
    },
  );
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
    return `<td><button type="button" data-state="${escapeHtml(state.id)}" class="${state.id === optimum.id ? "best-cell" : ""}" style="--strength:${strength.toFixed(3)}" title="K=${k}, λ=${lam.toExponential(2)}, GCV=${state.gcv.toFixed(5)}">${state.gcv.toFixed(3)}</button></td>`;
  }).join("")}</tr>`).join("")}</tbody></table></div>${legendMarkup([{ label: "Darker tile = lower GCV", color: "var(--brand)" }, { label: "Coral border = generated optimum", color: "var(--accent)" }])}<div class="plot-slot"></div><div class="metric-row" id="grid-metrics"></div>`;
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
  let current = 0;
  const total = visual.steps.length;
  container.innerHTML = `<div class="solver-nav">${visual.steps.map((step, index) => `<button class="button secondary" type="button" data-step="${index}" aria-pressed="${index === 0}">${escapeHtml(step.label)}</button>`).join("")}</div>
    <div class="control-inline"><button class="button secondary" type="button" id="solver-prev">← Prev step</button><span id="solver-counter" style="font-size:13px;color:var(--muted)"></span><button class="button secondary" type="button" id="solver-next">Next step →</button></div>
    <div class="solver-detail" role="status" style="margin-top:12px"></div><div class="solver-matrix"></div>`;
  const draw = (index) => {
    current = Math.max(0, Math.min(total - 1, index));
    const step = visual.steps[current];
    container.querySelectorAll("[data-step]").forEach((button) => button.setAttribute("aria-pressed", Number(button.dataset.step) === current));
    container.querySelector("#solver-counter").textContent = `Step ${current + 1} of ${total}`;
    container.querySelector("#solver-prev").disabled = current === 0;
    container.querySelector("#solver-next").disabled = current === total - 1;
    const extraInfo = step.key === "cholesky" && Number.isFinite(state.log_det_h)
      ? `<p style="margin-top:6px"><strong>log|H| = 2 Σ log Lᵢᵢ =</strong> ${state.log_det_h.toFixed(4)}</p>`
      : "";
    container.querySelector(".solver-detail").innerHTML = `<h3>${escapeHtml(step.title)}</h3><p>${escapeHtml(step.text)}</p>${extraInfo}`;
    const values = state[step.key];
    const matrix = Array.isArray(values[0]) ? values : values.map((value) => [value]);
    container.querySelector(".solver-matrix").innerHTML = matrixTable(matrix, step.title);
  };
  container.querySelectorAll("[data-step]").forEach((button) => button.addEventListener("click", () => draw(Number(button.dataset.step))));
  container.querySelector("#solver-prev").addEventListener("click", () => draw(current - 1));
  container.querySelector("#solver-next").addEventListener("click", () => draw(current + 1));
  draw(0);
}

function woodBasisModel(container, data, visual) {
  const state = data.states.basis;
  const available = Object.keys(state.families);
  const names = Array.isArray(visual.families) ? visual.families.filter((f) => available.includes(f)) : available;
  container.innerHTML = `<div class="plot-slot"></div><div class="control-panel"><div class="control-inline"><div><label for="basis-family">Basis family</label><select id="basis-family">${names.map((name) => `<option value="${escapeHtml(name)}">${escapeHtml(name)}</option>`).join("")}</select></div><div><label for="wood-view">Show</label><select id="wood-view"><option value="fit">Fitted smooth curve</option><option value="basis">Centered basis functions Bⱼ(x)</option></select></div></div><div class="metric-row" id="family-metrics"></div></div>`;
  const select = container.querySelector("#basis-family");
  const viewSelect = container.querySelector("#wood-view");
  const draw = () => {
    const family = state.families[select.value];
    if (viewSelect.value === "basis" && family.columns) {
      container.querySelector(".plot-slot").innerHTML = scatterSvg({
        x: [],
        y: [],
        grid: state.grid,
        basis: family.columns,
        labels: { aria: `${select.value} centered basis functions`, y: "basis value Bⱼ(x)" },
        legend: [{ label: `${select.value} basis columns Bⱼ(x)`, color: "var(--accent)" }],
      });
    } else {
      container.querySelector(".plot-slot").innerHTML = scatterSvg({
        x: data.dataset.x,
        y: data.dataset.y,
        grid: state.grid,
        lines: [{ values: family.prediction, grid: state.grid }],
        legend: [
          { label: "Observations", kind: "dot", color: "var(--muted)" },
          { label: `${select.value} fitted curve`, color: "var(--brand)" },
        ],
      });
    }
    container.querySelector("#family-metrics").innerHTML = `${metric("basis", select.value)}${metric("EDF", family.edf.toFixed(3))}${metric("k", family.k ?? 8)}${family.null_space_dim !== undefined ? metric("null dim", family.null_space_dim) : ""}`;
  };
  select.addEventListener("change", draw);
  viewSelect.addEventListener("change", draw);
  draw();
}

function nullSpaceModel(container, data) {
  const penaltyState = data.states.penalty;
  const D = penaltyState.difference;
  const size = D[0].length;
  const vectors = {
    constant: Array(size).fill(1),
    linear: Array.from({ length: size }, (_, index) => index),
    curved: Array.from({ length: size }, (_, index) => index ** 2),
  };
  container.innerHTML = `<div class="solver-nav">${Object.keys(vectors).map((name) => `<button class="button secondary" type="button" data-vector="${name}">${name}</button>`).join("")}</div><div class="plot-slot"></div><div id="null-vector"></div><div class="metric-row" id="null-metrics"></div>`;
  const draw = (name) => {
    const vector = vectors[name];
    const differences = D.map((row) => row.reduce((sum, value, index) => sum + value * vector[index], 0));
    const norm = differencePenaltyNorm(D, vector);
    if (penaltyState.basis_grid && penaltyState.basis_columns) {
      const fx = penaltyState.basis_columns.map((row) => row.reduce((sum, b, col) => sum + b * vector[col], 0));
      container.querySelector(".plot-slot").innerHTML = scatterSvg({
        x: [],
        y: [],
        grid: penaltyState.basis_grid,
        lines: [{ values: fx, grid: penaltyState.basis_grid }],
        labels: { aria: `Resulting curve f(x) for ${name} coefficients`, y: "f(x) = Bβ" },
        legend: [{ label: `Curve f(x) from ${name} β`, color: "var(--brand)" }],
      });
    }
    container.querySelectorAll("[data-vector]").forEach((button) => button.setAttribute("aria-pressed", button.dataset.vector === name));
    container.querySelector("#null-vector").innerHTML = `<div class="lesson-details"><div><p><strong>β: ${escapeHtml(name)}</strong></p>${matrixTable(vector.map((value) => [value]), "Coefficient pattern")}</div><div><p><strong>D₂β</strong></p>${matrixTable(differences.map((value) => [value]), "Second differences")}</div></div>`;
    container.querySelector("#null-metrics").innerHTML = `${metric("pattern", name)}${metric("||D₂β||", norm.toFixed(3))}${metric("null space?", norm < 1e-12 ? "yes" : "no")}`;
  };
  container.querySelectorAll("[data-vector]").forEach((button) => button.addEventListener("click", () => draw(button.dataset.vector)));
  draw("constant");
}

function centeringModel(container, data) {
  const state = data.states.centering;
  let after = true;
  container.innerHTML = `<div class="plot-slot"></div><div class="control-panel"><button class="button secondary" id="centering-toggle" type="button">Show before projection</button><div id="centering-means"></div></div>`;
  const draw = () => {
    const basisCols = after ? state.columns : (state.before_columns || state.columns);
    container.querySelector(".plot-slot").innerHTML = scatterSvg({
      x: [],
      y: [],
      grid: state.grid,
      basis: basisCols,
      labels: { aria: `${after ? "Centered" : "Uncentered"} basis columns`, y: "basis value" },
      legend: [{ label: after ? "Centered basis columns BZ (avg = 0)" : "Uncentered basis columns B (positive)", color: "var(--accent)" }],
    });
    const means = after ? state.after_means : state.before_means;
    container.querySelector("#centering-means").innerHTML = `<p><strong>${after ? "After" : "Before"} projection: column means</strong></p>${matrixTable(means.map((value) => [value]), "Basis column means")}`;
    container.querySelector("#centering-toggle").textContent = after ? "Show before projection" : "Show after projection";
  };
  container.querySelector("#centering-toggle").addEventListener("click", () => { after = !after; draw(); });
  draw();
}

function constraintsModel(container, data) {
  container.innerHTML = `<div class="plot-slot"></div><div class="control-panel"><label for="constraint-demo">Demonstration</label><select id="constraint-demo"><option value="constraints">Monotonic shape penalty</option><option value="weights">Outlier observation weights</option></select><div class="solver-nav" style="margin-top:10px"><button class="button secondary" id="ordinary-fit" type="button">Ordinary fit</button><button class="button" id="adjusted-fit" type="button">Use additional information</button></div><div class="metric-row" id="constraint-metrics"></div></div>`;
  let adjusted = true;
  const draw = () => {
    const kind = container.querySelector("#constraint-demo").value;
    const state = data.states[kind];
    const shape = kind === "constraints";
    const ordinary = shape ? state.unconstrained : state.unweighted;
    const modified = shape ? state.constrained : state.weighted;
    container.querySelector(".plot-slot").innerHTML = scatterSvg({
      x: state.x,
      y: state.y,
      outliers: shape ? [] : (state.outliers || []),
      grid: state.grid,
      lines: [
        { values: ordinary, grid: state.grid, className: "truth-line", dash: adjusted ? "6 5" : "", width: adjusted ? 2 : 4 },
        { values: modified, grid: state.grid, width: adjusted ? 4 : 2 },
      ],
      legend: [
        { label: "Observations", kind: "dot", color: "var(--muted)" },
        ...(!shape ? [{ label: "Down-weighted outliers", kind: "dot", color: "var(--accent)" }] : []),
        { label: shape ? "Unconstrained fit" : "Unweighted fit", kind: "dashed" },
        { label: shape ? "Monotonic constrained fit" : "Outlier-weighted fit", color: "var(--brand)" },
      ],
    });
    container.querySelector("#ordinary-fit").setAttribute("aria-pressed", !adjusted);
    container.querySelector("#adjusted-fit").setAttribute("aria-pressed", adjusted);
    container.querySelector("#constraint-metrics").innerHTML = shape
      ? `${metric("constraint", "mono_inc")}${metric("showing", adjusted ? "constrained" : "unconstrained")}${metric("penalty", "active set")}`
      : `${metric("outliers", state.outliers.length)}${metric("showing", adjusted ? "weighted" : "unweighted")}${metric("min weight", Math.min(...state.weights).toFixed(3))}`;
  };
  container.querySelector("#constraint-demo").addEventListener("change", draw);
  container.querySelector("#ordinary-fit").addEventListener("click", () => { adjusted = false; draw(); });
  container.querySelector("#adjusted-fit").addEventListener("click", () => { adjusted = true; draw(); });
  draw();
}

function tensorHeatmapModel(container, data) {
  const state = data.states.tensor;
  container.innerHTML = `<div class="plot-slot"></div><div class="control-panel"><label for="tensor-view">Surface to display</label><select id="tensor-view"><option value="tensor">Tensor product te(x₁, x₂)</option><option value="additive">Additive only s(x₁) + s(x₂)</option><option value="truth">True interaction surface</option></select><div class="metric-row" id="tensor-metrics"></div></div>`;
  const select = container.querySelector("#tensor-view");
  const draw = () => {
    const view = select.value;
    const matrix = state[view];
    const flatAll = [...state.truth.flat(), ...state.additive.flat(), ...state.tensor.flat()];
    const minVal = Math.min(...flatAll);
    const maxVal = Math.max(...flatAll);
    const rows = matrix.length;
    const cols = matrix[0].length;
    const size = 280;
    const padL = 44;
    const padT = 16;
    const cell = (size - padT - 30) / rows;
    const colorFor = (v) => {
      const t = (v - minVal) / (maxVal - minVal || 1);
      const hue = t < 0.5 ? 195 : 16;
      const sat = t < 0.5 ? 68 : 74;
      const light = 92 - Math.abs(t - 0.5) * 95;
      return `hsl(${hue} ${sat}% ${light.toFixed(1)}%)`;
    };
    const rects = matrix.flatMap((row, r) => row.map((val, c) => {
      const px = padL + c * cell;
      const py = padT + (rows - 1 - r) * cell;
      return `<rect x="${px.toFixed(1)}" y="${py.toFixed(1)}" width="${(cell + 0.5).toFixed(1)}" height="${(cell + 0.5).toFixed(1)}" fill="${colorFor(val)}"><title>x₁=${state.grid[r].toFixed(2)}, x₂=${state.grid[c].toFixed(2)}, f=${val.toFixed(3)}</title></rect>`;
    })).join("");
    container.querySelector(".plot-slot").innerHTML = `<svg class="plot" viewBox="0 0 360 280" style="max-width:460px;margin:auto" role="img" aria-label="2D surface heatmap for ${escapeHtml(view)}">
        ${rects}
        <text x="${padL + (rows * cell) / 2}" y="${size - 6}" text-anchor="middle">input x₂ (0 → 1)</text>
        <text x="14" y="${padT + (rows * cell) / 2}" text-anchor="middle" transform="rotate(-90 14 ${padT + (rows * cell) / 2})">input x₁ (0 → 1)</text>
      </svg>${legendMarkup([{ label: `Low (${minVal.toFixed(2)})`, color: colorFor(minVal) }, { label: `Mid (${((minVal + maxVal) / 2).toFixed(2)})`, color: colorFor((minVal + maxVal) / 2) }, { label: `High (${maxVal.toFixed(2)})`, color: colorFor(maxVal) }])}`;
    container.querySelector("#tensor-metrics").innerHTML = `${metric("Additive GCV", state.additive_gcv.toFixed(4))}${metric("Tensor GCV", state.tensor_gcv.toFixed(4))}${metric("Additive RSS", state.additive_rss.toFixed(3))}${metric("Tensor RSS", state.tensor_rss.toFixed(3))}`;
  };
  select.addEventListener("change", draw);
  draw();
}

function diagnosticsModel(container, data) {
  const state = data.states.diagnostics;
  container.innerHTML = `<div class="plot-slot"></div><div class="control-panel"><label for="diagnostic-view">Diagnostic view</label><select id="diagnostic-view"><option value="fit">Observations and fitted curve</option><option value="obs-fit">Observed versus fitted (45° diagonal)</option><option value="residual">Residuals versus fitted</option><option value="interval">Mean confidence interval</option><option value="prediction">New-observation prediction interval</option></select><div class="metric-row" id="diagnostic-metrics"></div></div>`;
  const select = container.querySelector("#diagnostic-view");
  const draw = () => {
    const view = select.value;
    if (view === "obs-fit") {
      const domain = extent([...state.fitted, ...data.dataset.y]);
      container.querySelector(".plot-slot").innerHTML = scatterSvg({
        x: state.fitted,
        y: data.dataset.y,
        grid: domain,
        lines: [{ values: domain, grid: domain, className: "truth-line", dash: "6 5", width: 2.5 }],
        labels: { aria: "Observed versus fitted values with 45-degree diagonal", x: "fitted value ŷ", y: "observed response y" },
        legend: [
          { label: "Observations (ŷᵢ, yᵢ)", kind: "dot", color: "var(--muted)" },
          { label: "45° diagonal (y = ŷ)", kind: "dashed" },
        ],
      });
    } else if (view === "residual") {
      const ordered = state.fitted.map((value, index) => ({ fitted: value, residual: state.residual[index] })).sort((a, b) => a.fitted - b.fitted);
      container.querySelector(".plot-slot").innerHTML = scatterSvg({
        x: ordered.map((item) => item.fitted),
        y: ordered.map((item) => item.residual),
        lines: [{ values: ordered.map(() => 0), className: "truth-line", dash: "6 5", width: 2 }],
        labels: { x: "fitted response", y: "residual" },
        legend: [
          { label: "Residuals", kind: "dot", color: "var(--muted)" },
          { label: "Zero residual line", kind: "dashed" },
        ],
      });
    } else if (view === "fit") {
      container.querySelector(".plot-slot").innerHTML = scatterSvg({
        x: data.dataset.x,
        y: data.dataset.y,
        grid: state.grid,
        lines: [{ values: state.prediction, grid: state.grid }],
        legend: [
          { label: "Observations", kind: "dot", color: "var(--muted)" },
          { label: "Fitted smooth", color: "var(--brand)" },
        ],
      });
    } else {
      container.querySelector(".plot-slot").innerHTML = intervalPlot(data, state, view === "prediction" ? "prediction" : "confidence");
    }
    container.querySelector("#diagnostic-metrics").innerHTML = `${metric("view", view)}${metric("EDF", data.states.optimum.edf.toFixed(3))}${metric("λ", data.states.optimum.lam.toExponential(2))}`;
  };
  select.addEventListener("change", draw);
  draw();
}

function inferenceModel(container, data) {
  const state = data.states.inference;
  container.innerHTML = `<div class="plot-slot"></div><div class="control-panel"><label for="interval-type">Interval interpretation</label><select id="interval-type"><option value="confidence">Bayesian 95% CI (Vp, across-the-function)</option><option value="frequentist">Frequentist 95% CI (Ve, sandwich)</option><option value="prediction">New-observation 95% PI (CI + σ̂²)</option></select><div class="metric-row" id="inference-metrics"></div></div>`;
  const select = container.querySelector("#interval-type");
  const draw = () => {
    container.querySelector(".plot-slot").innerHTML = intervalPlot(data, state, select.value);
    const edfText = state.edf ? state.edf[0].toFixed(3) : data.states.optimum.edf.toFixed(3);
    const edf1Text = state.edf1 ? state.edf1[0].toFixed(3) : "—";
    container.querySelector("#inference-metrics").innerHTML = `${metric("approx. F", state.f_statistics[0].toFixed(3))}${metric("p-value", state.p_values[0].toExponential(2))}${metric("EDF", edfText)}${metric("EDF₁ (ref df)", edf1Text)}${metric("max coef SE", Math.max(...state.coefficient_se).toFixed(3))}`;
  };
  select.addEventListener("change", draw);
  draw();
}

export function mountVisual(container, visual, data) {
  const renderers = {
    scatter: () => { container.innerHTML = scatterSvg({ x: data.dataset.x, y: data.dataset.y, labels: visual }); },
    "mean-model": () => meanModel(container, data),
    regression: () => regressionModel(container, data),
    overfitting: () => overfittingModel(container, data),
    basis: () => basisModel(container, data, false),
    "penalty-intro": () => penaltyIntroModel(container, data),
    matrix: () => matrixModel(container, data),
    "transpose-normal": () => transposeModel(container, data),
    projection: () => projectionModel(container, data),
    conditioning: () => conditioningModel(container),
    workflow: () => workflowModel(container, visual),
    "eilers-basis": () => basisModel(container, data, true),
    penalty: () => penaltyModel(container, data),
    solver: () => solverModel(container, visual, data),
    "fit-explorer": () => fitExplorer(container, data, visual),
    "grid-search": () => gridSearchModel(container, data),
    constraints: () => constraintsModel(container, data),
    "tensor-heatmap": () => tensorHeatmapModel(container, data),
    diagnostics: () => diagnosticsModel(container, data),
    "wood-basis": () => woodBasisModel(container, data, visual),
    "null-space": () => nullSpaceModel(container, data),
    centering: () => centeringModel(container, data),
    inference: () => inferenceModel(container, data),
  };
  if (visual && Object.hasOwn(renderers, visual.kind)) renderers[visual.kind]();
  else container.innerHTML = emptySvg("This visual becomes interactive in its lesson.");
}

export function matrixTable(matrix, label = "Matrix") {
  const rows = matrix.map((row) => `<tr>${row.map((value) => `<td class="${value < 0 ? "negative" : ""}">${Number(value).toFixed(3)}</td>`).join("")}</tr>`).join("");
  return `<div class="matrix-wrap"><table class="matrix" aria-label="${escapeHtml(label)}"><tbody>${rows}</tbody></table></div>`;
}
