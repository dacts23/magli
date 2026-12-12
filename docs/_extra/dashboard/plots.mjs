const NS = "http://www.w3.org/2000/svg";

function extent(values) {
  const min = Math.min(...values);
  const max = Math.max(...values);
  return min === max ? [min - 1, max + 1] : [min, max];
}

function pathFor(points, xDomain, yDomain, width = 620, height = 310, padding = 42) {
  const sx = (x) => padding + ((x - xDomain[0]) / (xDomain[1] - xDomain[0])) * (width - 2 * padding);
  const sy = (y) => height - padding - ((y - yDomain[0]) / (yDomain[1] - yDomain[0])) * (height - 2 * padding);
  return points.map((point, index) => `${index ? "L" : "M"}${sx(point.x).toFixed(2)},${sy(point.y).toFixed(2)}`).join(" ");
}

export function linePath(points, xDomain, yDomain, width = 620, height = 310, padding = 42) {
  if (!points.length) return "";
  return pathFor(points, xDomain, yDomain, width, height, padding);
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
  const basisCurves = basis.map((column) => `<path d="${linePath(grid.map((gx, i) => ({ x: gx, y: column[i] })), xDomain, yDomain)}" fill="none" class="basis-line" stroke-width="3"/>`).join("");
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

export function mountVisual(container, visual, data) {
  if (visual.kind === "scatter") {
    const dataset = data.dataset;
    container.innerHTML = scatterSvg({ x: dataset.x, y: dataset.y, labels: visual });
    return;
  }
  container.innerHTML = emptySvg("This visual becomes interactive in its lesson.");
}

export function matrixTable(matrix, label = "Matrix") {
  const rows = matrix.map((row) => `<tr>${row.map((value) => `<td class="${value < 0 ? "negative" : ""}">${Number(value).toFixed(3)}</td>`).join("")}</tr>`).join("");
  return `<div class="matrix-wrap"><table class="matrix" aria-label="${label}"><tbody>${rows}</tbody></table></div>`;
}
