/**
 * Two small SVG charts that read CSV files: lines over x, and one row per group.
 * Each draws itself to fit its box, has a hover readout and writes its numbers in a table.
 */
export async function csv(url) {
  const answer = await fetch(url);
  if (!answer.ok) throw new Error(`${url}: ${answer.status}`);
  const [head, ...lines] = (await answer.text()).trim().split(/\r?\n/).map((line) => line.split(","));
  return lines.map((cells) => Object.fromEntries(head.map((key, i) => [key, cells[i] !== "" && !isNaN(cells[i]) ? Number(cells[i]) : cells[i]])));
}

/** Runs `draw`. If the data cannot be loaded, says so in the figure instead of leaving a hole. */
export async function figure(id, draw) {
  const el = document.getElementById(id);
  try {
    await draw(el);
  } catch (error) {
    console.error(error);
    el.innerHTML = `<p class="missing">This figure could not load its data. The page has to be opened through a web server, not as a file.</p>`;
  }
}

export const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
const T95 = { 2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262 };
/** Half width of the 95% Student-t interval of the mean. */
export const ci95 = (v) => {
  const m = mean(v);
  return (T95[v.length] * Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1))) / Math.sqrt(v.length);
};
export const minus = (text) => String(text).replace(/-(?=[\d.])/g, "−");
export const percent = (digits = 1) => (v) => minus(`${(v * 100).toFixed(digits)}%`);
export const fixed = (digits = 2) => (v) => minus(v.toFixed(digits));

const NS = "http://www.w3.org/2000/svg";
const make = (tag, attrs, parent) => {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) k === "text" ? (el.textContent = v) : el.setAttribute(k, v);
  parent?.append(el);
  return el;
};
const niceTicks = (lo, hi, count) => {
  const raw = (hi - lo) / count;
  const size = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * size).find((s) => s >= raw);
  const ticks = [];
  for (let t = Math.ceil(lo / step - 1e-9) * step; t <= hi + step * 1e-9; t += step) ticks.push(Math.abs(t) < step * 1e-6 ? 0 : t);
  return ticks;
};
const range = (values, pad) => {
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const room = (hi - lo || Math.abs(hi) || 1) * pad;
  return [lo - room, hi + room];
};

/** Keeps one chart per element: draws now, again when the width changes, and cleans up on redraw. */
function mount(el, height, table, draw) {
  el.classList.add("chart");
  el._watch?.disconnect();
  el.replaceChildren();
  const box = document.createElement("div");
  box.style.position = "relative";
  const tip = document.createElement("div");
  tip.className = "tip";
  tip.hidden = true;
  el.append(box);
  const paint = () => {
    const width = box.clientWidth;
    if (!width) return;
    const svg = make("svg", { viewBox: `0 0 ${width} ${height}`, height, role: "img", "aria-label": el.dataset.label ?? "Chart" });
    box.replaceChildren(svg, tip);
    draw(svg, width, tip);
  };
  el._watch = new ResizeObserver(paint);
  el._watch.observe(box);
  const more = document.createElement("details");
  more.className = "data";
  more.innerHTML = `<summary>Show the numbers</summary><div class="table"><table><thead><tr>${table.head.map((h, i) => `<th${i ? ' class="num"' : ""}>${h}</th>`).join("")}</tr></thead><tbody>${table.rows.map((r) => `<tr>${r.map((c, i) => `<td${i ? ' class="num"' : ""}>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
  el.append(more);
  return box;
}
function moveTip(tip, x, y, width) {
  tip.hidden = false;
  const left = x + 14 + tip.offsetWidth > width ? x - 14 - tip.offsetWidth : x + 14;
  tip.style.transform = `translate(${Math.max(0, left)}px, ${Math.max(0, y)}px)`;
}
function legend(el, series) {
  const old = el.previousElementSibling;
  if (old?.classList.contains("legend")) old.remove();
  if (series.length < 2) return;
  const list = document.createElement("div");
  list.className = "legend";
  list.innerHTML = series.map((s) => `<span style="--c:${s.color}">${s.name}</span>`).join("");
  el.before(list);
}

/**
 * Lines. series: [{ name, color, dash?, points: [{ x, y, lo?, hi? }] }].
 * lo and hi draw a band. `log` gives a base-10 y axis. `zero` marks the line y = 0.
 */
export function lineChart(el, { series, xLabel, yLabel, format = fixed(2), xFormat = String, height = 330, log = false, y, x, zero, dots = false }) {
  legend(el, series);
  const all = series.flatMap((s) => s.points);
  const up = (v) => (log ? Math.log10(v) : v);
  const [y0, y1] = y ? y.map(up) : range(all.flatMap((p) => [p.y, p.lo ?? p.y, p.hi ?? p.y]).map(up), 0.05);
  const [x0, x1] = x ?? [Math.min(...all.map((p) => p.x)), Math.max(...all.map((p) => p.x))];
  const xs = [...new Set(all.map((p) => p.x))].sort((a, b) => a - b);
  const at = series.map((s) => new Map(s.points.map((p) => [p.x, p])));
  const table = { head: [xLabel, ...series.map((s) => s.name)], rows: xs.map((v) => [xFormat(v), ...at.map((m) => (m.has(v) ? format(m.get(v).y) : "–"))]) };
  mount(el, height, table, (svg, width, tip) => {
    const ticks = log ? niceTicks(y0, y1, 6).filter(Number.isInteger) : niceTicks(y0, y1, 5);
    const show = (t) => (log ? minus(`1e${t}`) : format(t));
    const left = 16 + Math.max(...ticks.map((t) => show(t).length)) * 7.4;
    const [top, right, bottom] = [30, 14, 44];
    const px = (v) => left + ((v - x0) / (x1 - x0)) * (width - left - right);
    const py = (v) => height - bottom - ((up(v) - y0) / (y1 - y0)) * (height - top - bottom);
    make("text", { x: 0, y: 13, class: "strong", text: yLabel }, svg);
    for (const t of ticks) {
      const h = py(log ? 10 ** t : t);
      make("line", { x1: left, x2: width - right, y1: h, y2: h, class: "grid" }, svg);
      make("text", { x: left - 8, y: h + 4, "text-anchor": "end", text: show(t) }, svg);
    }
    make("line", { x1: left, x2: width - right, y1: height - bottom, y2: height - bottom, class: "axis" }, svg);
    for (const t of niceTicks(x0, x1, Math.min(8, width / 80))) make("text", { x: px(t), y: height - bottom + 18, "text-anchor": "middle", text: xFormat(+t.toFixed(6)) }, svg);
    make("text", { x: (left + width - right) / 2, y: height - 4, "text-anchor": "middle", class: "strong", text: xLabel }, svg);
    if (zero) make("line", { x1: left, x2: width - right, y1: py(0), y2: py(0), class: "axis", "stroke-width": 2 }, svg);
    for (const s of series) {
      const band = s.points.filter((p) => p.lo !== undefined);
      if (band.length) make("path", { d: `M${band.map((p) => `${px(p.x)},${py(p.hi)}`).join("L")}L${band.slice().reverse().map((p) => `${px(p.x)},${py(p.lo)}`).join("L")}Z`, style: `fill:${s.color}`, opacity: 0.16 }, svg);
    }
    for (const s of series) {
      make("path", { d: `M${s.points.map((p) => `${px(p.x)},${py(p.y)}`).join("L")}`, fill: "none", style: `stroke:${s.color}`, "stroke-width": 2, "stroke-linejoin": "round", ...(s.dash && { "stroke-dasharray": s.dash }) }, svg);
      if (dots) for (const p of s.points) make("circle", { cx: px(p.x), cy: py(p.y), r: 4, style: `fill:${s.color};stroke:var(--bg)`, "stroke-width": 2 }, svg);
    }
    const line = make("line", { y1: top, y2: height - bottom, class: "axis", visibility: "hidden" }, svg);
    const hit = make("rect", { x: left, y: 0, width: Math.max(0, width - left - right), height: height - bottom, fill: "transparent" }, svg);
    hit.addEventListener("pointermove", (e) => {
      const b = svg.getBoundingClientRect();
      const near = xs.reduce((a, v) => (Math.abs(px(v) - (e.clientX - b.left)) < Math.abs(px(a) - (e.clientX - b.left)) ? v : a));
      line.setAttribute("x1", px(near));
      line.setAttribute("x2", px(near));
      line.setAttribute("visibility", "visible");
      tip.innerHTML = `<b>${xLabel} ${xFormat(near)}</b>` + series.map((s, i) => [s, at[i].get(near)]).filter(([, p]) => p).sort((a, b) => b[1].y - a[1].y).map(([s, p]) => `<br><i style="--c:${s.color}"></i>${s.name} ${format(p.y)}`).join("");
      moveTip(tip, px(near), 24, width);
    });
    hit.addEventListener("pointerleave", () => {
      tip.hidden = true;
      line.setAttribute("visibility", "hidden");
    });
  });
}

/**
 * One row per group. rows: [{ name, color, values?, mean, lo?, hi? }].
 * Small dots are single runs, the large dot is the mean, the bar is lo to hi.
 */
export function rowChart(el, { rows, xLabel, format = fixed(2), zero = false, x, intervalName = "95% interval" }) {
  legend(el, []);
  const [x0, x1] = x ?? range([...rows.flatMap((r) => [r.mean, r.lo ?? r.mean, r.hi ?? r.mean, ...(r.values ?? [])]), ...(zero ? [0] : [])], 0.07);
  const height = rows.length * 44 + 50;
  const between = (r) => (r.lo === undefined ? "–" : `${format(r.lo)} to ${format(r.hi)}`);
  mount(el, height, { head: ["", "Mean", intervalName, "Single runs"], rows: rows.map((r) => [r.name, format(r.mean), between(r), r.values?.map(format).join(", ") ?? "–"]) }, (svg, width, tip) => {
    const left = Math.min(width * 0.4, 20 + Math.max(...rows.map((r) => r.name.length)) * 7.6);
    const right = 74;
    const px = (v) => left + ((v - x0) / (x1 - x0)) * (width - left - right);
    const floor = height - 46;
    for (const t of niceTicks(x0, x1, Math.min(6, (width - left - right) / 75))) {
      make("line", { x1: px(t), x2: px(t), y1: 0, y2: floor, class: "grid" }, svg);
      make("text", { x: px(t), y: floor + 18, "text-anchor": "middle", text: format(t) }, svg);
    }
    if (zero) make("line", { x1: px(0), x2: px(0), y1: 0, y2: floor, class: "axis", "stroke-width": 2 }, svg);
    make("text", { x: (left + width - right) / 2, y: height - 4, "text-anchor": "middle", class: "strong", text: xLabel }, svg);
    rows.forEach((r, i) => {
      const cy = i * 44 + 22;
      make("text", { x: 0, y: cy + 4, class: "strong", text: r.name }, svg);
      if (r.lo !== undefined) make("line", { x1: px(r.lo), x2: px(r.hi), y1: cy, y2: cy, style: `stroke:${r.color}`, "stroke-width": 3, "stroke-linecap": "round" }, svg);
      for (const v of r.values ?? []) make("circle", { cx: px(v), cy: cy + 12, r: 3, style: `fill:${r.color}`, opacity: 0.65 }, svg);
      make("circle", { cx: px(r.mean), cy, r: 6, style: `fill:${r.color};stroke:var(--bg)`, "stroke-width": 2 }, svg);
      make("text", { x: width, y: cy + 4, "text-anchor": "end", class: "strong", text: format(r.mean) }, svg);
      const hit = make("rect", { x: 0, y: cy - 22, width, height: 44, fill: "transparent" }, svg);
      hit.addEventListener("pointermove", () => {
        tip.innerHTML = `<b>${r.name}</b><br>mean ${format(r.mean)}${r.lo === undefined ? "" : `<br>${intervalName} ${between(r)}`}${r.values ? `<br>${r.values.length} runs: ${r.values.map(format).join(", ")}` : ""}`;
        moveTip(tip, px(r.mean), cy + 20, width);
      });
      hit.addEventListener("pointerleave", () => (tip.hidden = true));
    });
  });
}
