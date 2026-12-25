"use strict";
const $ = (id) => document.getElementById(id);
const GREEN = "#0F7B5F", ORANGE = "#E8541A", INK = "#0E1116", SOFT = "#565C63", GRID = "#E7E5DD";
const money = (v) => (v < 0 ? "−" : "") + "$" + Math.abs(Math.round(v)).toLocaleString("en-US");
const signed = (v, d = 1) => (v < 0 ? "−" : "+") + Math.abs(v).toFixed(d) + "%";
const pct = (v, d = 1) => (v > 0 && v < 0.1 ? "<0.1%" : v < 100 && v > 99.9 ? ">99.9%" : v.toFixed(d) + "%");
let last = null;

function el(tag, text, attrs = {}) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

/* Form */
function addHolding(ticker = "", weight = 0) {
  const row = el("div", null, { class: "holding" });
  const t = el("input", null, { type: "text", "aria-label": "Ticker", maxlength: 15, autocomplete: "off", spellcheck: "false" });
  const box = el("span", null, { class: "pct" });
  const w = el("input", null, { type: "number", "aria-label": "Weight in percent", min: 0, max: 100, step: "any", inputmode: "decimal" });
  const x = el("button", "×", { type: "button", class: "remove", "aria-label": "Remove ticker" });
  t.value = ticker; w.value = weight;
  x.onclick = () => { row.remove(); refresh(); $("add").focus(); };
  box.append(w); row.append(t, box, x); $("holdings").append(row);
  refresh();
  return t;
}
const rows = () => [...document.querySelectorAll(".holding")].map((r) => {
  const [t, w] = r.querySelectorAll("input");
  return { t, w, ticker: t.value.trim().toUpperCase(), weight: Number(w.value) || 0 };
});
const horizon = (d) => {
  if (d < 252) { const m = Math.round(d / 21); return m === 1 ? "1 month" : m + " months"; }
  const y = Math.round(d / 25.2) / 10; return y === 1 ? "1 year" : y + " years";
};
function refresh() {
  const all = rows(), total = all.reduce((s, r) => s + r.weight, 0);
  $("total").textContent = "Total " + +total.toFixed(2) + "%";
  $("total").className = Math.abs(total - 100) > 0.11 ? "off" : "";
  $("add").disabled = all.length >= 10;
  document.querySelectorAll(".remove").forEach((b) => (b.disabled = all.length === 1));
  $("days-out").textContent = horizon(+$("days").value);
  $("years-out").textContent = $("years").value + ($("years").value === "1" ? " year" : " years");
  $("tail-out").textContent = "worst " + $("tail").value + "%";
}
$("add").onclick = () => addHolding().focus();
$("even").onclick = () => {
  const all = rows(), each = Math.floor(1000 / all.length) / 10;
  all.forEach((r, i) => (r.w.value = i ? each : +(100 - each * (all.length - 1)).toFixed(1)));
  refresh();
};
$("form").addEventListener("input", refresh);

function readForm() {
  const all = rows();
  const blank = all.find((r) => !r.ticker && r.weight > 0);
  if (blank) { blank.t.focus(); throw Error("Enter a ticker for every weight, or remove the row."); }
  const holdings = all.filter((r) => r.ticker).map(({ ticker, weight }) => ({ ticker, weight }));
  if (!holdings.length) { all[0].t.focus(); throw Error("Enter at least one ticker, such as AAPL."); }
  const bad = holdings.find((h) => !/^[A-Z0-9.\-^=]{1,15}$/.test(h.ticker));
  if (bad) throw Error(`"${bad.ticker}" is not a valid ticker.`);
  if (holdings.some((h) => h.weight < 0)) throw Error("Weights can't be negative.");
  const total = holdings.reduce((s, h) => s + h.weight, 0);
  if (Math.abs(total - 100) > 0.11) throw Error(`Weights add up to ${+total.toFixed(2)}%. Change them to total 100%.`);
  const initial = Number($("initial").value);
  if (!(initial >= 100 && initial <= 1e12)) { $("initial").focus(); throw Error("Enter a starting amount of at least $100."); }
  return { holdings, initial, days: +$("days").value, simulations: +$("sims").value,
    lookback_years: +$("years").value, tail_pct: +$("tail").value };
}

async function run(event) {
  event?.preventDefault();
  if ($("run").disabled) return;
  $("message").textContent = "";
  let body;
  try { body = readForm(); } catch (e) { $("message").textContent = e.message; return; }
  $("run").disabled = true; $("run").textContent = "Running simulation…";
  $("results").setAttribute("aria-busy", "true");
  try {
    let res;
    try {
      res = await fetch("/api/simulate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    } catch { throw Error("Can't reach the simulator. Check your connection and run it again."); }
    const data = await res.json().catch(() => null);
    if (!res.ok || !data) {
      const d = data?.detail;
      throw Error(typeof d === "string" ? d : Array.isArray(d) ? d[0].msg.replace(/^Value error, /, "") : "The simulator is not responding. Try again in a minute.");
    }
    last = data;
    render(data);
  } catch (e) {
    $("message").textContent = e.message;
    if (!last) $("headline").textContent = "The simulation didn't run.";
  } finally {
    $("run").disabled = false; $("run").textContent = "Run simulation";
    $("results").setAttribute("aria-busy", "false");
  }
}
$("form").addEventListener("submit", run);
$("show-paths").onchange = () => last && drawFan(last);

/* Charts */
const config = { displayModeBar: false, responsive: true };
const axis = (extra) => ({ gridcolor: GRID, zeroline: false, fixedrange: true, automargin: true, tickfont: { color: SOFT }, title: { font: { color: SOFT, size: 14 } }, ...extra });
const layout = (extra) => ({
  font: { family: "Atkinson, Arial, sans-serif", size: 14, color: INK }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
  margin: { l: 10, r: 16, t: 24, b: 10 }, showlegend: false,
  hoverlabel: { bgcolor: INK, bordercolor: INK, font: { family: "Atkinson, Arial, sans-serif", color: "#fff", size: 14 } }, ...extra,
});
const refLine = (o) => ({ type: "line", line: { color: SOFT, width: 1.5, dash: "6px,4px" }, ...o });

function drawFan(d) {
  const b = d.bands, x = b.days, narrow = $("fan").clientWidth < 560, traces = [];
  const band = (lo, hi, color) => traces.push(
    { x, y: b[lo], mode: "lines", line: { width: 0 }, hoverinfo: "skip" },
    { x, y: b[hi], mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: color, hoverinfo: "skip" });
  band("p5", "p95", "#DDEEE8"); band("p10", "p90", "#BFDFD4"); band("p25", "p75", "#8FC6B4");
  if ($("show-paths").checked) for (const y of d.samples)
    traces.push({ x, y, mode: "lines", line: { width: 1, color: "rgba(14,17,22,.22)" }, hoverinfo: "skip" });
  traces.push({ x, y: b.p50, mode: "lines", line: { width: 2.5, color: "#0A5441" },
    customdata: x.map((_, i) => ["p95", "p90", "p75", "p25", "p10", "p5"].map((k) => money(b[k][i]))),
    text: b.p50.map(money),
    hovertemplate: "Day %{x}<br><b>%{text}</b> median<br>%{customdata[2]} top quarter starts<br>%{customdata[3]} bottom quarter ends<br>%{customdata[1]} best 10% starts<br>%{customdata[4]} worst 10% ends<br>%{customdata[0]} best 5% starts<br>%{customdata[5]} worst 5% ends<extra></extra>" });
  const end = x.length - 1, notes = [["p95", "Best 5% above"], ["p50", "Median"], ["p5", "Worst 5% below"]].map(([k, name]) => ({
    x: 1, xref: "paper", xanchor: "left", y: b[k][end], showarrow: false, align: "left", xshift: 6,
    text: narrow ? money(b[k][end]) : `<b>${money(b[k][end])}</b><br>${name}` }));
  const top = $("show-paths").checked ? Math.max(b.p95[end], ...d.samples.map((s) => Math.max(...s))) : Math.max(...b.p95);
  const bottom = $("show-paths").checked ? Math.min(b.p5[end], ...d.samples.map((s) => Math.min(...s))) : Math.min(...b.p5);
  const pad = (top - bottom) * 0.06;
  Plotly.react("fan", traces, layout({
    margin: { l: 12, r: narrow ? 78 : 128, t: 20, b: 20 }, hovermode: "x", hoverdistance: -1,
    xaxis: axis({ title: { text: "Trading days from today", font: { color: SOFT, size: 14 } }, showgrid: false, range: [0, x[end]],
      showspikes: true, spikemode: "across", spikethickness: 1, spikedash: "solid", spikecolor: SOFT, spikesnap: "data" }),
    yaxis: axis({ tickprefix: "$", tickformat: top >= 10000 ? "~s" : ",", nticks: 7, range: [bottom - pad, top + pad] }),
    shapes: [refLine({ x0: 0, x1: 1, xref: "paper", y0: d.inputs.initial, y1: d.inputs.initial })],
    annotations: [...notes, { x: 0, xref: "paper", xanchor: "left", y: d.inputs.initial, yanchor: "top", xshift: 8, showarrow: false, text: "Start " + money(d.inputs.initial), font: { color: SOFT } }],
  }), config);
}

function drawHist(d) {
  const { edges, share } = d.histogram, start = d.inputs.initial, n = share.length;
  const mid = share.map((_, i) => (edges[i] + edges[i + 1]) / 2);
  const label = share.map((s, i) => `<b>${pct(s)}</b> of runs<br>${i === 0 ? "Below " + money(edges[1]) : i === n - 1 ? "Above " + money(edges[i]) : money(edges[i]) + " to " + money(edges[i + 1])}`);
  Plotly.react("hist", [{ type: "bar", x: mid, y: share, width: edges[1] - edges[0], marker: { color: mid.map((m) => (m < start ? ORANGE : GREEN)), line: { width: 1, color: "#F7F5EF" } }, hovertext: label, hovertemplate: "%{hovertext}<extra></extra>", textposition: "none" }],
    layout({ bargap: 0, margin: { l: 10, r: 16, t: 30, b: 10 },
      xaxis: axis({ tickprefix: "$", tickformat: edges[n] >= 10000 ? "~s" : ",", showgrid: false, nticks: 7, title: { text: "Final value", font: { color: SOFT, size: 14 } } }),
      yaxis: axis({ ticksuffix: "%", nticks: 5, title: { text: "Share of runs", font: { color: SOFT, size: 14 } } }),
      shapes: [refLine({ x0: start, x1: start, y0: 0, y1: 1, yref: "paper" })],
      annotations: [{ x: start, y: 1, yref: "paper", yanchor: "bottom", showarrow: false, text: "Start " + money(start), font: { color: SOFT } }] }), config);
}

function drawCdf(d) {
  const c = d.cumulative, start = d.inputs.initial, lose = 100 - d.results.prob_profit;
  const inside = start > c.value[0] && start < c.value[98];
  Plotly.react("cdf", [{ x: c.value, y: c.probability, mode: "lines", line: { color: GREEN, width: 2 }, text: c.value.map(money), hovertemplate: "<b>%{y}%</b> of runs end<br>at or below %{text}<extra></extra>" }],
    layout({ hovermode: "x", hoverdistance: -1,
      xaxis: axis({ tickprefix: "$", tickformat: c.value[98] >= 10000 ? "~s" : ",", showgrid: false, title: { text: "Final value", font: { color: SOFT, size: 14 } } }),
      yaxis: axis({ ticksuffix: "%", range: [0, 102], tickvals: [0, 25, 50, 75, 100] }),
      shapes: inside ? [refLine({ x0: start, x1: start, y0: 0, y1: 1, yref: "paper" })] : [],
      annotations: inside ? [{ x: start, y: 100, xanchor: "right", yanchor: "top", xshift: -6, showarrow: false, align: "right", text: `Start ${money(start)}<br>${pct(lose)} end at or below`, font: { color: SOFT } }] : [] }), config);
}

/* Tables */
function drawScenarios(d) {
  const max = Math.max(...d.scenarios.map((s) => s.probability));
  $("scenarios").tBodies[0].replaceChildren(...d.scenarios.map((s, i) => {
    const tr = el("tr"), bar = el("div", null, { class: "bar " + (i < 3 ? "loss" : "gain") }), cell = el("td");
    bar.style.width = (s.probability / max) * 100 + "%";
    if (s.probability > 0) cell.append(bar);
    tr.append(el("td", s.label), cell, el("td", pct(s.probability)), el("td", s.average == null ? "None" : money(s.average)));
    return tr;
  }));
}
function shade(v) { // orange, gray, green; kept light so ink text stays readable
  const to = v < 0 ? [241, 150, 116] : [111, 184, 162], mid = [236, 235, 230], k = Math.min(1, Math.abs(v));
  return `rgb(${mid.map((m, i) => Math.round(m + (to[i] - m) * k)).join(",")})`;
}
function drawCorrelation(d) {
  const names = d.assets.map((a) => a.ticker);
  $("corr-section").hidden = names.length < 2;
  const head = el("thead"), hr = el("tr"), body = el("tbody");
  hr.append(el("td"), ...names.map((n) => el("th", n, { scope: "col" }))); head.append(hr);
  d.correlation.forEach((row, i) => {
    const tr = el("tr"); tr.append(el("th", names[i], { scope: "row" }));
    row.forEach((v, j) => {
      const td = el("td", v == null ? "n/a" : v.toFixed(2).replace("-", "−"), { title: `${names[i]} and ${names[j]}` });
      if (v != null) td.style.background = shade(v);
      tr.append(td);
    });
    body.append(tr);
  });
  $("corr").replaceChildren(head, body);
}
function fillRows(table, data) {
  table.tBodies[0].replaceChildren(...data.map((cells) => { const tr = el("tr"); tr.append(...cells.map((c) => el("td", c))); return tr; }));
}
const date = (s) => new Date(s + "T00:00:00Z").toLocaleDateString("en-US", { timeZone: "UTC", month: "short", day: "numeric", year: "numeric" });

function render(d) {
  const r = d.results, i = d.inputs, change = (v) => (v / i.initial - 1) * 100;
  const time = horizon(i.days);
  $("headline").textContent = `After ${time}, 8 in 10 runs leave ${money(i.initial)} between ${money(r.p10)} and ${money(r.p90)}.`;
  $("basis").textContent = `${i.simulations.toLocaleString("en-US")} runs, based on daily prices from ${date(d.history.start)} to ${date(d.history.end)}.` +
    (d.missing.length ? ` No prices found for ${d.missing.join(", ")}, so the other weights were scaled up to 100%.` : "");
  $("f-median").textContent = money(r.median); $("n-median").textContent = signed(change(r.median));
  $("f-mean").textContent = money(r.mean); $("n-mean").textContent = signed(change(r.mean)) + ", pulled up by the best runs";
  $("f-profit").textContent = pct(r.prob_profit); $("n-profit").textContent = `${pct(r.prob_half)} chance of losing half`;
  const loss = i.initial - r.var;
  $("t-var").textContent = `Value at risk, worst ${i.tail_pct}%`;
  $("f-var").textContent = loss > 0 ? money(loss) + " loss" : "No loss";
  $("n-var").textContent = `or worse in ${i.tail_pct}% of runs. They average ${money(r.cvar)}.`;
  if (loss <= 0) $("n-var").textContent = `${100 - i.tail_pct}% of runs end above ${money(r.var)}.`;
  $("detail").hidden = false;
  drawFan(d); drawHist(d); drawCdf(d); drawScenarios(d); drawCorrelation(d);
  fillRows($("assets"), d.assets.map((a) => [a.ticker, a.weight.toFixed(1) + "%", signed(a.annual_return), a.annual_volatility.toFixed(1) + "%"]));
  fillRows($("numbers"), [
    ["Portfolio", d.assets.map((a) => `${a.ticker} ${+a.weight.toFixed(1)}%`).join(", ")],
    ["Starting amount", money(i.initial)], ["Time ahead", `${i.days} trading days (${time})`],
    ["Average daily return", signed(d.portfolio.daily_return, 4)], ["Daily volatility", d.portfolio.daily_volatility.toFixed(4) + "%"],
    ["Average final value", `${money(r.mean)} (${signed(change(r.mean))})`], ["Median final value", `${money(r.median)} (${signed(change(r.median))})`],
    [`Value at the worst ${i.tail_pct}% cutoff (VaR)`, money(r.var)], [`Average of the worst ${i.tail_pct}% (CVaR)`, money(r.cvar)],
    ["Middle 90% of runs", `${money(r.p5)} to ${money(r.p95)}`], ["Chance of a profit", pct(r.prob_profit)],
    ["Chance of losing more than half", pct(r.prob_half)], ["Chance of more than doubling", pct(r.prob_double)],
  ]);
}

[["AAPL", 40], ["MSFT", 40], ["TSLA", 20]].forEach(([t, w]) => addHolding(t, w));
run();
