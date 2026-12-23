const $ = id => document.getElementById(id), rating = $("rating");
const make = (tag, cls, text) => { const e = document.createElement(tag); e.className = cls; if (text) e.textContent = text; return e; };

// Bars from zero. "of" is the value at full width.
function bars(where, of, rows) {
  for (const [name, value, cls, tip] of rows) {
    if (value === undefined) { where.append(make("div", "group", name)); continue; }
    const row = make("div", "bar-row"), svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"), rect = document.createElementNS(svg.namespaceURI, "path");
    row.dataset.tip = tip; row.tabIndex = 0;
    rect.setAttribute("class", cls);
    svg.append(rect);
    row.append(svg, make("b", "", `${(Math.round(value * 10 + 1e-6) / 10).toFixed(1)}%`));
    where.append(make("span", "name", name), row);
    new ResizeObserver(() => {
      const w = Math.max(2, row.clientWidth * value / of), r = Math.min(4, w / 2);
      svg.setAttribute("width", w);
      rect.setAttribute("d", `M0 0H${w - r}Q${w} 0 ${w} ${r}V${22 - r}Q${w} 22 ${w - r} 22H0Z`);
    }).observe(row);
  }
}
bars($("flips"), 30, [
  ["RoBERTa"],
  ["A, with ratings", 28.95, "fill-a", "RoBERTa A: 28.95% of 2,289 reviews, mean of 3 runs, ±0.81"],
  ["B, without", 0.60, "fill-b", "RoBERTa B: 0.60%, mean of 3 runs, ±0.05"],
  ["DistilBERT"],
  ["A, with ratings", 1.72, "fill-a", "DistilBERT A: 1.72% on average; the 3 runs gave 0.9, 0.2 and 4.1%"],
  ["B, without", 0.28, "fill-b", "DistilBERT B: 0.28%, mean of 3 runs, ±0.15"],
]);
bars($("injected"), 100, [
  ["Training reviews with a rating"],
  ["none", 93.27, "fill-one", "93.27%, mean of 3 runs. This is version B."],
  ["about 13%", 93.27, "fill-one", "93.27%, mean of 3 runs. This is version A, the reviews as written."],
  ["half", 92.62, "fill-one", "92.62%, mean of 3 runs"],
  ["all", 63.65, "fill-one", "63.65% on average; the 3 runs gave 77.0, 50.4 and 63.6%"],
]);

for (let i = 0; i <= 10; i++) $("ticks").append(make("span", "", i ? String(i) : "none"));
const reviews = await (await fetch("answers.json")).json();
let current = 4;

function draw() {
  const n = Number(rating.value), r = reviews[current];
  $("review").textContent = r.text;
  $("stamp").textContent = n ? `${n}/10` : "";
  $("stamp").hidden = !n;
  rating.setAttribute("aria-valuetext", n ? `${n} out of 10` : "no rating");
  [...$("ticks").children].forEach((t, i) => t.classList.toggle("on", i === n));
  for (const id of ["A", "B"]) {
    const row = $(id), part = c => row.querySelector(c), p = r[id][n], was = r[id][0], neg = p < .5, flip = neg !== was < .5;
    row.classList.toggle("neg", neg);
    row.classList.toggle("flip", flip);
    part(".now").style.left = `${100 * p}%`;
    part(".was").style.left = `${100 * was}%`;
    part(".pull").style.left = `${100 * Math.min(p, was)}%`;
    part(".pull").style.width = `${100 * Math.abs(p - was)}%`;
    part(".word").textContent = neg ? "negative" : "positive";
    part(".sure").textContent = `${Math.floor(100 * (neg ? 1 - p : p))}% sure${flip ? ", changed" : ""}`;
  }
}
rating.oninput = draw;
$("another").onclick = () => { current = (current + 1) % reviews.length; draw(); };
draw();
