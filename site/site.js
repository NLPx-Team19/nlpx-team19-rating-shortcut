const $ = id => document.getElementById(id), rating = $("rating");
const make = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text) e.textContent = text; return e; };

for (const w of document.querySelectorAll(".waffle")) { // 100 squares; a share below one fills part of a square
  const share = Number(w.dataset.share), full = share < 1 ? 0 : Math.round(share);
  for (let i = 0; i < 100; i++) w.append(make("i", i < full ? "hit" : i === 0 ? "part" : ""));
}

for (const [name, value, cls] of [["none", 93.27, ""], ["about 13%", 93.27, ""], ["half", 92.62, ""], ["all", 63.65, "low"]]) {
  const row = make("div", `row ${cls}`), svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"), bar = document.createElementNS(svg.namespaceURI, "path");
  svg.append(bar);
  row.append(svg, make("b", "", `${(Math.round(value * 10 + 1e-6) / 10).toFixed(1)}%`));
  $("injected").append(make("span", "", name), row);
  new ResizeObserver(() => {
    const w = row.clientWidth * value / 100;
    svg.setAttribute("width", w);
    bar.setAttribute("d", `M0 0H${w - 4}Q${w} 0 ${w} 4V18Q${w} 22 ${w - 4} 22H0Z`);
  }).observe(row);
}

for (let i = 0; i <= 10; i++) $("ticks").append(make("span", "", i ? String(i) : "none"));
const reviews = await (await fetch("demo/answers.json")).json();
let current = 4;

function draw() {
  const n = Number(rating.value), r = reviews[current];
  $("review").textContent = r.text;
  $("stamp").textContent = n ? `${n}/10` : "";
  $("stamp").hidden = !n;
  rating.setAttribute("aria-valuetext", n ? `${n} out of 10` : "no rating");
  [...$("ticks").children].forEach((t, i) => t.classList.toggle("on", i === n));
  for (const id of ["A", "B"]) {
    const box = $(id), part = c => box.querySelector(c), p = r[id][n], was = r[id][0], neg = p < .5, flip = neg !== was < .5;
    box.classList.toggle("neg", neg);
    box.classList.toggle("flip", flip);
    part(".now").style.left = `${100 * p}%`;
    part(".was").style.left = `${100 * was}%`;
    part(".pull").style.left = `${100 * Math.min(p, was)}%`;
    part(".pull").style.width = `${100 * Math.abs(p - was)}%`;
    part(".word").textContent = neg ? "negative" : "positive";
    part(".sure").textContent = `${Math.floor(100 * (neg ? 1 - p : p))}% sure `;
    if (flip) part(".sure").append(make("b", "", "changed"));
  }
}
rating.oninput = draw;
$("another").onclick = () => { current = (current + 1) % reviews.length; draw(); };
draw();
