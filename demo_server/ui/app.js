"use strict";
const $ = id => document.getElementById(id);
const text = $("text"), rating = $("rating"), status = $("status");
const known = new Map();
let examples = [], current = 0, turn = 0, timer, asking, shown;

const review = () => text.value.replace(/\s+/g, " ").trim();
const rated = (t, n) => n ? `${t} ${n}/10` : t;
const sleep = (ms, signal) => new Promise((ok, no) => {
  const id = setTimeout(ok, ms);
  signal.addEventListener("abort", () => { clearTimeout(id); no(signal.reason); }, { once: true });
});

for (let i = 0; i <= 10; i++) {
  const tick = document.createElement("span");
  tick.textContent = i || "none";
  $("ticks").append(tick);
}

function say(message, bad) {
  status.textContent = message;
  status.classList.toggle("bad", !!bad);
}

// One answer. Waits by itself while the models load or others are first.
async function ask(t, signal) {
  if (known.has(t)) return known.get(t);
  for (let attempt = 0; ; attempt++) {
    const r = await fetch("/predict", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: t }), signal,
    });
    if (r.ok) {
      const a = await r.json();
      if (known.size > 500) known.clear();
      known.set(t, a);
      return a;
    }
    const why = (await r.json().catch(() => ({}))).error;
    if ((r.status !== 503 && r.status !== 429) || attempt > 20) {
      throw new Error(r.status === 413 ? "This review is too long." : "No answer for this text. Try another one.");
    }
    say(why === "loading" ? "The models are starting, about 10 seconds…"
      : r.status === 429 ? "A lot of texts in a short time. One moment…" : "Others are first. One moment…");
    await sleep(1000 * Math.min(Number(r.headers.get("Retry-After")) || 2, 10), signal);
  }
}

function draw(now, before) {
  for (const id of ["A", "B"]) {
    const row = $(id), part = c => row.querySelector(c), p = now[id], was = before[id], neg = p < .5;
    if (!row.classList.contains("live")) { // a new review: start at its own answer, then move
      part(".now").style.left = part(".pull").style.left = `${100 * was}%`;
      part(".pull").style.width = "0";
      row.classList.add("live");
      void row.offsetWidth;
    }
    row.classList.toggle("neg", neg);
    row.classList.toggle("flip", neg !== was < .5);
    part(".now").style.left = `${100 * p}%`;
    part(".was").style.left = `${100 * was}%`;
    part(".pull").style.left = `${100 * Math.min(p, was)}%`;
    part(".pull").style.width = `${100 * Math.abs(p - was)}%`;
    part(".word").textContent = neg ? "negative" : "positive";
    // Rounded down: 99.97 must not read as 100% sure.
    part(".sure").textContent = `${(Math.floor(1000 * (neg ? 1 - p : p)) / 10).toFixed(1)}% sure `;
    if (neg !== was < .5) part(".sure").append(Object.assign(document.createElement("b"), { textContent: "changed" }));
  }
}

function clear() {
  for (const id of ["A", "B"]) {
    $(id).className = "verdict";
    shown = undefined;
    $(id).querySelector(".word").textContent = "";
    $(id).querySelector(".sure").textContent = "";
  }
}

async function run() {
  const mine = ++turn, t = review(), n = Number(rating.value);
  asking?.abort();
  asking = new AbortController();
  $("stamp").hidden = !n;
  $("stamp").textContent = n ? `${n}/10` : "";
  $("hint").textContent = n ? "Added at the end:" : "No rating added";
  rating.setAttribute("aria-valuetext", n ? `${n} out of 10` : "no rating");
  [...$("ticks").children].forEach((tick, i) => tick.classList.toggle("on", i === n));
  say("");
  if (!t) return clear();
  $("models").classList.add("waiting");
  if (t !== shown) clear(); // never show one review's answer next to another review
  const slow = setTimeout(() => status.textContent || say("The models are reading…"), 350);
  try {
    const before = await ask(t, asking.signal);
    const now = await ask(rated(t, n), asking.signal);
    if (mine === turn) { draw(now, before); shown = t; say(""); }
  } catch (error) {
    if (mine === turn) { clear(); say(error instanceof TypeError ? "No connection to the server." : error.message, true); }
  } finally {
    clearTimeout(slow);
    if (mine === turn) $("models").classList.remove("waiting");
  }
}

function show(i) {
  current = (i + examples.length) % examples.length;
  text.value = examples[current].text;
  text.scrollTop = 0;
  $("which").textContent = `Review ${current + 1} of ${examples.length}`;
  $("own").setAttribute("aria-pressed", "false");
  run();
}

function own(empty) {
  $("which").textContent = "Your review";
  $("own").setAttribute("aria-pressed", "true");
  if (empty) { text.value = ""; rating.value = 0; text.focus(); run(); }
}

$("prev").onclick = () => show(current - 1);
$("next").onclick = () => show(current + 1);
$("own").onclick = () => own(true);
text.oninput = () => { own(false); clearTimeout(timer); timer = setTimeout(run, 400); };
rating.oninput = () => { clearTimeout(timer); timer = setTimeout(run, known.has(rated(review(), Number(rating.value))) ? 0 : 120); };
// For presenting: arrow keys move the rating unless you are typing.
addEventListener("keydown", e => {
  if (e.target === text || e.target === rating || e.ctrlKey || e.altKey || e.metaKey) return;
  const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
  if (step) { e.preventDefault(); rating.focus(); rating.value = Number(rating.value) + step; run(); }
});

fetch("/examples.json").then(r => r.json()).then(doc => {
  examples = doc.examples;
  $("rates").textContent = `No. We picked them because model A changes on them. ${doc.rates}`;
  rating.value = 2;
  show(4);
}).catch(() => say("No connection to the server.", true));
