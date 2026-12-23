const $ = id => document.getElementById(id);
const text = $("text"), rating = $("rating"), status = $("status");
const known = new Map();
let examples = [], current = 0, turn = 0, timer, shown;

const review = () => text.value.replace(/\s+/g, " ").trim();
const rated = (t, n) => n ? `${t} ${n}/10` : t;

for (let i = 0; i <= 10; i++) {
  const tick = document.createElement("span");
  tick.textContent = i || "none";
  $("ticks").append(tick);
}

function say(message, bad) {
  status.textContent = message;
  status.classList.toggle("bad", !!bad);
}

// The two published files. Anything else must be picked by hand.
const FILES = {
  A: "378c8316c192f027e8be5d120c246f871d1f1267c826bf67ad6fcf84c8573c48",
  B: "0103c14f47fdac307e7413c982e5ab6f580da0453827c506708e79fb764328a6",
};
// WebAssembly with SIMD, tested with a tiny program. Hardened browsers switch it off.
const canRun = typeof WebAssembly === "object" && WebAssembly.validate(new Uint8Array(
  [0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11]));
const STORE = "models-2", address = id => `models/${id}-${FILES[id].slice(0, 16)}.bin`;
const policy = window.trustedTypes?.createPolicy("page", {
  createScriptURL: u => { if (u !== "worker.js" && u !== "sw.js") throw new TypeError(u); return u; },
});
const script = name => policy ? policy.createScriptURL(name) : name;
let worker, jobs = new Map(), job = 0, ready = false;

function send(message, move = []) {
  if (!worker) {
    worker = new Worker(script("worker.js"), { type: "module" });
    worker.onmessage = ({ data }) => {
      const { ok, no } = jobs.get(data.job);
      jobs.delete(data.job);
      if (data.error) no(new Error(data.error)); else ok(data.value);
    };
    worker.onerror = () => { for (const { no } of jobs.values()) no(new Error("The models stopped. Reload the page to try again.")); jobs.clear(); };
  }
  return new Promise((ok, no) => { jobs.set(++job, { ok, no }); worker.postMessage({ ...message, job }, move); });
}

const hash = async bytes => [...new Uint8Array(await crypto.subtle.digest("SHA-256", bytes))].map(b => b.toString(16).padStart(2, "0")).join("");

async function fetchModel(id, onBytes) {
  const r = await fetch(address(id));
  if (r.status === 503) throw new Error("The models are not available right now. Try again in a minute.");
  if (!r.ok) throw new Error("The download did not work. Try again.");
  // Not from Content-Length: GitHub Pages compresses the files, so that number is too small.
  const bytes = new Uint8Array(249544060), reader = r.body.getReader();
  let at = 0;
  for (let part; !(part = await reader.read()).done; at += part.value.length) {
    if (at + part.value.length > bytes.length) throw new Error("The download did not work. Try again.");
    bytes.set(part.value, at);
    onBytes(part.value.length);
  }
  if (at !== bytes.length || await hash(bytes) !== FILES[id]) throw new Error("The download arrived damaged. Try again.");
  return bytes.buffer;
}

function busy(on, done) {
  $("download").disabled = $("pick").disabled = on;
  $("progress").hidden = !on;
  if (done === undefined) $("progress").removeAttribute("value"); else $("progress").value = done;
}

async function start(get) {
  try {
    busy(true, 0);
    const files = await get();
    say("Starting the models…");
    busy(true);
    for (const id of ["A", "B"]) { const bytes = files[id]; delete files[id]; await send({ id, bytes }, [bytes]); }
    known.clear();
    ready = true;
    $("setup").hidden = true;
    document.body.dataset.models = "ready";
    run();
  } catch (error) {
    $("setup").hidden = false;
    say(error instanceof TypeError ? "No connection. Try again." : error.message, true);
  } finally { busy(false, 0); }
}

const download = () => start(async () => {
  let got = 0;
  const count = n => {
    got += n;
    $("progress").value = got / 499088120;
    const line = `Loading: ${Math.round(got / 1e6)} of 499 MB`;
    if (status.textContent !== line) say(line);
  };
  const files = {};
  for (const id of ["A", "B"]) files[id] = await fetchModel(id, count);
  if (!["127.0.0.1", "localhost"].includes(location.hostname)) try { // keep them for the next visit, if the browser has room
    const store = await caches.open(STORE);
    for (const id of ["A", "B"]) await store.put(address(id), new Response(files[id]));
  } catch { await caches.delete(STORE).catch(() => {}); }
  return files;
});

const picked = list => start(async () => {
  if (list.length !== 2) throw new Error("Pick two files, one for model A and one for model B.");
  const [a, b] = [...list].sort((x, y) => x.name.localeCompare(y.name));
  if (a.size + b.size > 2.2e9) throw new Error("These files are too large for a browser.");
  return { A: await a.arrayBuffer(), B: await b.arrayBuffer() };
});

async function saved() {
  try {
    const store = await caches.open(STORE), files = {};
    for (const id of ["A", "B"]) {
      files[id] = await (await store.match(address(id))).arrayBuffer();
      if (await hash(files[id]) !== FILES[id]) return;
    }
    return files;
  } catch { /* nothing saved */ }
}

async function ask(t) {
  if (known.has(t)) return known.get(t);
  const a = await send({ text: t });
  if (known.size > 500) known.clear();
  known.set(t, a);
  return a;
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
  $("stamp").hidden = !n;
  $("stamp").textContent = n ? `${n}/10` : "";
  $("hint").textContent = n ? "Added at the end:" : "No rating added";
  rating.setAttribute("aria-valuetext", n ? `${n} out of 10` : "no rating");
  [...$("ticks").children].forEach((tick, i) => tick.classList.toggle("on", i === n));
  say("");
  if (!t) return clear();
  if (!ready && !(known.has(t) && known.has(rated(t, n)))) { // saved answers exist only for the six reviews
    clear();
    if (!$("setup").hidden) say(canRun ? "Your own text needs the models. Get them below." : "This browser cannot run the models. See below.");
    return;
  }
  $("models").classList.add("waiting");
  if (t !== shown) clear(); // never show one review's answer next to another review
  const slow = setTimeout(() => status.textContent || say("The models are reading…"), 350);
  try {
    const before = await ask(t);
    if (mine !== turn) return;
    const now = await ask(rated(t, n));
    if (mine === turn) { draw(now, before); shown = t; say(""); }
  } catch (error) {
    if (mine === turn) { clear(); say(error.message, true); }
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

const get = name => fetch(name).then(r => r.json());
Promise.all([get("examples.json"), get("answers.json")]).then(([doc, answers]) => {
  examples = doc.examples;
  $("rates").textContent = `No. We picked them because model A changes on them. ${doc.rates}`;
  if (!ready) for (const a of answers) for (let n = 0; n <= 10; n++) known.set(rated(a.text, n), { A: a.A[n], B: a.B[n] });
  rating.value = 2;
  show(4);
}).catch(() => say("No connection. Reload the page.", true));

// Outside team19.dev/demo/ there is no project page one folder up.
if (!location.pathname.includes("/demo/")) for (const a of document.querySelectorAll('a[href^="../"]')) a.href = "https://team19.dev/" + a.getAttribute("href").slice(3);
$("can").hidden = !canRun;
$("cannot").hidden = canRun;
$("weak").hidden = !(navigator.deviceMemory < 4);
$("download").onclick = download;
$("pick").onclick = () => $("files").click();
$("files").onchange = e => { const list = [...e.target.files]; e.target.value = ""; if (list.length) picked(list); };
$("forget").onclick = async () => { await caches.delete(STORE); $("forget").replaceWith("Deleted."); };

// Without the isolation headers the models get one CPU core. sw.js adds them after one reload; if not, it is only slower.
async function isolate() {
  if (crossOriginIsolated || !navigator.serviceWorker) return;
  try {
    if (sessionStorage.getItem("isolated")) return;
    await navigator.serviceWorker.register(script("sw.js"));
    await Promise.race([navigator.serviceWorker.ready, new Promise(ok => setTimeout(ok, 3000))]);
    sessionStorage.setItem("isolated", "tried");
    location.reload();
    await new Promise(() => {});
  } catch { /* one core, then */ }
}
if (!canRun) $("setup").hidden = false;
else isolate().then(saved).then(files => {
  if (files) start(async () => files);
  else if (["127.0.0.1", "localhost"].includes(location.hostname)) { $("setup").hidden = false; download(); } // run.sh demo already has them on this computer
  else $("setup").hidden = false;
});
