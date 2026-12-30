"use strict";
const $ = (id) => document.getElementById(id);
const stage = $("stage"), desk = $("desk"), chip = $("token");
const PAINT = ["#F2B63C", "#EC7357", "#79B8E3", "#F0A9B8", "#B3A6EA", "#A9CF8D"];
const IDEAS = ["Write a short story about a lighthouse keeper who finds a robot.",
               "Give me three tips for a good presentation, with emojis.", "Why is the sky blue?"];
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const MARK = "\ue000";  // stands in the text where a machine was lost

let info = { layers: 0, width: 0, model: "" };
let machines = [];     // {id, name, speed, ram_mb, range, gone}
let trays = new Map(); // id -> element
let blocks = [];       // one element per layer, in order
let paints = new Map();
let text = "", tokens = 0, active = false, slow = false, marks = [], lastPrompt = "";

const paint = (name) => {
  if (!paints.has(name)) {
    const used = new Set(machines.map((m) => paints.get(m.name)));
    paints.set(name, PAINT.find((c) => !used.has(c)) || PAINT[paints.size % PAINT.length]);
  }
  return paints.get(name);
};
const el = (tag, cls, content) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (content !== undefined) e.textContent = content;
  return e;
};
const count = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const holders = () => machines.filter((m) => m.range && !m.gone);

/* --- the sentence at the top: what is happening right now ---------------------------------------------------- */

let heldUntil = 0, waiting = null;
function say(title, detail, hold = 0) {
  clearTimeout(waiting);
  const left = heldUntil - Date.now();
  if (left > 0 && !hold) { waiting = setTimeout(say, left, title, detail); return; }
  heldUntil = Date.now() + hold;
  if ($("title").textContent !== title) $("title").textContent = title;
  if ($("detail").textContent !== detail) $("detail").textContent = detail;
}

function sayIdle() {
  const here = machines.filter((m) => !m.gone), have = holders();
  if (!here.length) return say("No machines on the table", "Connect a laptop to give the model somewhere to run.");
  if (!have.length) {
    return say(`One AI model, cut into ${info.layers} blocks`,
      `Ask something, and the blocks are dealt out to ${count(here.length, "machine")}. Each one keeps only its own part.`);
  }
  say(`${info.layers} blocks on ${count(have.length, "machine")}`,
    have.length > 1 ? "No machine holds the whole model. They can only answer together."
      : here.length > 1 ? "The others get their share with the next question." : "It is alone, so it has to hold the whole model.");
}

function sayRunning() {
  const n = holders().length;
  say(n === 1 ? "One machine does all the work now" : `Every word passes through ${n === 2 ? "both" : `all ${n}`} machines`,
    n === 1 ? "The others are gone, but the answer goes on."
      : `Each one runs its blocks, then hands ${info.width.toLocaleString("en")} numbers to the next. Pull one out and see what happens.`);
}

/* --- the table ------------------------------------------------------------------------------------------------ */

const spot = new Map(); // id -> {x, w}, where each tray lies
let span = [0, 1];      // from the coordinator to the last tray

function layout() {
  const W = stage.clientWidth, gap = 14, deskW = Math.max(150, W * .12);
  const free = W - deskW - gap * machines.length, least = Math.min(150, free / Math.max(1, machines.length));
  const size = (m) => (m.range ? m.range[1] - m.range[0] : 0);
  let pitch = 60, widths;
  do {
    pitch -= .5;
    widths = machines.map((m) => Math.max(least, size(m) * pitch + 20));
  } while (pitch > 6 && widths.reduce((a, b) => a + b, 0) > free);
  const extra = Math.max(0, free - widths.reduce((a, b) => a + b, 0)) / Math.max(1, machines.length);

  desk.style.width = `${deskW}px`;
  let x = deskW + gap;
  span = [0, W];
  const placed = new Set();
  machines.forEach((m, i) => {
    const w = widths[i] + extra, tray = trays.get(m.id);
    tray.style.left = `${x}px`;
    tray.style.width = `${w}px`;
    spot.set(m.id, { x, w });
    if (m.range) {
      const start = x + (w - size(m) * pitch) / 2;
      for (let k = m.range[0]; k < m.range[1]; k++) {
        put(k, start + (k - m.range[0]) * pitch, pitch, m);
        placed.add(k);
      }
    }
    x += w + gap;
  });
  // Blocks nobody holds yet lie in one row across the table.
  const loose = Math.min(60, (W - deskW - gap) / Math.max(1, blocks.length));
  const from = deskW + gap + (W - deskW - gap - loose * blocks.length) / 2;
  blocks.forEach((b, k) => { if (!placed.has(k)) put(k, from + k * loose, loose, null); });
}

function put(k, x, pitch, m) {
  const b = blocks[k];
  b.x = x + pitch / 2;
  b.style.transitionDelay = `${k * 14}ms, 0ms, 0ms`;  // only the sliding is staggered
  b.style.transform = `translateX(${x}px)`;
  b.style.width = `${pitch - 3}px`;
  b.style.setProperty("--paint", m ? paint(m.name) : "var(--bone)");
  b.classList.toggle("orphan", !!m?.gone);
  b.classList.toggle("loading", !!m?.loading);
  b.firstChild.textContent = pitch >= 21 ? k + 1 : "";
}

function draw() {
  while (blocks.length < info.layers) {
    const b = el("div", "block");
    b.append(el("i"));
    stage.append(b);
    blocks.push(b);
  }
  for (const [id, tray] of trays) if (!machines.some((m) => m.id === id)) { tray.remove(); trays.delete(id); spot.delete(id); }
  for (const m of machines) {
    let tray = trays.get(m.id);
    if (!tray) {
      tray = el("div", "tray");
      const who = el("div", "who"), pull = el("button", "quiet", "Unplug");
      pull.type = "button";
      pull.onclick = () => post("disconnect", { id: m.id });
      who.append(el("b", "", m.name), el("span"), pull);
      pull.setAttribute("aria-label", `Unplug ${m.name}`);
      tray.append(el("div", "well"), who);
      tray.title = `${m.name}: ${m.speed} GFLOP/s, offers ${(m.ram_mb / 1024).toFixed(1)} GB of memory`;
      tray.style.transition = "none";  // appear in place instead of sliding in from the left
      requestAnimationFrame(() => requestAnimationFrame(() => { tray.style.transition = ""; }));
      stage.prepend(tray);
      trays.set(m.id, tray);
    }
    tray.style.setProperty("--paint", paint(m.name));
    tray.classList.toggle("gone", !!m.gone);
    tray.querySelector("span").textContent = m.gone ? "Connection lost"
      : m.range ? `Blocks ${m.range[0] + 1} to ${m.range[1]}`
      : active || holders().length ? "Joins in with the next question" : "Ready";
  }
  stage.classList.toggle("undealt", !machines.some((m) => m.range));
  layout();
}

// Machines stand in the order the data visits them; those without blocks come last.
const order = () => machines.sort((a, b) => (a.range ? a.range[0] : 1e6) - (b.range ? b.range[0] : 1e6) || a.name.localeCompare(b.name));

/* --- the word that travels ------------------------------------------------------------------------------------ */

let trip = null, frame = 0, word = "";
const showable = (s) => (s.trim() ? s.trim().slice(0, 18) : "…");
function setWord(w) {  // the coordinator's tray shows the newest word
  word = w;
  $("newest").textContent = showable(w).slice(0, 12);
}

function ride(from, to, ms, label, next) {
  trip = { from, to, ms, t0: performance.now(), next };
  if (label !== undefined) chip.textContent = label;
  chip.classList.add("on");
  if (!frame) frame = requestAnimationFrame(step);
}
function step(now) {
  frame = 0;
  if (!trip) return;
  const p = Math.min(1, (now - trip.t0) / trip.ms), x = trip.from + (trip.to - trip.from) * p;
  const half = chip.offsetWidth / 2;
  chip.style.transform = `translateX(${Math.max(0, Math.min(stage.clientWidth - half * 2, x - half))}px)`;
  if (!calm.matches) for (const b of blocks) {  // blocks rise as the word passes over them
    const d = (b.x - x) / 44;
    b.firstChild.style.transform = Math.abs(d) < 2.5 ? `translateY(${-13 * Math.exp(-d * d)}px)` : "";
  }
  if (p === 1 && trip.next) { const next = trip.next; trip.next = null; next(); }
  if (trip && !frame && (p < 1 || trip.next)) frame = requestAnimationFrame(step);
}
function park() {
  trip = null;
  chip.classList.remove("on");
  for (const b of blocks) b.firstChild.style.transform = "";
}
// At full speed a word crosses the table in about 40 ms, too fast to see, so the picture shows one trip per second.
function lap() {
  if (!active || slow) return park();
  ride(desk.offsetWidth / 2, span[1], calm.matches ? 4000 : 1000, showable(word), lap);
}
const light = (id) => { for (const [i, t] of trays) t.classList.toggle("busy", i === id); };

/* --- question and answer -------------------------------------------------------------------------------------- */

function inline(target, line) {  // **bold** and loss marks; everything else stays plain text
  line.split(/(\*\*[^*]+\*\*|\ue000)/).forEach((part) => {
    if (part === MARK) {
      const m = el("span", "mark"), lost = marks[inline.n++] || {};
      m.style.setProperty("--paint", lost.paint);
      m.title = `${lost.name} was lost here`;
      target.append(m);
    } else if (part.startsWith("**") && part.endsWith("**") && part.length > 4) target.append(el("strong", "", part.slice(2, -2)));
    else target.append(part);
  });
}
function write() {
  const box = $("answer"), talk = $("talk"), atEnd = talk.scrollHeight - talk.scrollTop - talk.clientHeight < 60;
  box.replaceChildren();
  inline.n = 0;
  for (const line of text.split("\n")) {
    const head = line.match(/^(\ue000?)#{1,6} (.*)$/), p = el("p");
    if (head) { const s = el("strong"); inline(s, head[1] + head[2].replaceAll("**", "")); p.append(s); } else inline(p, line);
    box.append(p);
  }
  if (atEnd) talk.scrollTop = talk.scrollHeight;
}

function busy(on) {
  active = on;
  $("send").textContent = on ? "Stop" : "Ask";
  for (const b of $("ideas").children) b.disabled = on;
}

function finish(r) {
  const out = $("result");
  out.replaceChildren();
  if (r.error) {
    say("The machines cannot answer", r.error.startsWith("not enough memory")
      ? "Together they have too little memory for all blocks. Connect another machine." : "No machine is connected. Connect one and ask again.", 1500);
    return;
  }
  if (r.stopped) { out.append("Stopped."); return sayIdle(); }
  for (const lost of marks) {
    const line = el("span"), m = el("span", "mark");
    m.style.setProperty("--paint", lost.paint);
    line.append(m, `${lost.name} was lost at this mark. `);
    out.append(line);
  }
  out.append(`${count(r.tokens, "token")} in ${r.seconds.toFixed(1)} s${r.cut ? ", stopped at the length limit" : ""}. `);
  if (r.failures && r.same === true && r.failures_before === 0) {
    out.append(el("strong", "", "The same answer, word for word, as the run where nothing failed."));
    say("Same answer, word for word", "A machine was lost on the way, and the result is identical to the run where nothing failed.", 1500);
  } else if (r.failures) {
    if (r.same === true) out.append(el("strong", "", "The same answer, word for word, as last time."));
    else if (r.same === false) out.append("This answer differs from the last run.");
    say("A machine was lost, the answer was not", r.same === null
      ? "Ask the same question again to compare it with a run where nothing fails."
      : "The machines that were left took over its blocks and carried on.", 1500);
  } else {
    if (r.same === true) out.append(el("strong", "", r.failures_before ? "The same answer, word for word, as the run where a machine was lost." : "The same answer, word for word, as last time."));
    else if (r.same === false) out.append("This answer differs from the last run.");
    const n = holders().length;
    say("Done", n === 1 ? "One machine held all the blocks." : `${n} machines wrote this together. Ask it again and unplug one halfway: the answer should stay the same.`);
  }
  if (r.failures || r.same === null) {
    const again = el("button", "quiet", "Ask again");
    again.type = "button";
    again.onclick = () => ask(lastPrompt);
    out.append(" ", again);
  }
  $("talk").scrollTop = $("talk").scrollHeight;
}

/* --- events from the coordinator ------------------------------------------------------------------------------ */

let silence = null, settling = null;
const find = (id) => machines.find((m) => m.id === id);

function sync(e) {  // take over the coordinator's own list of machines
  Object.assign(info, { layers: e.layers, width: e.width, model: e.model });
  $("model").textContent = `${e.model.split(/[\\/]/).pop()}, ${e.layers} blocks`;
  slow = $("slow").checked = e.slow;
  const gone = machines.filter((m) => m.gone && !e.nodes.some((n) => n.id === m.id));
  machines = [...e.nodes, ...(settling ? gone : [])];
  order();
  draw();
}
// Hold the picture for a moment after a loss, so people see which blocks have no home before they move.
let backlog = [];
function later(fn) { settling ? backlog.push(fn) : fn(); }
function settle() {
  settling = null;
  machines = machines.filter((m) => !m.gone);
  const todo = backlog;
  backlog = [];
  todo.forEach((fn) => fn());
  draw();
}

const on = {
  hello(e) {
    clearTimeout(settling);
    settling = null;
    backlog = [];
    sync(e);
    const r = e.run;
    busy(!!r?.active);
    if (r) {
      lastPrompt = r.prompt; text = r.text; tokens = r.tokens; marks = [];
      $("question").textContent = r.prompt;
      document.body.classList.add("asked");
      write();
      if (r.active) lap(); else if (!r.result?.stopped) return finish(r.result);
    }
    active ? sayRunning() : sayIdle();
  },
  state(e) { later(() => { sync(e); if (!active) sayIdle(); }); },
  slow(e) { slow = $("slow").checked = e.on; light(null); if (active) { slow ? park() : lap(); if (!slow) sayRunning(); } },
  start(e) {
    if (settling) { clearTimeout(settling); settle(); }  // finish the picture of the last answer first
    lastPrompt = e.prompt; text = ""; tokens = 0; marks = []; setWord(e.prompt.split(/\s+/)[0]); document.body.classList.add("asked");
    $("question").textContent = e.prompt;
    $("result").replaceChildren();
    busy(true);
    write();
  },
  plan(e) {
    later(() => {
      const before = holders().length;
      for (const m of machines) { m.range = e.plan.find((p) => p.id === m.id)?.range || null; m.loading = !!m.range; }
      order();
      draw();
      if (marks.length) say("The blocks move", "The machines that are left load the missing part of the model.", 1200);
      else if (before) say("The blocks are shared out again", "The group has changed, so each machine gets a new part of the model.", 1200);
      else say("Dealing out the blocks", "Each machine loads only its own part of the model.", 1200);
    });
  },
  loaded(e) { later(() => { const m = find(e.id); if (m) m.loading = false; draw(); }); },
  replay(e) {
    later(() => {
      say("Catching up", `The new owners read the ${e.tokens} tokens so far once, then the answer goes on where it stopped.`, 2400);
      if (!slow) { lap(); sayRunning(); }
    });
  },
  hop(e) {
    clearTimeout(silence);
    const m = find(e.id);
    if (!m) return;
    if (slow) {
      const at = spot.get(e.id), i = machines.indexOf(m), prev = spot.get(machines[i - 1]?.id);
      light(e.id);
      ride(prev ? prev.x + prev.w : desk.offsetWidth / 2, at.x + at.w, 850, i ? `${info.width.toLocaleString("en")} numbers` : showable(word));
      say(`${m.name} is working`, m.range ? `It runs blocks ${m.range[0] + 1} to ${m.range[1]} and passes the result on.` : "");
    }
    silence = setTimeout(() => active && say(`Waiting for ${m.name}`, "It has stopped answering. In a few seconds it counts as gone."), slow ? 2500 : 1300);
  },
  token(e) {
    clearTimeout(silence);
    if (e.n <= tokens) return;  // already in the text this page got when it opened
    const first = !tokens;
    text += e.text; tokens = e.n;
    if (/[\p{L}\p{N}\p{Extended_Pictographic}]/u.test(e.text)) setWord(e.text);
    write();
    if (slow) {
      light(null);
      chip.textContent = showable(e.text);
      say(`Next word: ${showable(e.text)}`, "The coordinator turns the numbers back into a word. Then it goes round again for the next one.", 750);
    } else if (first) { lap(); sayRunning(); }
  },
  lost(e) {
    clearTimeout(silence);
    const m = find(e.id);
    if (!m || m.gone) return;
    m.gone = true;
    m.loading = false;
    if (active && m.range) {
      text += MARK;
      marks.push({ name: m.name, paint: paint(m.name) });
      write();
      park();
    }
    light(null);
    draw();
    say(`${m.name} is gone`, m.range ? `${count(m.range[1] - m.range[0], "block")} ${m.range[1] - m.range[0] === 1 ? "has" : "have"} no home. ${active ? "The answer waits." : "They move with the next question."}` : "It held no blocks, so nothing changes.", 1600);
    clearTimeout(settling);
    settling = setTimeout(settle, 1100);
  },
  done(e) {
    clearTimeout(silence);
    later(() => { busy(false); park(); light(null); draw(); finish(e); });
  },
};

const source = new EventSource("/api/events");
source.onmessage = (m) => { const e = JSON.parse(m.data); on[e.kind]?.(e); };
source.onerror = () => { busy(false); park(); say("No contact with the coordinator", "Start Swarm again. This page reconnects by itself.", 1); };

async function post(path, data = {}) {
  try {
    const r = await fetch(`/api/${path}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });
    if (!r.ok) say("That did not work", (await r.json()).error, 2000);
  } catch { source.onerror(); }
}
function ask(q) { if (q.trim() && !active) post("ask", { text: q }); }

$("ask").onsubmit = (e) => { e.preventDefault(); if (active) return post("stop"); ask($("text").value); $("text").value = ""; };
$("slow").onchange = (e) => post("slow", { on: e.target.checked });
for (const idea of IDEAS) { const b = el("button", "quiet", idea); b.type = "button"; b.onclick = () => ask(idea); $("ideas").append(b); }
addEventListener("resize", layout);

let join = null;
const command = (os, key) => (os === "windows"
  ? `$env:SWARM_TOKEN='${key}'; .venv\\Scripts\\python -m swarm.node --coordinator ${join.address} --name "My laptop"`
  : `SWARM_TOKEN='${key}' .venv/bin/python -m swarm.node --coordinator ${join.address} --name "My laptop"`);
$("connect").onclick = async () => {
  try { join = await (await fetch("/api/join")).json(); } catch { return source.onerror(); }
  $("command").textContent = command(navigator.platform.startsWith("Win") ? "windows" : "mac", "••••••••");
  $("join").showModal();
};
$("close").onclick = () => $("join").close();
for (const b of document.querySelectorAll("[data-os]")) {
  b.onclick = async () => {
    const label = b.textContent;
    try { await navigator.clipboard.writeText(command(b.dataset.os, join.token)); b.textContent = "Copied"; } catch { b.textContent = "Copying was blocked"; }
    setTimeout(() => { b.textContent = label; }, 1500);
  };
}
