// [WEB APP] Landing page: hand-pose image trail + live results bars.
// Every trail card is a real hand pose (MediaPipe landmarks) taken from the training clips of one PSL word.

const EDGES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const hero = document.getElementById("hero");
const trail = document.getElementById("trail");
const heroWord = document.getElementById("heroWord");
const DPR = Math.min(window.devicePixelRatio || 1, 2);
const W = 176, H = 188;

// ------------------------------------------------------------------ nav background + scroll progress
const nav = document.querySelector(".nav");
const progressBar = document.createElement("div");
progressBar.className = "scroll-progress";
document.body.prepend(progressBar);
const onScroll = () => {
  nav.classList.toggle("solid", window.scrollY > window.innerHeight * 0.6);
  const max = Math.max(document.documentElement.scrollHeight - window.innerHeight, 1);
  progressBar.style.width = `${Math.min(100, (window.scrollY / max) * 100)}%`;
};
window.addEventListener("scroll", onScroll, { passive: true });
onScroll();

// ------------------------------------------------------------------ scroll reveal animations
function initScrollReveal() {
  const groups = [
    [".how h2", 0],
    [".steps li", 80],
    [".results-head h2, .results-head p", 100],
    [".figures .fig", 90],
    [".race", 0],
    [".assignments h2", 0],
    [".phase-grid .phase", 130],
    [".cta h2, .cta p, .cta .btn", 90],
  ];
  const all = [];
  for (const [sel, step] of groups) {
    document.querySelectorAll(sel).forEach((el, i) => {
      el.classList.add("reveal");
      if (step) el.style.setProperty("--delay", `${i * step}ms`);
      all.push(el);
    });
  }
  if (reduceMotion || !("IntersectionObserver" in window)) {
    all.forEach((el) => el.classList.add("in"));
    return;
  }
  const io = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (e.isIntersecting) {
        e.target.classList.add("in");
        io.unobserve(e.target);
      }
    });
  }, { threshold: 0.12, rootMargin: "0px 0px -30px 0px" });
  all.forEach((el) => io.observe(el));
}

// ------------------------------------------------------------------ render one pose into a card canvas
function renderPose(canvas, pose) {
  canvas.width = W * DPR; canvas.height = H * DPR;
  const ctx = canvas.getContext("2d");
  ctx.scale(DPR, DPR);
  const pts = pose.hands.flat();
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  const s = Math.min((W - 30) / Math.max(maxX - minX, 1e-3), (H - 30) / Math.max(maxY - minY, 1e-3));
  const ox = (W - (maxX - minX) * s) / 2, oy = (H - (maxY - minY) * s) / 2;
  // mirrored, so the card looks like a selfie view of the signer
  const P = ([x, y]) => [W - (ox + (x - minX) * s), oy + (y - minY) * s];
  pose.hands.forEach((hand, h) => {
    const q = hand.map(P);
    ctx.strokeStyle = h === 0 && pose.hands.length === 2 ? "#9fd3c7" : "#f0a830";
    ctx.globalAlpha = 0.85; ctx.lineWidth = 2.2; ctx.lineCap = "round";
    for (const [a, b] of EDGES) { ctx.beginPath(); ctx.moveTo(...q[a]); ctx.lineTo(...q[b]); ctx.stroke(); }
    ctx.globalAlpha = 1; ctx.fillStyle = "#f0a830";
    q.forEach(([x, y], k) => { ctx.beginPath(); ctx.arc(x, y, k % 4 === 0 && k ? 3.6 : 2.6, 0, Math.PI * 2); ctx.fill(); });
  });
}

function makeCard(pose) {
  const card = document.createElement("div");
  card.className = "card";
  const c = document.createElement("canvas");
  c.style.width = `${W}px`; c.style.height = `${H}px`;
  renderPose(c, pose);
  const label = document.createElement("span");
  label.textContent = pose.word;
  card.append(c, label);
  return card;
}

// ------------------------------------------------------------------ trail
let poses = [], next = 0, last = null, lastMove = 0, auto = null;
const SPACING = 105;

function spawn(x, y) {
  const pose = poses[next % poses.length];
  next++;
  const card = makeCard(pose);
  trail.appendChild(card);
  const rot = (Math.random() - 0.5) * 14;
  const anim = card.animate([
    { transform: `translate(${x}px, ${y}px) rotate(${rot}deg) scale(.55)`, opacity: 0 },
    { transform: `translate(${x}px, ${y}px) rotate(${rot}deg) scale(1)`, opacity: 1, offset: 0.14 },
    { transform: `translate(${x}px, ${y}px) rotate(${rot}deg) scale(1)`, opacity: 1, offset: 0.62 },
    { transform: `translate(${x}px, ${y + 28}px) rotate(${rot * 1.4}deg) scale(.82)`, opacity: 0 },
  ], { duration: 1500, easing: "cubic-bezier(.2,.7,.2,1)", fill: "forwards" });
  anim.onfinish = () => card.remove();
  while (trail.children.length > 16) trail.firstElementChild.remove();
  heroWord.innerHTML = `PSL word<b>${pose.word}</b>`;
}

function track(x, y) {
  if (!last) { last = { x, y }; spawn(x, y); return; }
  const d = Math.hypot(x - last.x, y - last.y);
  if (d > SPACING) { last = { x, y }; spawn(x, y); }
}

function pointer(e) {
  const r = hero.getBoundingClientRect();
  lastMove = performance.now();
  stopAuto();
  track(e.clientX - r.left, e.clientY - r.top);
}

// autopilot: draws a slow figure-of-eight across the hero when nobody moves the mouse (projector mode)
function startAuto() {
  if (auto || reduceMotion || document.hidden) return;
  const t0 = performance.now();
  const step = (now) => {
    const t = (now - t0) / 1000;
    const r = hero.getBoundingClientRect();
    const narrow = r.width < 700;   // phones: keep the cards above the headline
    const x = r.width * (narrow ? 0.5 + 0.32 * Math.sin(t * 0.8) : 0.6 + 0.28 * Math.sin(t * 0.75));
    const y = r.height * (narrow ? 0.24 + 0.08 * Math.sin(t * 1.6) : 0.4 + 0.22 * Math.sin(t * 1.5));
    track(x, y);
    auto = requestAnimationFrame(step);
  };
  auto = requestAnimationFrame(step);
}
function stopAuto() { if (auto) cancelAnimationFrame(auto); auto = null; }

async function initTrail() {
  poses = await fetch("/static/data/trail_poses.json").then((r) => r.json());
  // shuffle so neighbouring cards are different words
  for (let i = poses.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [poses[i], poses[j]] = [poses[j], poses[i]]; }
  if (reduceMotion) {
    // a still fan of cards instead of motion
    const r = hero.getBoundingClientRect();
    poses.slice(0, 5).forEach((p, i) => {
      const card = makeCard(p);
      card.style.transform = `translate(${r.width * (0.55 + i * 0.08)}px, ${r.height * 0.35}px) rotate(${(i - 2) * 6}deg)`;
      trail.appendChild(card);
    });
    return;
  }
  hero.addEventListener("pointermove", pointer);
  hero.addEventListener("pointerleave", () => { last = null; });
  setInterval(() => { if (performance.now() - lastMove > 2500 && isHeroVisible()) startAuto(); else if (!isHeroVisible()) stopAuto(); }, 500);
  startAuto();
}
const isHeroVisible = () => hero.getBoundingClientRect().bottom > 80;

// ------------------------------------------------------------------ results bars (live from experiments/)
async function initRace() {
  const box = document.getElementById("raceRows");
  try {
    const R = await fetch("/api/results").then((r) => r.json());
    const rows = R.lab4_master.map((r) => ({
      name: r.Model, ours: r.Model === "MATS-Net", value: r["Cross-device Macro-F1"],
      note: r.Model === "MATS-Net" ? "Ours" : "Baseline",
    }));
    box.innerHTML = rows.map((r) => `
      <div class="race-row ${r.ours ? "ours" : ""}">
        <span class="name">${r.name}<small>${r.note}</small></span>
        <span class="track"><span class="bar" data-w="${(100 * r.value).toFixed(1)}"></span></span>
        <span class="val">${(100 * r.value).toFixed(1)}%</span>
      </div>`).join("");
    const grow = () => box.querySelectorAll(".bar").forEach((b) => (b.style.width = `${b.dataset.w}%`));
    if (reduceMotion || !("IntersectionObserver" in window)) return grow();
    const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { grow(); io.disconnect(); } }, { threshold: 0.4 });
    io.observe(box);
  } catch {
    box.textContent = "Start the server (python web/app.py) to load the results.";
  }
}

initScrollReveal();
initTrail();
initRace();
