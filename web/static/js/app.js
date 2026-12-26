// [WEB APP · Week 3] Sign2Voice-PK front end (live recognition, model arena, results).
// Hand tracking runs in the browser with MediaPipe (bundled in /static/vendor/mediapipe);
// recognition runs on the server with the saved MATS-Net weights (src/inference.py).

const $ = (s) => document.querySelector(s);
const HAND_EDGES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const HAND_COLOURS = ["#9fd3c7", "#f0a830"];
const LOCAL_MODEL = "/static/vendor/mediapipe/hand_landmarker.task";
const REMOTE_MODEL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

const state = { info: null, results: null, lastClip: null, landmarker: null, stream: null,
  recording: false, frames: [], liveFrame: new Array(126).fill(0), lastVideoTime: -1, playing: false };

// ------------------------------------------------------------------ tabs
document.querySelectorAll(".tabs button").forEach((btn) => btn.addEventListener("click", () => openTab(btn.dataset.tab)));
function openTab(id) {
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === id)));
  document.querySelectorAll(".panel").forEach((p) => {
    const show = p.id === id;
    p.hidden = !show;
    if (show) {
      // re-trigger entrance animation on every tab switch
      p.style.animation = "none";
      void p.offsetWidth;
      p.style.animation = "";
    }
  });
  history.replaceState(null, "", "#" + id);
  window.scrollTo({ top: 0, behavior: "smooth" });
  requestAnimationFrame(() => { observeReveals(); updateScrollProgress(); });
}

// ------------------------------------------------------------------ scroll progress + reveal + lightbox
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const progressBar = document.createElement("div");
progressBar.className = "scroll-progress";
document.body.prepend(progressBar);
const updateScrollProgress = () => {
  const max = Math.max(document.documentElement.scrollHeight - window.innerHeight, 1);
  progressBar.style.width = `${Math.min(100, (window.scrollY / max) * 100)}%`;
};
window.addEventListener("scroll", updateScrollProgress, { passive: true });
updateScrollProgress();

let revealIO = null;
function observeReveals() {
  const targets = document.querySelectorAll(".block, .stat, .ideas li, .failure");
  targets.forEach((el, idx) => {
    if (!el.classList.contains("reveal")) {
      el.classList.add("reveal");
      const parent = el.parentElement;
      const sibIdx = parent ? [...parent.children].indexOf(el) : idx;
      if (el.matches(".stat, .ideas li, .failure")) el.style.setProperty("--delay", `${Math.min(sibIdx, 8) * 65}ms`);
    }
  });
  if (reduceMotion || !("IntersectionObserver" in window)) {
    targets.forEach((el) => el.classList.add("in"));
    return;
  }
  if (!revealIO) {
    revealIO = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (e.isIntersecting) {
          e.target.classList.add("in");
          revealIO.unobserve(e.target);
        }
      });
    }, { threshold: 0.08, rootMargin: "0px 0px -24px 0px" });
  }
  targets.forEach((el) => { if (!el.classList.contains("in")) revealIO.observe(el); });
}

const retrigger = (el, cls) => {
  if (!el || reduceMotion) return;
  el.classList.remove(cls);
  void el.offsetWidth;
  el.classList.add(cls);
};

// Lightbox zoom for charts and explanation figures
const lightbox = document.createElement("div");
lightbox.className = "lightbox";
lightbox.setAttribute("role", "dialog");
lightbox.setAttribute("aria-modal", "true");
lightbox.innerHTML = `<button class="lightbox-close" type="button" aria-label="Close">×</button><img alt="">`;
document.body.appendChild(lightbox);
const closeLightbox = () => lightbox.classList.remove("open");
lightbox.addEventListener("click", closeLightbox);
lightbox.querySelector(".lightbox-close").addEventListener("click", (e) => { e.stopPropagation(); closeLightbox(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeLightbox(); });
document.addEventListener("click", (e) => {
  const img = e.target.closest(".plot img, .gallery figure img, .explain img, details img");
  if (!img || !img.src) return;
  const lbImg = lightbox.querySelector("img");
  lbImg.src = img.src;
  lbImg.alt = img.alt || "Chart preview";
  lightbox.classList.add("open");
});

// ------------------------------------------------------------------ drawing
const canvas = $("#overlay");
const ctx = canvas.getContext("2d");
function drawFrame(frame126, video = null) {
  const W = canvas.width, H = canvas.height;
  ctx.save();
  ctx.fillStyle = "#0d171a";
  ctx.fillRect(0, 0, W, H);
  // mirrored "selfie" view: easier for the signer
  ctx.translate(W, 0); ctx.scale(-1, 1);
  if (video) {
    ctx.globalAlpha = 0.55;
    ctx.drawImage(video, 0, 0, W, H);
    ctx.globalAlpha = 1;
  }
  for (let h = 0; h < 2; h++) {
    const pts = [];
    let present = false;
    for (let k = 0; k < 21; k++) {
      const i = h * 63 + k * 3;
      const x = frame126[i], y = frame126[i + 1];
      if (x !== 0 || y !== 0) present = true;
      pts.push([x * W, y * H]);
    }
    if (!present) continue;
    ctx.strokeStyle = HAND_COLOURS[h]; ctx.lineWidth = 3;
    for (const [a, b] of HAND_EDGES) { ctx.beginPath(); ctx.moveTo(...pts[a]); ctx.lineTo(...pts[b]); ctx.stroke(); }
    ctx.fillStyle = "#f0a830";
    pts.forEach(([x, y], k) => { ctx.beginPath(); ctx.arc(x, y, k % 4 === 0 ? 6 : 4.5, 0, Math.PI * 2); ctx.fill(); });
  }
  ctx.restore();
}
drawFrame(state.liveFrame);

function chip(text, live = false) {
  $("#stageChipText").textContent = text;
  $("#stageChip").classList.toggle("live", live);
  $("#stageChip").hidden = false;
}

// ------------------------------------------------------------------ camera + MediaPipe
async function createLandmarker() {
  const vision = await import("/static/vendor/mediapipe/vision_bundle.mjs");
  const files = await vision.FilesetResolver.forVisionTasks("/static/vendor/mediapipe/wasm");
  const hasLocal = await fetch(LOCAL_MODEL, { method: "HEAD" }).then((r) => r.ok).catch(() => false);
  const modelAssetPath = hasLocal ? LOCAL_MODEL : REMOTE_MODEL;
  const opts = (delegate) => ({ baseOptions: { modelAssetPath, delegate }, runningMode: "VIDEO", numHands: 2,
    minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5 });
  try { return await vision.HandLandmarker.createFromOptions(files, opts("GPU")); }
  catch { return await vision.HandLandmarker.createFromOptions(files, opts("CPU")); }
}

$("#camBtn").addEventListener("click", async () => {
  const btn = $("#camBtn");
  if (state.stream) { stopCamera(); return; }
  btn.disabled = true; btn.textContent = "Loading hand tracker…";
  try {
    state.landmarker = state.landmarker || await createLandmarker();
    state.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 960, height: 600 }, audio: false });
    const video = $("#video");
    video.srcObject = state.stream;
    await video.play();
    stopPlayback();
    chip("Camera on: hands are tracked live", true);
    $("#recBtn").disabled = false;
    btn.textContent = "Stop camera";
    $("#camStatus").textContent = "Camera on. Hold your hands in view, press Record sign, and sign one word after the countdown.";
    requestAnimationFrame(cameraLoop);
  } catch (err) {
    btn.textContent = "Start camera";
    $("#camStatus").innerHTML = `<span class="error">The camera could not start (${err.message || err}).</span> Allow camera access in the address bar. If this laptop is offline, run python web/download_assets.py once with internet. The clips below work without a camera.`;
  } finally { btn.disabled = false; }
});

function stopCamera() {
  state.stream.getTracks().forEach((t) => t.stop());
  state.stream = null;
  $("#recBtn").disabled = true;
  $("#camBtn").textContent = "Start camera";
  startIdleDemo();
}

function landmarksToFrame(result) {
  // Dataset layout: slot 0 = signer's left hand, slot 1 = signer's right hand (63 values each).
  // MediaPipe's handedness assumes a mirrored image, so on this un-mirrored stream "Left" is the
  // signer's right hand. The server's automatic hand-order check corrects any mismatch.
  const frame = new Array(126).fill(0);
  const used = new Set();
  result.landmarks.forEach((hand, i) => {
    const label = result.handedness?.[i]?.[0]?.categoryName || (i === 0 ? "Left" : "Right");
    let slot = label === "Left" ? 1 : 0;
    if (used.has(slot)) slot = 1 - slot;
    used.add(slot);
    hand.forEach((p, k) => { frame[slot * 63 + k * 3] = p.x; frame[slot * 63 + k * 3 + 1] = p.y; frame[slot * 63 + k * 3 + 2] = p.z; });
  });
  return frame;
}

function cameraLoop() {
  if (!state.stream) return;
  const video = $("#video");
  if (video.currentTime !== state.lastVideoTime && video.readyState >= 2) {
    state.lastVideoTime = video.currentTime;
    const res = state.landmarker.detectForVideo(video, performance.now());
    state.liveFrame = landmarksToFrame(res);
    if (state.recording) state.frames.push(state.liveFrame);
  }
  if (!state.playing) drawFrame(state.liveFrame, video);
  requestAnimationFrame(cameraLoop);
}

// ------------------------------------------------------------------ recording
$("#duration").addEventListener("input", (e) => ($("#durOut").textContent = `${e.target.value} s`));
$("#recBtn").addEventListener("click", async () => {
  const btn = $("#recBtn");
  if (state.recording) return;
  stopPlayback();
  btn.disabled = true;
  const cd = $("#countdown");
  cd.hidden = false;
  for (const n of [3, 2, 1]) { cd.textContent = n; retrigger(cd, "pop"); await sleep(700); }
  cd.hidden = true;
  const seconds = parseFloat($("#duration").value);
  state.frames = []; state.recording = true;
  btn.classList.add("on"); btn.innerHTML = '<span class="rec-dot"></span>Recording…';
  chip("Recording your sign", true);
  const bar = $("#recBar"); bar.hidden = false;
  const t0 = performance.now();
  while (performance.now() - t0 < seconds * 1000) {
    bar.firstElementChild.style.width = `${(100 * (performance.now() - t0)) / (seconds * 1000)}%`;
    await sleep(40);
  }
  state.recording = false; bar.hidden = true;
  btn.classList.remove("on"); btn.innerHTML = '<span class="rec-dot"></span>Record sign'; btn.disabled = false;
  chip("Camera on: hands are tracked live", true);
  const frames = state.frames.slice();
  const withHands = frames.filter((f) => f.some((v) => v !== 0)).length;
  if (frames.length < 10 || withHands < 5) {
    $("#camStatus").innerHTML = `<span class="error">Only ${withHands} of ${frames.length} frames showed a hand.</span> Move your hands into view and record again.`;
    return;
  }
  $("#camStatus").textContent = `Recorded ${frames.length} frames (${withHands} with hands). Recognising…`;
  state.lastClip = { landmarks: frames, label: "Your recording" };
  refreshArenaSources();
  await recognise({ landmarks: frames, hand_mode: $("#handMode").value }, null);
});

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ------------------------------------------------------------------ samples
async function startIdleDemo() {
  if (state.stream || !state.info?.samples.length) return;
  const s = state.info.samples[0];
  chip(`Replaying a real "${pretty(s.word)}" sign from the test set`);
  playSample(s.name);
}

async function playSample(name) {
  // replays the clip's skeleton on the stage and keeps looping it until something else uses the stage
  const data = await api(`/api/sample/${encodeURIComponent(name)}`);
  const token = (state.playToken = (state.playToken || 0) + 1);
  state.playing = true;
  $("#stageMsg").hidden = true;
  while (state.playToken === token && !state.recording) {
    for (const f of data.landmarks) {
      if (state.playToken !== token || state.recording) break;
      drawFrame(f, state.stream ? $("#video") : null);
      await sleep(33);
    }
    await sleep(400);
  }
  if (state.playToken === token) state.playing = false;
}
function stopPlayback() { state.playToken = (state.playToken || 0) + 1; state.playing = false; }

async function runSample(s) {
  state.lastClip = { sample: s.name, label: `${pretty(s.word)} (${sourceName(s.source)})`, word: s.word };
  document.querySelectorAll("#sampleList button").forEach((b) => {
    const idx = +b.dataset.i;
    b.classList.toggle("active", state.info.samples[idx]?.name === s.name);
  });
  if (!state.stream) chip(`Replaying "${pretty(s.word)}", ${sourceName(s.source)}`);
  refreshArenaSources();
  playSample(s.name);
  await recognise({ sample: s.name }, s.word);
}

$("#npyFile").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  form.append("hand_mode", $("#handMode").value);
  await recognise(form, null);
});

// ------------------------------------------------------------------ recognition
async function api(url, body) {
  const opts = body === undefined ? {} : body instanceof FormData ? { method: "POST", body }
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(url, opts);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
}

async function recognise(payload, trueWord) {
  try {
    const res = await api("/api/predict", payload);
    showResult(res, trueWord);
  } catch (err) {
    $("#camStatus").innerHTML = `<span class="error">${err.message}</span>`;
  }
}

const HARD = new Set(["airplane", "arrival"]);
const sourceName = (src) => ({ laptop: "test clip", mobile: "phone camera", webcam: "second webcam" })[src] || src;
function pct(p) { return `${(100 * p).toFixed(1)}%`; }
const pretty = (w) => w.replaceAll("_", " ");

function showResult(r, trueWord) {
  $("#resultEmpty").hidden = true;
  $("#resultBody").hidden = false;
  const from = r.source.includes("__") ? `a ${sourceName(r.source.split("_")[0])}` : r.source === "live recording" ? "your camera" : r.source;
  $("#resSource").textContent = `Recognised from ${from}`;
  $("#resWord").textContent = pretty(r.prediction);
  retrigger($("#resWord"), "pop");
  retrigger($("#result"), "flash");
  $("#resMeter").style.width = pct(r.confidence);
  $("#resConf").textContent = pct(r.confidence);
  const truth = $("#resTruth");
  if (trueWord) {
    const ok = trueWord === r.prediction;
    truth.hidden = false;
    truth.className = `truth ${ok ? "ok" : "no"}`;
    truth.textContent = ok ? `Correct — the clip is "${pretty(trueWord)}".` : `The clip is actually "${pretty(trueWord)}".`;
  } else truth.hidden = true;
  $("#resLat").textContent = `${r.model_latency_ms.toFixed(1)} ms`;
  $("#resHands").textContent = r.hand_order;
  $("#resFrames").textContent = `${r.frames_received} → 60`;
  $("#resTop5").innerHTML = r.top5.map((t, i) =>
    `<li style="--i:${i}"><span>${pretty(t.word)}</span><span class="bar"><span style="width:${pct(t.probability)}"></span></span><span class="p">${pct(t.probability)}</span></li>`).join("");
  drawAttention(r.explanation.frame_attention, r.explanation.key_frames);
  const pts = r.explanation.top_landmarks.slice(0, 3).map((d) => `${d.hand.replace("_", " ")} ${d.landmark.replace("_", " ")}`);
  $("#resKeyPts").textContent = `Key frames ${r.explanation.key_frames.join(", ")}. Most important points: ${pts.join(", ")}.`;
  $("#explainImg").src = `data:image/png;base64,${r.explanation.figure_png}`;
  $("#explainFig").hidden = false;
  $("#camStatus").textContent = `Done in ${r.latency_ms.toFixed(0)} ms (model ${r.model_latency_ms.toFixed(1)} ms).`;
  state.lastWord = r.prediction;
  if ($("#speakToggle").checked) speak(r.prediction);
}

function drawAttention(att, keys) {
  const svg = $("#attnChart");
  const max = Math.max(...att) || 1;
  const pts = att.map((a, i) => `${(i / (att.length - 1)) * 300},${68 - (a / max) * 62}`).join(" ");
  const marks = keys.map((k) => `<line x1="${(k / (att.length - 1)) * 300}" x2="${(k / (att.length - 1)) * 300}" y1="0" y2="70" stroke="#eef4f2" stroke-opacity=".5" stroke-width="1.2" stroke-dasharray="3 3"/>`).join("");
  svg.innerHTML = `${marks}<polygon points="0,70 ${pts} 300,70" fill="rgba(240,168,48,.18)"/><polyline points="${pts}" fill="none" stroke="#f0a830" stroke-width="2"/>`;
}

function speak(word) {
  if (!("speechSynthesis" in window)) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(pretty(word));
  u.rate = 0.95;
  speechSynthesis.speak(u);
}
$("#speakBtn").addEventListener("click", () => state.lastWord && speak(state.lastWord));
$("#toArena").addEventListener("click", () => { openTab("arena"); $("#arenaSource").value = "__last"; runArena(); });

// ------------------------------------------------------------------ arena
function refreshArenaSources() {
  const sel = $("#arenaSource");
  const opts = state.info.samples.map((s) => `<option value="${s.name}">${pretty(s.word)}: ${sourceName(s.source)}${HARD.has(s.word) ? " (every baseline fails)" : ""}</option>`);
  if (state.lastClip) opts.unshift(`<option value="__last">Last clip: ${state.lastClip.label}</option>`);
  const keep = sel.value;
  sel.innerHTML = opts.join("");
  if ([...sel.options].some((o) => o.value === keep)) sel.value = keep;
}

async function runArena() {
  const v = $("#arenaSource").value;
  let payload, trueWord = null;
  if (v === "__last" && state.lastClip) {
    payload = state.lastClip.sample ? { sample: state.lastClip.sample } : { landmarks: state.lastClip.landmarks, hand_mode: $("#handMode").value };
    trueWord = state.lastClip.word || null;
  } else {
    const s = state.info.samples.find((x) => x.name === v);
    payload = { sample: s.name }; trueWord = s.word;
  }
  const btn = $("#arenaRun");
  btn.disabled = true; btn.textContent = "Racing…";
  try {
    const res = await api("/api/compare", payload);
    const tbody = $("#arenaTable tbody");
    tbody.innerHTML = res.results.map((r, i) => {
      const ok = trueWord ? r.prediction === trueWord : null;
      return `<tr class="${r.assignment === 4 ? "mine" : ""}" style="--i:${i}">
        <td class="text"><b>${r.model}</b></td>
        <td class="text"><span class="kind ${r.assignment === 4 ? "ours" : "base"}">${r.assignment === 4 ? "Ours" : "Baseline"}</span></td>
        <td class="text word ${ok === false ? "no" : ok ? "yes" : ""}">${pretty(r.prediction)}${ok === true ? " ✓" : ""}</td>
        <td><div class="conf-cell"><div class="meter"><span style="width:${pct(r.confidence)};background:${r.assignment === 4 ? "var(--amber)" : "var(--base)"}"></span></div>${pct(r.confidence)}</div></td>
        <td class="text">${pretty(r.top3[1].word)} (${pct(r.top3[1].probability)})</td>
        <td>${r.latency_ms.toFixed(2)}</td></tr>`;
    }).join("");
    $("#arenaTable").hidden = false;
    const right = trueWord ? res.results.filter((r) => r.prediction === trueWord).length : null;
    $("#arenaNote").textContent = trueWord
      ? `The clip is "${pretty(trueWord)}". ${right} of 5 models got it right.`
      : "Live recording: there is no ground-truth label, so compare which models agree.";
  } catch (err) {
    $("#arenaNote").innerHTML = `<span class="error">${err.message}</span>`;
  } finally { btn.disabled = false; btn.textContent = "Start the race"; }
}
$("#arenaRun").addEventListener("click", runArena);

// ------------------------------------------------------------------ result tables
function table(el, rows, cols, opts = {}) {
  const head = `<thead><tr>${cols.map((c) => `<th class="${c.text ? "text" : ""}">${c.label}</th>`).join("")}</tr></thead>`;
  const body = rows.map((r) => `<tr class="${opts.best && opts.best(r) ? "best" : ""}">${cols.map((c) => {
    const v = c.fmt ? c.fmt(r[c.key], r) : r[c.key];
    return `<td class="${c.wrap ? "wrap" : c.text ? "text" : ""}">${v ?? ""}</td>`;
  }).join("")}</tr>`).join("");
  el.innerHTML = head + `<tbody>${body}</tbody>`;
}
const f2 = (v) => (100 * v).toFixed(2);
const f1 = (v) => (100 * v).toFixed(1);
const f3 = (v) => Number(v).toFixed(3);

function renderResults(R) {
  const d = R.dataset;
  $("#a3Stats").innerHTML = [
    [d.classes, "PSL words"], [d.clips_kept_primary?.toLocaleString(), "laptop clips kept"],
    [`${d.split_counts?.train} / ${d.split_counts?.validation} / ${d.split_counts?.test}`, "train / validation / test"],
    ["60 × 126", "frames × landmark values"], [`${(100 * (R.leakage[1]?.nn_is_adjacent_take_rate || 0)).toFixed(1)}%`, "near-copy leakage left"],
  ].map(([b, s]) => `<div class="stat"><b>${b}</b><span>${s}</span></div>`).join("");
  table($("#leakTable"), R.leakage, [
    { key: "split", label: "Split method", text: true },
    { key: "nn_is_adjacent_take_rate", label: "Test clips whose closest training clip is a neighbouring take", fmt: (v) => f1(v) + "%" },
    { key: "mean_nn_distance", label: "Mean distance to closest training clip", fmt: (v) => Number(v).toFixed(2) }]);

  $("#curveGallery").innerHTML = [["temporal_cnn", "Temporal CNN"], ["bilstm", "BiLSTM"], ["bigru", "BiGRU"], ["transformer", "Transformer Encoder"]]
    .map(([k, n]) => `<figure><img src="/experiments/learning_curves/${k}_learning_curves.png" alt="${n} learning curves" loading="lazy"><figcaption>${n}: loss and Macro-F1 per epoch, best epoch dashed</figcaption></figure>`).join("");

  const bestA3 = Math.max(...R.lab3_table.map((r) => r.macro_f1));
  table($("#a3Table"), R.lab3_table, [
    { key: "model", label: "Model", text: true }, { key: "accuracy", label: "Accuracy %", fmt: f2 },
    { key: "macro_precision", label: "Macro P %", fmt: f2 }, { key: "macro_recall", label: "Macro R %", fmt: f2 },
    { key: "macro_f1", label: "Macro-F1 %", fmt: f2 }, { key: "weighted_f1", label: "Weighted F1 %", fmt: f2 },
    { key: "roc_auc_macro_ovr", label: "ROC-AUC", fmt: (v) => Number(v).toFixed(4) }, { key: "pr_auc_macro", label: "PR-AUC", fmt: (v) => Number(v).toFixed(4) },
    { key: "ece", label: "ECE", fmt: (v) => Number(v).toFixed(4) }, { key: "params_M", label: "Params (M)", fmt: f3 },
    { key: "latency_ms_per_sample", label: "Latency (ms)", fmt: (v) => Number(v).toFixed(2) }], { best: (r) => r.macro_f1 === bestA3 });

  $("#gapText").innerHTML = R.lab3_gap_analysis.split("\n").filter((l) => l.trim() && !l.startsWith("# ")).map((l) => {
    const t = l.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
    if (l.startsWith("## ")) return `<h4>${t.slice(3)}</h4>`;
    if (l.startsWith("- ")) return `<li>${t.slice(2)}</li>`;
    return `<p>${t}</p>`;
  }).join("");

  table($("#masterTable"), R.lab4_master, [
    { key: "Model", label: "Model", text: true },
    { key: "Params (M)", label: "Params (M)", fmt: f3 }, { key: "Accuracy", label: "Acc %", fmt: f2 },
    { key: "Precision (macro)", label: "Precision %", fmt: f2 }, { key: "Recall (macro)", label: "Recall %", fmt: f2 },
    { key: "Macro-F1", label: "Macro-F1 %", fmt: f2 },
    { key: "ROC-AUC (macro OvR)", label: "ROC / PR-AUC", fmt: (v, r) => `${Number(v).toFixed(4)} / ${Number(r["PR-AUC (macro)"]).toFixed(4)}` },
    { key: "Cross-device Macro-F1", label: "New cameras F1 %", fmt: f1 }, { key: "ECE", label: "ECE", fmt: (v) => Number(v).toFixed(4) },
    { key: "Latency (ms/sample)", label: "Latency (ms)", fmt: (v) => Number(v).toFixed(2) }], { best: (r) => r.Model === "MATS-Net" });

  table($("#ablationTable"), R.lab4_ablation, [
    { key: "variant", label: "Variant", text: true }, { key: "description", label: "What changes", text: true },
    { key: "params_M", label: "Params (M)", fmt: f3 }, { key: "test_macro_f1", label: "Test F1 %", fmt: f2 },
    { key: "delta_test_macro_f1", label: "Δ test", fmt: (v, r) => (r.variant === "A" ? "—" : (100 * v).toFixed(2)) },
    { key: "mobile_data_macro_f1", label: "Phone F1 %", fmt: f1 }, { key: "webcam_data_macro_f1", label: "Webcam F1 %", fmt: f1 },
    { key: "delta_cross_device_macro_f1", label: "Δ new cameras", fmt: (v, r) => (r.variant === "A" ? "—" : (100 * v).toFixed(1)) }],
    { best: (r) => r.variant === "A" });

  $("#failureList").innerHTML = R.lab4_failures.map((f) => `
    <div class="failure">
      <h4>Case ${f.case}: “${pretty(f.true)}” recognised as “${pretty(f.predicted)}” <span class="src">${f.source}</span></h4>
      <p>${f.root_cause_evidence.replace(/->/g, "→")}</p>
      <details><summary>Show the explanation figure</summary>
        <figure><img src="/experiments/failure_cases/case_${f.case}.png" alt="Explanation for failure case ${f.case}" loading="lazy"></figure></details>
    </div>`).join("");
}
$("#cmSelect").addEventListener("change", (e) => {
  const img = $("#cmImg");
  img.src = `/experiments/${e.target.value}/confusion_matrix.png`;
  retrigger(img, "swap");
});

// ------------------------------------------------------------------ boot
(async function boot() {
  try {
    state.info = await api("/api/info");
    $("#sampleList").innerHTML = state.info.samples.map((s, i) =>
      `<button data-i="${i}" style="--i:${i}" class="${HARD.has(s.word) ? "hard" : ""}"><b>${pretty(s.word)}</b><small>${HARD.has(s.word) ? "every baseline fails" : sourceName(s.source)}</small></button>`).join("");
    $("#sampleList").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => runSample(state.info.samples[+b.dataset.i])));
    refreshArenaSources();
    startIdleDemo();
    renderResults(await api("/api/results"));
    observeReveals();
  } catch (err) {
    $("#camStatus").innerHTML = `<span class="error">Server not reachable: ${err.message}</span>`;
  }
  const tab = location.hash.slice(1);
  if (["live", "arena", "a3", "a4"].includes(tab)) openTab(tab);
})();
