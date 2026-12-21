import * as THREE from "three";
import { SparkRenderer, SplatMesh } from "spark";
import { estimateFrame } from "./frame.js";

const $ = (s) => document.querySelector(s);
const canvas = $("#canvas");
const cover = $("#cover");
const nameEl = $("#name");
const pickerBtn = $("#pickerBtn");
const pickerThumb = $("#pickerThumb");
const pickerMenu = $("#pickerMenu");
const pickerList = $("#pickerList");
const galleryEl = $("#gallery");
const galleryGrid = $("#galleryGrid");
const ownGrid = $("#ownGrid");
const ownCount = $("#ownCount");
const nukeBtn = $("#nukeBtn");
const galleryClose = $("#galleryClose");
const statusEl = $("#status");
const statusText = $("#statusText");
const statusOpen = $("#statusOpen");
const progress = $("#progress");
const jobsEl = $("#jobs");
const jobList = $("#jobList");
const walkCluster = $("#walkCluster");
const touchHud = $("#touchHud");
const stickEl = $("#stick");
const stickKnob = $("#stickKnob");
const footerEl = $("#footer");
const fpsBtn = $("#fpsBtn");
const fpsBanner = $("#fpsBanner");
const stepBtn = $("#step");
const axisBtn = $("#axis");
const lightBtn = $("#lightBtn");
const expandBtn = $("#expand");
const helpDialog = $("#helpDialog");
const fileInput = $("#fileInput");

const query = new URLSearchParams(location.search);
const keys = new Set();
const up = new THREE.Vector3(0, 1, 0);
const base = new THREE.Vector3();
const vel = new THREE.Vector3();

const API = "/api/scenes";
const HEADERS = { "x-raumspur": "local" };
const VIDEO = /\.(mp4|mov|m4v|webm|mkv|avi)$/i;
const PHOTO = /\.(jpe?g|heic|heif|png|webp|avif)$/i;
const SPLAT = /\.(spz|ply)$/i;
const TERMINAL = new Set(["ready", "error", "cancelled"]);
// Phones are usually held a little below eye level while filming.
const CAPTURE_HEIGHT = 1.45;

const DEMOS = [
  { id: "47204573", name: "Living Room", score: "87.7% depth", size: "9.6 MB" },
  { id: "48458481", name: "Kitchen", score: "98.7% depth", size: "9.6 MB" },
  { id: "47332000", name: "Modern Bath", score: "93.9% depth", size: "9.4 MB" },
  { id: "45663113", name: "Bathroom", score: "91.4% depth", size: "9.6 MB" },
  { id: "47895341", name: "Home Office", score: "81.5% depth", size: "9.6 MB" },
  { id: "48458660", name: "Bedroom", score: "Side-step pilot", size: "9.6 MB" },
].map((r) => ({
  ...r,
  key: "demo:" + r.id,
  kind: "demo",
  thumb: `../docs/assets/room-${r.id}-800.webp`,
  poster: `../docs/assets/room-${r.id}.webp`,
  url: `../docs/demos/room-${r.id}.spz`,
  sub: `${r.score} · ${r.size}`,
}));

const camera = new THREE.PerspectiveCamera(60, 1, 0.02, 250);
camera.rotation.order = "YXZ";
const scene = new THREE.Scene();

let mesh = null;
let preset = null;
let framing = null;
let ownData = null;
const ORIENT = "/studio-api/orient";
let currentKey = null;
let axisIdx = 0;
let sideStepOn = false;
let sideStepElapsed = 0;
let sideStepOffset = 0;
let activeRequest = null;
let renderer = null;
let library = [];
let backendOnline = false;
let profile = readProfile();
let light = readLight();
let currentRoom = null;
const queue = [];
let uploading = null;
const announced = new Set();
const readyNotes = [];

const look = { yaw: 0, pitch: 0, targetYaw: 0, targetPitch: 0 };
const stickVec = { x: 0, y: 0, pointerId: null };
const AXES = ["+Y", "+Z", "-Y", "-Z", "+X", "-X"];

function readProfile() {
  try {
    return localStorage.getItem("sidestep.method") === "quick" ? "quick" : "sidestep";
  } catch {
    return "sidestep";
  }
}

// Light = 150k-splat copy. Default on touch devices and headsets, whose GPUs choke on 600k.
function readLight() {
  try {
    const saved = localStorage.getItem("sidestep.light");
    if (saved) return saved === "1";
  } catch {}
  return matchMedia("(pointer: coarse)").matches || /OculusBrowser|Quest/.test(navigator.userAgent);
}

function esc(text) {
  return String(text).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
}

/* ---------- Room library ---------- */

function ownEntry(s) {
  const minutes = s.seconds ? Math.max(1, Math.round(s.seconds / 60)) : null;
  const splats = s.splats ? (s.splats / 1000).toFixed(0) + "k splats" : "";
  return {
    key: "own:" + s.id,
    kind: "own",
    id: s.id,
    name: s.title,
    stage: s.stage,
    state: s,
    // Thumbnails exist once camera solving has registered frames.
    thumb: s.registered ? `${API}/${s.id}/thumbs/${Math.floor(s.registered / 2)}.jpg` : "",
    method: s.profile === "sidestep" ? "SideStep" : "COLMAP + 3DGS",
    sub: [splats, s.seconds ? (s.seconds < 90 ? s.seconds + " s" : minutes + " min") : "", s.profile === "sidestep" ? "160 frames" : s.profile === "detail" ? "140 frames" : "64 frames"]
      .filter(Boolean)
      .join(" · "),
  };
}

function ownRooms() {
  return library.map(ownEntry);
}
function readyRooms() {
  return [...ownRooms().filter((r) => r.stage === "ready"), ...DEMOS];
}
function findRoom(key) {
  return readyRooms().find((r) => r.key === key) || null;
}

function stageInfo(s) {
  const steps = s.steps || 1;
  switch (s.stage) {
    case "start":
      return ["Preparing import", 0.03];
    case "prepare":
    case "frames":
      return [s.profile === "sidestep" ? s.message || "Preparing video" : "Extracting frames", 0.06];
    case "model":
      return [s.message === "Loading Pi3X" ? "Loading Pi3X" : "Estimating cameras and depth · Pi3X", 0.12];
    case "seed":
      return ["Seeding surfaces from depth", 0.26];
    case "export":
      return ["Packing SPZ", 0.98];
    case "features":
      return ["Finding image features", 0.11];
    case "matching":
      return ["Matching frames", 0.13];
    case "mapping":
      return [`Solving camera poses${s.frames ? " · " + s.frames + " frames" : ""}`, 0.16];
    case "geometry":
      return ["Refining cameras and depth", 0.26];
    case "depth":
      return ["Estimating depth", 0.3];
    case "training":
      return [`Training splats · ${s.step || 0} / ${steps}`, 0.3 + 0.67 * Math.min(1, (s.step || 0) / steps)];
    case "ready":
      return ["Ready", 1];
    case "cancelled":
      return ["Stopped", 0];
    case "error":
      return [s.message || "Reconstruction failed", 0];
    default:
      return [s.message || s.stage, null];
  }
}

function pickerItem(r) {
  const item = document.createElement("button");
  item.type = "button";
  item.className = "picker-item";
  item.role = "option";
  item.dataset.key = r.key;
  item.setAttribute("aria-selected", String(r.key === currentKey));
  item.innerHTML = `
    <img src="${r.thumb}" alt="" loading="lazy" onerror="this.style.visibility='hidden'" />
    <span class="picker-item-meta">
      <span class="picker-item-name">${esc(r.name)}</span>
      <span class="picker-item-sub">${esc(r.kind === "demo" ? r.sub : r.sub || "Your room")}</span>
    </span>`;
  item.onclick = () => {
    closePicker();
    openRoom(r);
  };
  return item;
}

function card(r) {
  const el = document.createElement("button");
  el.type = "button";
  el.className = "gallery-card";
  el.dataset.key = r.key;
  el.classList.toggle("active", r.key === currentKey);
  const badge = r.kind === "demo" ? r.score : r.method;
  el.innerHTML = `
    <div class="gallery-card-media">
      <img src="${r.thumb}" alt="" onerror="this.style.visibility='hidden'" />
      <span class="gallery-badge">${esc(badge)}</span>
    </div>
    <div class="gallery-card-body">
      <span class="gallery-card-title">${esc(r.name)}</span>
      <span class="gallery-card-size">${esc(r.kind === "demo" ? r.size : r.sub)}</span>
    </div>`;
  if (r.kind === "own") {
    const busy = !TERMINAL.has(r.stage);
    const failed = r.stage === "error" || r.stage === "cancelled";
    el.classList.toggle("busy", busy || failed);
    el.classList.toggle("failed", failed);
    if (busy) {
      const [text, ratio] = stageInfo(r.state);
      const box = document.createElement("div");
      box.className = "card-progress";
      box.innerHTML = `<span>${esc(text)}</span><progress max="1"></progress>`;
      if (ratio !== null) box.querySelector("progress").value = ratio;
      el.querySelector(".gallery-card-media").append(box);
      el.querySelector(".gallery-badge").textContent = "Building";
    }
    if (failed) {
      el.querySelector(".gallery-badge").textContent = r.stage === "error" ? "Failed" : "Stopped";
      const note = document.createElement("div");
      note.className = "card-error";
      note.textContent = r.stage === "cancelled" ? "Stopped before it finished." : r.state.message || "";
      el.append(note);
    }
    const tools = document.createElement("div");
    tools.className = "card-tools";
    tools.append(
      busy
        ? tool("Stop reconstruction", '<rect x="6" y="6" width="12" height="12" rx="2" />', () => cancelJob(r.id))
        : tool(
            "Delete room",
            '<path d="M3 6h18" /><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6" /><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" />',
            () => deleteRoom(r),
          ),
    );
    el.querySelector(".gallery-card-media").append(tools);
    if (!busy && !failed) el.onclick = () => openRoom(r);
  } else {
    el.onclick = () => openRoom(r);
  }
  return el;
}

function tool(label, paths, action) {
  const t = document.createElement("span");
  t.role = "button";
  t.tabIndex = 0;
  t.title = label;
  t.setAttribute("aria-label", label);
  t.innerHTML = `<svg class="icon icon-sm" viewBox="0 0 24 24" aria-hidden="true">${paths}</svg>`;
  const run = (e) => {
    e.stopPropagation();
    e.preventDefault();
    action();
  };
  t.onclick = run;
  t.onkeydown = (e) => (e.key === "Enter" || e.key === " ") && run(e);
  return t;
}

function dropCard() {
  const el = document.createElement("button");
  el.type = "button";
  el.className = "gallery-card drop-card";
  el.innerHTML = `
    <div class="gallery-card-media">
      <svg class="icon icon-lg" viewBox="0 0 24 24" aria-hidden="true">
        <path d="m16 13 5.223 3.482a.5.5 0 0 0 .777-.416V7.87a.5.5 0 0 0-.752-.432L16 10.5" />
        <rect x="2" y="6" width="14" height="12" rx="2" />
      </svg>
      <span>${backendOnline ? "Drop or choose a video" : "Reconstruction server offline"}</span>
      <small>${backendOnline ? "Each video becomes its own room" : "You can still open demo rooms or local .spz files"}</small>
    </div>`;
  el.onclick = () => fileInput.click();
  return el;
}

function renderLibrary() {
  pickerList.innerHTML = "";
  for (const r of readyRooms()) pickerList.append(pickerItem(r));

  ownGrid.innerHTML = "";
  ownGrid.append(dropCard());
  for (const r of ownRooms()) ownGrid.append(card(r));
  const ready = ownRooms().filter((r) => r.stage === "ready").length;
  ownCount.textContent = ready ? `${ready} ready` : "";
  nukeBtn.hidden = !library.length && !queue.length && !uploading;

  if (!galleryGrid.childElementCount) for (const r of DEMOS) galleryGrid.append(card(r));
  galleryGrid.querySelectorAll(".gallery-card").forEach((el) => el.classList.toggle("active", el.dataset.key === currentKey));
  renderJobs();
}

function syncActiveRoomUI(room, customLabel) {
  nameEl.textContent = customLabel || (room ? room.name : "Choose a room");
  if (room) {
    pickerThumb.src = room.thumb;
    pickerThumb.hidden = false;
    pickerThumb.onerror = () => (pickerThumb.hidden = true);
  } else {
    pickerThumb.hidden = true;
  }
  pickerList.querySelectorAll(".picker-item").forEach((el) => {
    el.setAttribute("aria-selected", String(el.dataset.key === currentKey));
  });
  document.querySelectorAll(".gallery-card[data-key]").forEach((el) => {
    el.classList.toggle("active", el.dataset.key === currentKey);
  });
}

/* ---------- Reconstruction server ---------- */

async function refreshLibrary() {
  try {
    const res = await fetch(API, { cache: "no-store" });
    if (!res.ok) throw new Error();
    const data = await res.json();
    backendOnline = !data.missing?.length;
    library = data.scenes || [];
  } catch {
    backendOnline = false;
  }
  for (const s of library) {
    if (s.stage === "ready" && announced.has(s.id)) {
      announced.delete(s.id);
      onRoomReady(ownEntry(s));
    }
  }
  renderLibrary();
  pumpQueue();
  const active = uploading || queue.length || library.some((s) => !TERMINAL.has(s.stage));
  clearTimeout(refreshLibrary.timer);
  refreshLibrary.timer = setTimeout(refreshLibrary, active ? 1500 : 8000);
}

function onRoomReady(room) {
  if (!mesh && !activeRequest) {
    openRoom(room);
    return;
  }
  const job = document.createElement("div");
  job.className = "job done";
  job.innerHTML = `<span class="job-name">${esc(room.name)}</span>`;
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "btn-accent";
  btn.textContent = "Walk inside";
  btn.onclick = () => openRoom(room);
  const stage = document.createElement("span");
  stage.className = "job-stage";
  stage.textContent = "Ready to walk";
  job.append(btn, stage);
  readyNotes.push({ key: room.key, el: job });
  renderJobs();
}

function dismissNote(key) {
  const i = readyNotes.findIndex((n) => n.key === key);
  if (i >= 0) readyNotes.splice(i, 1);
}

function renderJobs() {
  jobList.innerHTML = "";
  const running = library.filter((s) => !TERMINAL.has(s.stage));
  for (const s of running) {
    const [text, ratio] = stageInfo(s);
    const row = document.createElement("div");
    row.className = "job";
    row.innerHTML = `<span class="job-name">${esc(s.title)}</span><span></span><span class="job-stage">${esc(text)}</span><progress max="1"></progress>`;
    if (ratio !== null) row.querySelector("progress").value = ratio;
    jobList.append(row);
  }
  if (uploading) {
    const row = document.createElement("div");
    row.className = "job";
    const pct = Math.round((uploading.progress || 0) * 100);
    row.innerHTML = `<span class="job-name">${esc(uploading.title)}</span><span></span><span class="job-stage">Uploading · ${pct}%</span><progress max="1" value="${uploading.progress || 0}"></progress>`;
    jobList.append(row);
  }
  for (const item of queue) {
    const row = document.createElement("div");
    row.className = "job" + (item.error ? " failed" : "");
    row.innerHTML = `<span class="job-name">${esc(item.title)}</span>`;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.title = "Remove from queue";
    remove.textContent = "✕";
    remove.onclick = () => {
      queue.splice(queue.indexOf(item), 1);
      renderJobs();
    };
    const stage = document.createElement("span");
    stage.className = "job-stage";
    stage.textContent = item.error || "Waiting in queue";
    row.append(remove, stage);
    jobList.append(row);
  }
  for (const note of readyNotes) jobList.append(note.el);
  jobsEl.hidden = !jobList.childElementCount;
}

function enqueue(files) {
  const videos = files.filter((f) => VIDEO.test(f.name));
  const photos = files.filter((f) => PHOTO.test(f.name));
  for (const file of videos) {
    queue.push({ files: [file], title: titleFrom(file.name), profile });
  }
  if (photos.length) {
    if (photos.length < 5) {
      showNotice("Please add at least five photos, or a video.", null, false);
      setTimeout(() => (statusEl.hidden = true), 2600);
    } else {
      // SideStep needs a video; photo sets always go through COLMAP.
      queue.push({ files: photos, title: titleFrom(photos[0].name) + ` (+${photos.length - 1} photos)`, profile: "quick" });
    }
  }
  renderJobs();
  pumpQueue();
}

function titleFrom(name) {
  const stem = name.replace(/\.[^.]+$/, "").replace(/[_]+/g, " ").trim() || "Room";
  return stem.length > 72 ? stem.slice(0, 72) + "…" : stem;
}

function pumpQueue() {
  if (uploading || !queue.length || !backendOnline) return;
  if (library.some((s) => !TERMINAL.has(s.stage))) return;
  const item = queue.find((q) => !q.error);
  if (!item) return;
  queue.splice(queue.indexOf(item), 1);
  upload(item);
}

function upload(item) {
  uploading = { ...item, progress: 0 };
  const form = new FormData();
  form.append("title", item.title.slice(0, 80));
  form.append("profile", item.profile || profile);
  for (const f of item.files) form.append("media", f, f.name);
  const xhr = new XMLHttpRequest();
  uploading.xhr = xhr;
  xhr.open("POST", API);
  for (const [k, v] of Object.entries(HEADERS)) xhr.setRequestHeader(k, v);
  xhr.upload.onprogress = (e) => {
    if (e.lengthComputable) uploading.progress = e.loaded / e.total;
    renderJobs();
  };
  xhr.onload = () => {
    let body = null;
    try {
      body = JSON.parse(xhr.responseText);
    } catch {}
    uploading = null;
    if (xhr.status === 202 && body?.id) {
      announced.add(body.id);
    } else if (xhr.status === 409) {
      queue.unshift(item);
    } else {
      queue.unshift({ ...item, error: body?.detail || `Upload failed (${xhr.status})` });
    }
    refreshLibrary();
  };
  xhr.onabort = () => {
    uploading = null;
    renderJobs();
  };
  xhr.onerror = () => {
    uploading = null;
    queue.unshift({ ...item, error: "Upload interrupted · check the connection" });
    refreshLibrary();
  };
  xhr.send(form);
  renderJobs();
}

// Stop everything, then remove every room folder (splats, frames, cameras, leftover uploads).
async function deleteAll() {
  const count = library.length;
  if (!confirm(`Delete all ${count} room${count === 1 ? "" : "s"} from this machine?\n\nUploaded videos, extracted frames and 3D scenes are removed permanently.`)) return;
  queue.length = 0;
  readyNotes.length = 0;
  announced.clear();
  uploading?.xhr?.abort();
  showNotice("Deleting all rooms…");
  if (currentKey?.startsWith("own:")) unloadRoom();
  for (let attempt = 0; attempt < 40; attempt++) {
    const data = await fetch(API, { cache: "no-store" }).then((r) => r.json()).catch(() => null);
    const scenes = data?.scenes || [];
    if (!scenes.length) break;
    for (const s of scenes) {
      if (TERMINAL.has(s.stage)) await fetch(`${API}/${s.id}`, { method: "DELETE", headers: HEADERS }).catch(() => {});
      else await fetch(`${API}/${s.id}/cancel`, { method: "POST", headers: HEADERS }).catch(() => {});
    }
    await new Promise((r) => setTimeout(r, 750));
  }
  await refreshLibrary();
  showNotice(library.length ? "Some rooms could not be deleted yet. Try again in a moment." : "All rooms deleted.", 1);
  setTimeout(() => (statusEl.hidden = true), 2200);
}

async function cancelJob(id) {
  await fetch(`${API}/${id}/cancel`, { method: "POST", headers: HEADERS }).catch(() => {});
  refreshLibrary();
}

async function deleteRoom(room) {
  if (!confirm(`Delete “${room.name}” from this machine?`)) return;
  const res = await fetch(`${API}/${room.id}`, { method: "DELETE", headers: HEADERS }).catch(() => null);
  if (res?.ok && currentKey === room.key) unloadRoom();
  refreshLibrary();
}

/* ---------- Picker & gallery ---------- */

function openPicker() {
  pickerMenu.hidden = false;
  pickerBtn.setAttribute("aria-expanded", "true");
}
function closePicker() {
  pickerMenu.hidden = true;
  pickerBtn.setAttribute("aria-expanded", "false");
}
pickerBtn.onclick = (e) => {
  e.stopPropagation();
  if (pickerMenu.hidden) openPicker();
  else closePicker();
};
document.addEventListener("click", (e) => {
  if (!pickerMenu.hidden && !pickerMenu.contains(e.target) && !pickerBtn.contains(e.target)) closePicker();
});

function showGallery() {
  closePicker();
  keys.clear();
  syncKeyVisuals();
  galleryClose.hidden = !mesh;
  galleryEl.hidden = false;
}
function hideGallery() {
  galleryEl.hidden = true;
}
$("#galleryTopBtn").onclick = () => {
  if (galleryEl.hidden) showGallery();
  else if (mesh) hideGallery();
};
$("#showGalleryBtn").onclick = showGallery;
nukeBtn.onclick = deleteAll;
galleryClose.onclick = hideGallery;
$("#galleryOpenFile").onclick = () => fileInput.click();
$("#pickerAdd").onclick = () => {
  closePicker();
  fileInput.click();
};

document.querySelectorAll(".quality button").forEach((btn) => {
  btn.setAttribute("aria-checked", String(btn.dataset.profile === profile));
  btn.onclick = () => {
    profile = btn.dataset.profile;
    try {
      localStorage.setItem("sidestep.method", profile);
    } catch {}
    document.querySelectorAll(".quality button").forEach((b) => b.setAttribute("aria-checked", String(b === btn)));
  };
});

function showNotice(message, ratio = null, showFileBtn = false) {
  statusEl.hidden = false;
  statusText.textContent = message;
  statusOpen.hidden = !showFileBtn;
  progress.hidden = showFileBtn;
  if (ratio === null) progress.removeAttribute("value");
  else progress.value = ratio;
}

function setSideStep(on) {
  sideStepOn = on;
  sideStepElapsed = 0;
  stepBtn.setAttribute("aria-pressed", String(on));
}

function syncKeyVisuals() {
  document.querySelectorAll(".kbtn[data-key]").forEach((btn) => {
    btn.classList.toggle("active", keys.has(btn.dataset.key));
  });
}

/* ---------- Scene placement ---------- */

// Align a reconstruction so the floor sits at y = 0 and the capture height is roughly metric.
function frameReconstruction(cameras, pointsBuffer, roll = 0) {
  // Portrait clips whose rotation tag was lost: treat each camera as rolled by quarter turns.
  if (roll) {
    const angle = (roll * Math.PI) / 2;
    cameras = cameras.map((c) => {
      const u = new THREE.Vector3().fromArray(c.up);
      const r = new THREE.Vector3().fromArray(c.forward).cross(u).normalize();
      return { ...c, up: u.multiplyScalar(Math.cos(angle)).addScaledVector(r, Math.sin(angle)).toArray() };
    });
  }
  const data = new Float32Array(pointsBuffer);
  const xyz = new Float32Array((data.length / 7) * 3);
  for (let i = 0, j = 0; i < data.length; i += 7, j += 3) {
    xyz[j] = data[i];
    xyz[j + 1] = data[i + 1];
    xyz[j + 2] = data[i + 2];
  }
  const frame = estimateFrame(cameras, new THREE.BufferAttribute(xyz, 3));
  const upAxis = frame.up.clone().normalize();

  // Median distance from points to their nearest camera: a fallback scale cue (rooms ≈ 3 m deep).
  const dists = [];
  const stride = Math.max(1, Math.ceil(xyz.length / 3 / 4000));
  for (let i = 0; i < xyz.length; i += 3 * stride) {
    let best = Infinity;
    for (const c of cameras) {
      const p = c.position;
      best = Math.min(best, Math.hypot(xyz[i] - p[0], xyz[i + 1] - p[1], xyz[i + 2] - p[2]));
    }
    dists.push(best);
  }
  dists.sort((a, b) => a - b);
  const depth = dists[dists.length >> 1] || 1;
  const depthScale = 3 / depth;

  let scale = frame.height > 1e-6 ? CAPTURE_HEIGHT / frame.height : depthScale;
  const metricFloor = frame.height > 1e-6 && depth * scale > 1.2 && depth * scale < 12;
  if (!metricFloor) scale = depthScale;
  scale = THREE.MathUtils.clamp(scale, 1e-4, 1e4);
  const quat = new THREE.Quaternion().setFromUnitVectors(upAxis, up);
  const floorAlong = metricFloor ? frame.level - frame.height : frame.level - CAPTURE_HEIGHT / scale;
  const mid = cameras[Math.floor(cameras.length / 2)];
  return { quat, scale, offsetY: -floorAlong * scale, start: mid, metric: metricFloor };
}

function placeMesh() {
  if (!mesh) return;
  if (framing) {
    mesh.quaternion.copy(framing.quat);
    mesh.scale.setScalar(framing.scale);
    mesh.position.set(0, framing.offsetY, 0);
  }
}

function applyPoseFromTarget(fromArr, targetArr) {
  base.fromArray(fromArr);
  camera.position.copy(base);
  camera.lookAt(...targetArr);
  look.yaw = look.targetYaw = camera.rotation.y;
  look.pitch = look.targetPitch = camera.rotation.x;
}

function resetView() {
  if (!mesh) return;
  setSideStep(false);
  sideStepOffset = 0;
  vel.set(0, 0, 0);
  if (framing) {
    placeMesh();
    mesh.updateMatrixWorld(true);
    base.fromArray(framing.start.position).applyMatrix4(mesh.matrixWorld);
    const dir = new THREE.Vector3().fromArray(framing.start.forward).applyQuaternion(mesh.quaternion).normalize();
    look.yaw = look.targetYaw = Math.atan2(-dir.x, -dir.z);
    look.pitch = look.targetPitch = THREE.MathUtils.clamp(Math.asin(dir.y), -0.6, 0.6);
    camera.position.copy(base);
    camera.rotation.set(look.pitch, look.yaw, 0, "YXZ");
  } else if (preset) {
    mesh.quaternion.fromArray(preset.quat).normalize();
    if (typeof preset.yaw === "number" && typeof preset.pitch === "number") {
      base.fromArray(preset.pos);
      look.yaw = look.targetYaw = preset.yaw;
      look.pitch = look.targetPitch = preset.pitch;
      camera.position.copy(base);
      camera.rotation.set(look.pitch, look.yaw, 0, "YXZ");
    } else {
      applyPoseFromTarget(preset.pos, preset.target);
    }
  } else {
    const [sign, letter] = AXES[axisIdx];
    const normal = new THREE.Vector3();
    normal[letter.toLowerCase()] = sign === "+" ? 1 : -1;
    mesh.quaternion.setFromUnitVectors(normal, up);
    axisBtn.querySelector("span").textContent = AXES[axisIdx] + " up";
    mesh.updateMatrixWorld(true);
    const bounds = mesh.getBoundingBox().clone().applyMatrix4(mesh.matrixWorld);
    bounds.getCenter(base);
    base.z += Math.max(0.5, bounds.getSize(new THREE.Vector3()).length() * 0.22);
    camera.position.copy(base);
    look.yaw = look.targetYaw = 0;
    look.pitch = look.targetPitch = 0;
    camera.rotation.set(0, 0, 0, "YXZ");
  }
}

/* ---------- Loading ---------- */

async function downloadUrl(url, signal, label = "scene") {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error("Missing scene");
  const total = Number(response.headers.get("content-length") || 0);
  if (!response.body) return new Uint8Array(await response.arrayBuffer());
  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    showNotice(
      `Downloading ${label} · ` + (loaded / 1e6).toFixed(1) + (total ? " / " + (total / 1e6).toFixed(1) : "") + " MB",
      total ? loaded / total : null,
    );
  }
  return new Uint8Array(await new Blob(chunks).arrayBuffer());
}

let presetsCache = null;
async function fetchPresets(signal) {
  if (presetsCache) return presetsCache;
  try {
    const res = await fetch("../docs/demos/presets.json", { signal });
    if (res.ok) return (presetsCache = await res.json());
  } catch {}
  return {};
}

function showCover(src) {
  if (!src) {
    cover.hidden = true;
    return;
  }
  cover.src = src;
  cover.style.opacity = "1";
  cover.hidden = false;
  cover.onerror = () => (cover.hidden = true);
}

function openRoom(room) {
  hideGallery();
  dismissNote(room.key);
  renderJobs();
  if (room.kind === "demo") {
    const lite = `/studio-api/demos/room-${room.id}.spz`;
    return loadScene({ room, url: light ? lite : room.url, fallback: light ? room.url : null, lite: true });
  }
  if (room.state.profile !== "sidestep") return loadScene({ room, url: `${API}/${room.id}/scene.ply`, own: true });
  const full = `/studio-api/rooms/${room.id}/scene.spz`;
  const lite = `/studio-api/rooms/${room.id}/scene-light.spz`;
  return loadScene({ room, url: light ? lite : full, fallback: light ? full : null, own: true, lite: true });
}

async function loadScene({ room = null, url = null, file = null, own = false, label = null, fallback = null, lite = false }) {
  activeRequest?.abort();
  activeRequest = new AbortController();
  const { signal } = activeRequest;
  const name = file ? file.name : label || room?.name || "Scene";
  currentKey = room?.key || null;
  syncActiveRoomUI(room, room ? null : name);
  showCover(room?.poster || (own ? room.thumb : null));
  showNotice(file ? "Reading local file…" : "Loading " + name + "…");

  let next = null;
  try {
    let pose = null;
    let frameNext = null;
    if (room?.kind === "demo") pose = (await fetchPresets(signal))[room.id] || null;
    let ownNext = null;
    if (own) {
      const [cams, pts, orient] = await Promise.all([
        fetch(`${API}/${room.id}/cameras.json`, { signal }).then((r) => (r.ok ? r.json() : Promise.reject())),
        fetch(`${API}/${room.id}/points.bin`, { signal }).then((r) => (r.ok ? r.arrayBuffer() : Promise.reject())),
        fetch(`${ORIENT}/${room.id}`, { signal, cache: "no-store" })
          .then((r) => (r.ok ? r.json() : { roll: 0 }))
          .catch(() => ({ roll: 0 })),
      ]);
      ownNext = { id: room.id, cameras: cams.cameras, points: pts, roll: orient.roll || 0 };
      frameNext = frameReconstruction(ownNext.cameras, pts, ownNext.roll);
    }
    let bytes;
    if (file) bytes = new Uint8Array(await file.arrayBuffer());
    else {
      try {
        bytes = await downloadUrl(url, signal, own ? "room" : "scene");
      } catch (err) {
        if (!fallback || signal.aborted) throw err;
        // No light copy (older room, or demo outside the Studio host): load the full one.
        bytes = await downloadUrl(fallback, signal, own ? "room" : "scene");
        lite = false;
      }
    }
    if (signal.aborted) return;

    showNotice("Building 3D Gaussians…", 0.96);
    next = new SplatMesh({ fileBytes: bytes, fileName: file?.name || url.split("/").pop() });
    await next.initialized;
    if (signal.aborted) {
      next.dispose();
      return;
    }

    if (mesh) {
      scene.remove(mesh);
      mesh.dispose();
    }
    mesh = next;
    scene.add(mesh);
    preset = pose;
    framing = frameNext;
    ownData = ownNext;
    axisIdx = 0;
    resetView();
    setSideStep(false);

    axisBtn.hidden = Boolean(pose);
    currentRoom = room;
    lightBtn.hidden = !lite;
    syncLightLabel();
    syncAxisLabel();
    footerEl.hidden = false;
    walkCluster.hidden = false;
    touchHud.hidden = false;

    showNotice("Rendering room…", 1);
    requestAnimationFrame(() =>
      requestAnimationFrame(() => {
        if (signal.aborted) return;
        statusEl.hidden = true;
        cover.style.opacity = "0";
        setTimeout(() => statusEl.hidden && (cover.hidden = true), 360);
      }),
    );

    document.title = name + " · SideStep Studio";
    const params = room ? (room.kind === "own" ? "?room=" + room.id : "?demo=" + room.id) : "?local";
    history.replaceState(null, "", params);
    canvas.focus({ preventScroll: true });
  } catch (err) {
    if (signal.aborted) return;
    if (next && next !== mesh) next.dispose();
    cover.hidden = true;
    currentKey = null;
    syncActiveRoomUI(null, "Choose a room");
    showNotice("Could not open this room. Pick another one or drop a video.", null, true);
  } finally {
    if (activeRequest?.signal === signal) activeRequest = null;
  }
}

function unloadRoom() {
  if (mesh) {
    scene.remove(mesh);
    mesh.dispose();
  }
  mesh = null;
  currentKey = null;
  framing = preset = ownData = null;
  currentRoom = null;
  footerEl.hidden = walkCluster.hidden = touchHud.hidden = true;
  syncActiveRoomUI(null);
  history.replaceState(null, "", location.pathname);
  showGallery();
}

function handleFiles(list) {
  const files = [...(list || [])];
  if (!files.length) return;
  const splat = files.find((f) => SPLAT.test(f.name));
  const media = files.filter((f) => VIDEO.test(f.name) || PHOTO.test(f.name));
  if (media.length) {
    if (!backendOnline) {
      showNotice("The reconstruction server is not reachable, so videos cannot be processed right now.", null, false);
      setTimeout(() => (statusEl.hidden = true), 3200);
    } else enqueue(media);
  }
  if (splat) loadScene({ file: splat });
  else if (!media.length) {
    showNotice("Please choose a video, photos, or an .spz / .ply file.", null, true);
  }
}

$("#open").onclick = statusOpen.onclick = () => fileInput.click();
fileInput.onchange = (e) => {
  handleFiles(e.target.files);
  e.target.value = "";
};

window.ondragover = (e) => {
  e.preventDefault();
  $("#drop").hidden = false;
};
window.ondragleave = (e) => {
  if (!e.relatedTarget) $("#drop").hidden = true;
};
window.ondrop = (e) => {
  e.preventDefault();
  $("#drop").hidden = true;
  handleFiles(e.dataTransfer?.files);
};

$("#help").onclick = () => {
  keys.clear();
  syncKeyVisuals();
  helpDialog.showModal();
};
stepBtn.onclick = () => setSideStep(!sideStepOn);
$("#reset").onclick = resetView;
function syncLightLabel() {
  lightBtn.setAttribute("aria-pressed", String(light));
  lightBtn.querySelector("span").textContent = light ? "Light" : "Full";
}

lightBtn.onclick = () => {
  light = !light;
  try {
    localStorage.setItem("sidestep.light", light ? "1" : "0");
  } catch {}
  syncLightLabel();
  if (currentRoom) openRoom(currentRoom);
};

function syncAxisLabel() {
  const label = axisBtn.querySelector("span");
  if (ownData) {
    label.textContent = ownData.roll ? `Rotate · ${ownData.roll * 90}°` : "Rotate";
    axisBtn.title = "Room lies sideways? Turn it by 90° (saved for every device)";
  } else {
    label.textContent = AXES[axisIdx] + " up";
    axisBtn.title = "Cycle up axis for custom files";
  }
}

axisBtn.onclick = () => {
  if (ownData) {
    ownData.roll = (ownData.roll + 1) % 4;
    framing = frameReconstruction(ownData.cameras, ownData.points, ownData.roll);
    resetView();
    syncAxisLabel();
    fetch(`${ORIENT}/${ownData.id}`, {
      method: "PUT",
      headers: { ...HEADERS, "content-type": "application/json" },
      body: JSON.stringify({ roll: ownData.roll }),
    }).catch(() => {});
    return;
  }
  axisIdx = (axisIdx + 1) % AXES.length;
  resetView();
  syncAxisLabel();
};

expandBtn.hidden = !document.fullscreenEnabled;
expandBtn.onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch {
    expandBtn.hidden = true;
  }
};

/* ---------- Desktop FPS pointer-lock ---------- */

function togglePointerLock() {
  if (!mesh || !canvas.requestPointerLock) return;
  if (document.pointerLockElement === canvas) document.exitPointerLock();
  else canvas.requestPointerLock();
}
fpsBtn.onclick = togglePointerLock;
canvas.ondblclick = togglePointerLock;

document.addEventListener("pointerlockchange", () => {
  const locked = document.pointerLockElement === canvas;
  fpsBtn.setAttribute("aria-pressed", String(locked));
  fpsBanner.hidden = !locked;
});

document.addEventListener("mousemove", (e) => {
  if (document.pointerLockElement !== canvas) return;
  look.targetYaw -= e.movementX * 0.0024;
  look.targetPitch = THREE.MathUtils.clamp(look.targetPitch - e.movementY * 0.0024, -1.48, 1.48);
});

/* ---------- Keyboard ---------- */

const KEY_ALIASES = { arrowup: "w", arrowdown: "s", arrowleft: "a", arrowright: "d" };
function normalizeKey(e) {
  const k = e.key.toLowerCase();
  return KEY_ALIASES[k] || k;
}

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    closePicker();
    if (!galleryEl.hidden && mesh) hideGallery();
    return;
  }
  if (!mesh || !galleryEl.hidden || helpDialog.open || e.metaKey || e.ctrlKey || e.altKey) return;
  const k = normalizeKey(e);
  if (!e.repeat && k === "t") {
    setSideStep(!sideStepOn);
    return;
  }
  if (!e.repeat && k === "r") {
    resetView();
    return;
  }
  if (["w", "a", "s", "d", "q", "e", "shift"].includes(k)) {
    keys.add(k);
    syncKeyVisuals();
    e.preventDefault();
  }
});
window.addEventListener("keyup", (e) => {
  keys.delete(normalizeKey(e));
  syncKeyVisuals();
});
window.addEventListener("blur", () => {
  keys.clear();
  syncKeyVisuals();
});

document.querySelectorAll("[data-key]").forEach((btn) => {
  const k = btn.dataset.key;
  const start = (e) => {
    e.preventDefault();
    btn.setPointerCapture(e.pointerId);
    keys.add(k);
    syncKeyVisuals();
  };
  const stop = () => {
    keys.delete(k);
    syncKeyVisuals();
  };
  btn.addEventListener("pointerdown", start);
  btn.addEventListener("pointerup", stop);
  btn.addEventListener("pointercancel", stop);
  btn.addEventListener("lostpointercapture", stop);
});

/* ---------- Touch joystick ---------- */

const STICK_MAX = 36;
function updateStick(clientX, clientY) {
  const rect = stickEl.getBoundingClientRect();
  let dx = clientX - (rect.left + rect.width / 2);
  let dy = clientY - (rect.top + rect.height / 2);
  const dist = Math.hypot(dx, dy);
  if (dist > STICK_MAX) {
    dx = (dx / dist) * STICK_MAX;
    dy = (dy / dist) * STICK_MAX;
  }
  stickVec.x = dx / STICK_MAX;
  stickVec.y = -dy / STICK_MAX;
  stickKnob.style.transform = `translate(${dx.toFixed(1)}px, ${dy.toFixed(1)}px)`;
}
function resetStick() {
  stickVec.x = 0;
  stickVec.y = 0;
  stickVec.pointerId = null;
  stickKnob.style.transform = "translate(0px, 0px)";
}
stickEl.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  e.stopPropagation();
  stickVec.pointerId = e.pointerId;
  stickEl.setPointerCapture(e.pointerId);
  updateStick(e.clientX, e.clientY);
});
stickEl.addEventListener("pointermove", (e) => {
  if (e.pointerId === stickVec.pointerId) updateStick(e.clientX, e.clientY);
});
stickEl.addEventListener("pointerup", (e) => e.pointerId === stickVec.pointerId && resetStick());
stickEl.addEventListener("pointercancel", (e) => e.pointerId === stickVec.pointerId && resetStick());

/* ---------- Pointer look ---------- */

const activePointers = new Map();
let lastPinchDist = null;

canvas.addEventListener("contextmenu", (e) => e.preventDefault());
canvas.addEventListener("pointerdown", (e) => {
  if (e.pointerId === stickVec.pointerId) return;
  closePicker();
  canvas.setPointerCapture(e.pointerId);
  activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY, button: e.button });
  if (activePointers.size === 2) {
    const pts = [...activePointers.values()];
    lastPinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
  }
});

canvas.addEventListener("pointermove", (e) => {
  if (!activePointers.has(e.pointerId)) return;
  const prev = activePointers.get(e.pointerId);
  const dx = e.clientX - prev.x;
  const dy = e.clientY - prev.y;
  prev.x = e.clientX;
  prev.y = e.clientY;

  if (activePointers.size === 2) {
    const pts = [...activePointers.values()];
    const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
    if (lastPinchDist !== null) {
      const fwd = new THREE.Vector3();
      camera.getWorldDirection(fwd);
      base.addScaledVector(fwd, THREE.MathUtils.clamp((dist - lastPinchDist) * 0.006, -0.25, 0.25));
    }
    lastPinchDist = dist;
    return;
  }

  if (prev.button === 2 || prev.button === 1) {
    const rightVec = new THREE.Vector3(Math.cos(look.targetYaw), 0, -Math.sin(look.targetYaw));
    base.addScaledVector(rightVec, -dx * 0.004);
    base.y += dy * 0.004;
    return;
  }

  look.targetYaw -= dx * 0.0028;
  look.targetPitch = THREE.MathUtils.clamp(look.targetPitch - dy * 0.0028, -1.48, 1.48);
});

function releasePointer(e) {
  activePointers.delete(e.pointerId);
  if (activePointers.size < 2) lastPinchDist = null;
}
canvas.addEventListener("pointerup", releasePointer);
canvas.addEventListener("pointercancel", releasePointer);

const tmpForward = new THREE.Vector3();
const tmpRight = new THREE.Vector3();
canvas.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    if (!mesh || !galleryEl.hidden) return;
    tmpForward.set(-Math.sin(look.yaw), 0, -Math.cos(look.yaw));
    base.addScaledVector(tmpForward, THREE.MathUtils.clamp(-e.deltaY * 0.0014, -0.22, 0.22));
  },
  { passive: false },
);

/* ---------- Render loop ---------- */

let prevTime = 0;
function animate(time) {
  const dt = Math.min(0.05, (time - prevTime) / 1000 || 0.016);
  prevTime = time;
  if (!mesh) return;

  look.yaw = THREE.MathUtils.damp(look.yaw, look.targetYaw, 14, dt);
  look.pitch = THREE.MathUtils.damp(look.pitch, look.targetPitch, 14, dt);
  camera.rotation.set(look.pitch, look.yaw, 0, "YXZ");

  const moveRight = (keys.has("d") ? 1 : 0) - (keys.has("a") ? 1 : 0) + stickVec.x;
  const moveFwd = (keys.has("w") ? 1 : 0) - (keys.has("s") ? 1 : 0) + stickVec.y;
  const moveUp = (keys.has("e") ? 1 : 0) - (keys.has("q") ? 1 : 0);

  const walkSpeed = keys.has("shift") ? 1.55 : 0.72;
  tmpRight.set(Math.cos(look.yaw), 0, -Math.sin(look.yaw));
  tmpForward.set(-Math.sin(look.yaw), 0, -Math.cos(look.yaw));

  const targetVel = new THREE.Vector3();
  targetVel.addScaledVector(tmpRight, moveRight);
  targetVel.addScaledVector(tmpForward, moveFwd);
  if (targetVel.lengthSq() > 1) targetVel.normalize();
  targetVel.multiplyScalar(walkSpeed);
  targetVel.y = moveUp * walkSpeed * 0.85;

  vel.x = THREE.MathUtils.damp(vel.x, targetVel.x, 10, dt);
  vel.y = THREE.MathUtils.damp(vel.y, targetVel.y, 10, dt);
  vel.z = THREE.MathUtils.damp(vel.z, targetVel.z, 10, dt);
  base.addScaledVector(vel, dt);

  sideStepElapsed += dt;
  const targetOffset = sideStepOn ? 0.2 * Math.sin((sideStepElapsed * 2 * Math.PI) / 9.4) : 0;
  sideStepOffset = THREE.MathUtils.damp(sideStepOffset, targetOffset, 7, dt);

  camera.position.copy(base).addScaledVector(tmpRight, sideStepOffset);
  renderer.render(scene, camera);
}

renderLibrary();

try {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.6));
  scene.add(new SparkRenderer({ renderer }));

  const onResize = () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.fov = camera.aspect < 0.78 ? 70 : 60;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight, false);
  };
  window.addEventListener("resize", onResize);
  onResize();
  renderer.setAnimationLoop(animate);

  await refreshLibrary();
  const ownId = query.get("room");
  const demoId = query.get("demo");
  const own = ownId && ownRooms().find((r) => r.id === ownId && r.stage === "ready");
  const demo = demoId && DEMOS.find((r) => r.id === demoId);
  if (own) openRoom(own);
  else if (demo) openRoom(demo);
  else showGallery();
} catch (err) {
  showNotice("This viewer needs WebGL 2. Enable hardware acceleration and reload.", null, false);
  progress.hidden = true;
}

window.addEventListener("focus", () => refreshLibrary());
