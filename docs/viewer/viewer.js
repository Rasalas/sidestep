import * as THREE from "three";
import { SparkRenderer, SplatMesh } from "spark";

const $ = (s) => document.querySelector(s);
const canvas = $("#canvas");
const cover = $("#cover");
const rooms = $("#rooms");
const statusEl = $("#status");
const statusText = $("#statusText");
const statusOpen = $("#statusOpen");
const progress = $("#progress");
const walkCluster = $("#walkCluster");
const touchHud = $("#touchHud");
const stickEl = $("#stick");
const stickKnob = $("#stickKnob");
const footerEl = $("#footer");
const fpsBtn = $("#fpsBtn");
const fpsBanner = $("#fpsBanner");
const stepBtn = $("#step");
const axisBtn = $("#axis");
const expandBtn = $("#expand");
const helpDialog = $("#helpDialog");
const fileInput = $("#fileInput");

const query = new URLSearchParams(location.search);
const keys = new Set();
const up = new THREE.Vector3(0, 1, 0);
const base = new THREE.Vector3();
const vel = new THREE.Vector3();

// Room metadata matching Fable landing page & verified upright curated angles
const ROOM_META = {
  "48458481": { name: "Kitchen", poster: "../assets/room-48458481.webp", turn: -0.16, pitch: -0.1 },
  "45663113": { name: "Bathroom", poster: "../assets/room-45663113.webp", turn: 0.12, turnTall: 0.42, pitch: -0.15 },
  "48458660": { name: "Bedroom", poster: "../assets/room-48458660.webp", turn: 0.38, pitch: -0.08 },
};
// Exact hero-video doorway angle when arriving via "Walk into this room" (&view=door)
const DOOR_VIEW = {
  pos: [4.5, 0.3, 1.3],
  turn: 3.4715,
  pitch: -0.16,
  poster: "../assets/room-48458660-door.webp",
};

const camera = new THREE.PerspectiveCamera(60, 1, 0.02, 250);
camera.rotation.order = "YXZ";
const scene = new THREE.Scene();

let mesh = null;
let preset = null;
let currentRoomId = null;
let currentDoorView = false;
let axisIdx = 0;
let sideStepOn = false;
let sideStepElapsed = 0;
let sideStepOffset = 0;
let activeRequest = null;
let renderer = null;

// Smooth look target for silky game-feel inertia
const look = { yaw: 0, pitch: 0, targetYaw: 0, targetPitch: 0 };
// Analog 360° touch thumbstick vector (-1..1)
const stickVec = { x: 0, y: 0, pointerId: null };

const AXES = ["+Y", "+Z", "-Y", "-Z", "+X", "-X"];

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
  if (preset) {
    mesh.quaternion.fromArray(preset.quat).normalize();
    const dx = preset.target[0] - preset.pos[0];
    const dz = preset.target[2] - preset.pos[2];
    const baseYaw = Math.atan2(-dx, -dz);
    const meta = currentRoomId ? ROOM_META[currentRoomId] : null;
    const tall = window.innerWidth < window.innerHeight * 0.8;
    if (currentDoorView) {
      base.fromArray(DOOR_VIEW.pos);
      look.yaw = look.targetYaw = baseYaw + DOOR_VIEW.turn;
      look.pitch = look.targetPitch = DOOR_VIEW.pitch;
    } else if (meta) {
      base.fromArray(preset.pos);
      look.yaw = look.targetYaw = baseYaw + ((tall && meta.turnTall) || meta.turn || 0);
      look.pitch = look.targetPitch = meta.pitch ?? -0.1;
    } else {
      applyPoseFromTarget(preset.pos, preset.target);
      return;
    }
    camera.position.copy(base);
    camera.rotation.set(look.pitch, look.yaw, 0, "YXZ");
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

async function downloadUrl(url, signal) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error("Missing scene");
  const total = Number(response.headers.get("content-length") || 0);
  if (!response.body) {
    return new Uint8Array(await response.arrayBuffer());
  }
  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    showNotice(
      "Downloading scene · " + (loaded / 1e6).toFixed(1) + (total ? " / " + (total / 1e6).toFixed(1) : "") + " MB",
      total ? loaded / total : null,
    );
  }
  return new Uint8Array(await new Blob(chunks).arrayBuffer());
}

async function fetchPresets(signal) {
  for (const url of ["../demos/presets.json", "/docs/demos/presets.json"]) {
    try {
      const res = await fetch(url, { signal });
      if (res.ok) return await res.json();
    } catch {}
  }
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
  cover.onerror = () => {
    cover.hidden = true;
  };
}

async function loadScene(id, file, opts = {}) {
  activeRequest?.abort();
  activeRequest = new AbortController();
  const { signal } = activeRequest;

  const customUrl = opts.customUrl || null;
  const meta = id ? ROOM_META[id] : null;
  const label = file ? file.name : opts.label || (meta ? meta.name : "Scene");
  rooms.value = id && meta ? id : "";
  $("#name").textContent = label;
  currentDoorView = Boolean(!file && !customUrl && id === "48458660" && opts.door);
  showCover(file || customUrl ? null : currentDoorView ? DOOR_VIEW.poster : meta?.poster);
  showNotice(file ? "Reading local file…" : "Loading " + label + "…");

  let next = null;
  try {
    let pose = null;
    if (!file && id && meta) {
      const allPresets = await fetchPresets(signal);
      pose = allPresets[id] || null;
    }

    const urlToFetch = customUrl || (id ? "../demos/room-" + id + ".spz" : null);
    const bytes = file ? new Uint8Array(await file.arrayBuffer()) : await downloadUrl(urlToFetch, signal);
    if (signal.aborted) return;

    showNotice("Building 3D Gaussians…", 0.96);
    next = new SplatMesh({
      fileBytes: bytes,
      fileName: file?.name || (customUrl ? customUrl.split("/").pop() : "room-" + id + ".spz"),
    });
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
    currentRoomId = id || null;
    axisIdx = 0;
    resetView();
    setSideStep(Boolean(opts.step));

    axisBtn.hidden = Boolean(pose);
    footerEl.hidden = false;
    walkCluster.hidden = false;
    touchHud.hidden = false;

    showNotice("Rendering room…", 1);
    requestAnimationFrame(() =>
      requestAnimationFrame(() => {
        if (signal.aborted) return;
        statusEl.hidden = true;
        cover.style.opacity = "0";
        setTimeout(() => {
          if (statusEl.hidden) cover.hidden = true;
        }, 360);
      }),
    );

    document.title = label + " · SideStep";
    if (!customUrl) {
      const nextUrl = file
        ? "?local"
        : "?scene=../demos/room-" + id + ".spz" + (currentDoorView ? "&view=door" : "") + (opts.step ? "&step" : "");
      history.replaceState(null, "", nextUrl);
    }
    canvas.focus({ preventScroll: true });
  } catch (err) {
    if (signal.aborted) return;
    if (next && next !== mesh) next.dispose();
    cover.hidden = true;
    rooms.value = "";
    $("#name").textContent = "Choose room";
    showNotice("Could not open this scene. Select a room or drop a valid .spz / .ply file.", null, true);
  }
}

function openLocalFile(file) {
  if (!file) return;
  if (!/\.(spz|ply)$/i.test(file.name)) {
    showNotice("Please choose an .spz or .ply file.", null, true);
    return;
  }
  loadScene("", file);
}

/* Top bar & file events */
rooms.onchange = () => {
  if (rooms.value) loadScene(rooms.value, null, { door: false, step: false });
};
$("#open").onclick = statusOpen.onclick = () => fileInput.click();
fileInput.onchange = (e) => {
  openLocalFile(e.target.files?.[0]);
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
  openLocalFile(e.dataTransfer?.files?.[0]);
};

$("#help").onclick = () => {
  keys.clear();
  syncKeyVisuals();
  helpDialog.showModal();
};
stepBtn.onclick = () => setSideStep(!sideStepOn);
$("#reset").onclick = resetView;
axisBtn.onclick = () => {
  axisIdx = (axisIdx + 1) % AXES.length;
  resetView();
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

/* Desktop FPS Pointer-Lock Free Look */
function togglePointerLock() {
  if (!mesh || !canvas.requestPointerLock) return;
  if (document.pointerLockElement === canvas) {
    document.exitPointerLock();
  } else {
    canvas.requestPointerLock();
  }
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

/* Keyboard game controls (WASD + Arrows + Q/E + Shift sprint) */
const KEY_ALIASES = {
  arrowup: "w",
  arrowdown: "s",
  arrowleft: "a",
  arrowright: "d",
};
function normalizeKey(e) {
  const k = e.key.toLowerCase();
  return KEY_ALIASES[k] || k;
}

window.addEventListener("keydown", (e) => {
  if (!mesh || e.target === rooms || helpDialog.open || e.metaKey || e.ctrlKey || e.altKey) return;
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
  const k = normalizeKey(e);
  keys.delete(k);
  syncKeyVisuals();
});
window.addEventListener("blur", () => {
  keys.clear();
  syncKeyVisuals();
});

/* Clickable / holdable WASD & mobile elevation buttons */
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

/* Analog 360° Mobile Touch Thumbstick (independent pointerId for dual-thumb play!) */
const STICK_MAX = 36;
function updateStick(clientX, clientY) {
  const rect = stickEl.getBoundingClientRect();
  const cx = rect.left + rect.width / 2;
  const cy = rect.top + rect.height / 2;
  let dx = clientX - cx;
  let dy = clientY - cy;
  const dist = Math.hypot(dx, dy);
  if (dist > STICK_MAX) {
    dx = (dx / dist) * STICK_MAX;
    dy = (dy / dist) * STICK_MAX;
  }
  stickVec.x = dx / STICK_MAX;
  stickVec.y = -dy / STICK_MAX; // up on stick = walk forward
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
  if (e.pointerId !== stickVec.pointerId) return;
  updateStick(e.clientX, e.clientY);
});
stickEl.addEventListener("pointerup", (e) => {
  if (e.pointerId === stickVec.pointerId) resetStick();
});
stickEl.addEventListener("pointercancel", (e) => {
  if (e.pointerId === stickVec.pointerId) resetStick();
});

/* Canvas Pointer Look (multi-touch safe: works simultaneously with left thumbstick!) */
const activePointers = new Map();
let lastPinchDist = null;

canvas.addEventListener("contextmenu", (e) => e.preventDefault());
canvas.addEventListener("pointerdown", (e) => {
  if (e.pointerId === stickVec.pointerId) return;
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
      const delta = (dist - lastPinchDist) * 0.006;
      const fwd = new THREE.Vector3();
      camera.getWorldDirection(fwd);
      base.addScaledVector(fwd, THREE.MathUtils.clamp(delta, -0.25, 0.25));
    }
    lastPinchDist = dist;
    return;
  }

  // Right-click or middle-click drags strafe/pan like a 3D viewport
  if (prev.button === 2 || prev.button === 1) {
    const yaw = look.targetYaw;
    const rightVec = new THREE.Vector3(Math.cos(yaw), 0, -Math.sin(yaw));
    base.addScaledVector(rightVec, -dx * 0.004);
    base.y += dy * 0.004;
    return;
  }

  // Natural grab-and-look
  look.targetYaw += dx * 0.0038;
  look.targetPitch = THREE.MathUtils.clamp(look.targetPitch + dy * 0.0038, -1.48, 1.48);
});

function releasePointer(e) {
  activePointers.delete(e.pointerId);
  if (activePointers.size < 2) lastPinchDist = null;
}
canvas.addEventListener("pointerup", releasePointer);
canvas.addEventListener("pointercancel", releasePointer);

/* Mouse wheel walks smoothly forward / back along look direction */
const tmpForward = new THREE.Vector3();
const tmpRight = new THREE.Vector3();
canvas.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    if (!mesh) return;
    camera.getWorldDirection(tmpForward);
    base.addScaledVector(tmpForward, THREE.MathUtils.clamp(-e.deltaY * 0.0022, -0.38, 0.38));
  },
  { passive: false },
);

/* Main Game-Smooth Render Loop */
let prevTime = 0;
function animate(time) {
  const dt = Math.min(0.05, (time - prevTime) / 1000 || 0.016);
  prevTime = time;
  if (!mesh) return;

  // Smooth look inertia
  look.yaw = THREE.MathUtils.damp(look.yaw, look.targetYaw, 14, dt);
  look.pitch = THREE.MathUtils.damp(look.pitch, look.targetPitch, 14, dt);
  camera.rotation.set(look.pitch, look.yaw, 0, "YXZ");

  // Combine keyboard WASD + analog touch thumbstick
  const moveRight = (keys.has("d") ? 1 : 0) - (keys.has("a") ? 1 : 0) + stickVec.x;
  const moveFwd = (keys.has("w") ? 1 : 0) - (keys.has("s") ? 1 : 0) + stickVec.y;
  const moveUp = (keys.has("e") ? 1 : 0) - (keys.has("q") ? 1 : 0);

  const walkSpeed = keys.has("shift") ? 2.2 : 1.15;
  tmpRight.set(Math.cos(look.yaw), 0, -Math.sin(look.yaw));
  tmpForward.set(-Math.sin(look.yaw), 0, -Math.cos(look.yaw));

  const targetVel = new THREE.Vector3();
  targetVel.addScaledVector(tmpRight, moveRight);
  targetVel.addScaledVector(tmpForward, moveFwd);
  if (targetVel.lengthSq() > 1) targetVel.normalize();
  targetVel.multiplyScalar(walkSpeed);
  targetVel.y = moveUp * walkSpeed * 0.85;

  // Smooth game acceleration & deceleration
  vel.x = THREE.MathUtils.damp(vel.x, targetVel.x, 10, dt);
  vel.y = THREE.MathUtils.damp(vel.y, targetVel.y, 10, dt);
  vel.z = THREE.MathUtils.damp(vel.z, targetVel.z, 10, dt);
  base.addScaledVector(vel, dt);

  // Calm optional ±20 cm side-step offset layered on top (you can walk during it!)
  sideStepElapsed += dt;
  const targetOffset = sideStepOn ? 0.2 * Math.sin((sideStepElapsed * 2 * Math.PI) / 9.4) : 0;
  sideStepOffset = THREE.MathUtils.damp(sideStepOffset, targetOffset, 7, dt);

  camera.position.copy(base).addScaledVector(tmpRight, sideStepOffset);
  renderer.render(scene, camera);
}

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

  const rawScene = query.get("scene");
  const id = rawScene?.match(/room-(\d+)\.spz$/)?.[1];
  if (query.has("local")) {
    showNotice("Drop an .spz or .ply file here. Nothing leaves your device.", null, true);
  } else if (rawScene && (!id || !ROOM_META[id])) {
    loadScene("", null, {
      customUrl: rawScene,
      label: query.get("name") || rawScene.split("/").pop(),
      step: query.has("step"),
    });
  } else {
    const validId = id && ROOM_META[id] ? id : "48458481";
    loadScene(validId, null, {
      customUrl: rawScene && rawScene.startsWith("/") ? rawScene : null,
      door: query.get("view") === "door",
      step: query.has("step"),
    });
  }
} catch (err) {
  showNotice("This viewer needs WebGL 2. Enable hardware acceleration and reload.", null, false);
  progress.hidden = true;
}
