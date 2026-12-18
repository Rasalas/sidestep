const $ = (s) => document.querySelector(s);
const svg = (name) =>
  `<svg class="i" aria-hidden="true"><use href="#i-${name}"></use></svg>`;

// Hero: the clip is one sine cycle, so video time and sideways offset convert both ways.
const film = $("#film");
const slider = $("#offset");
const rail = $("#rail");
const readout = $("#cm");
const button = $("#play");
const REACH = 20;
const LENGTH = 112 / 12;
let speed = 0.5;
let wanted = !matchMedia("(prefers-reduced-motion: reduce)").matches;
let visible = true;
let target = null;

function applySpeed(next) {
  speed = next;
  film.playbackRate = speed;
  for (const b of document.querySelectorAll(".spd")) {
    b.setAttribute("aria-pressed", String(Number(b.dataset.speed) === speed));
  }
}
for (const b of document.querySelectorAll(".spd")) {
  b.addEventListener("click", () => applySpeed(Number(b.dataset.speed)));
}
film.addEventListener("loadedmetadata", () => {
  film.playbackRate = speed;
});

function show(cm) {
  rail.style.setProperty("--at", (cm + REACH) / (2 * REACH));
  const n = Math.round(Math.abs(cm));
  readout.textContent = n ? `${n} cm ${cm < 0 ? "left" : "right"}` : "Centre";
  slider.setAttribute("aria-valuetext", readout.textContent);
}
function load() {
  if (film.src) return;
  film.src = matchMedia("(max-width: 640px)").matches
    ? "./assets/step-900.mp4"
    : "./assets/step-1600.mp4";
}
function sync() {
  const run = wanted && visible;
  if (run) {
    load();
    film.playbackRate = speed;
    film.play().catch(() => {});
  } else film.pause();
  button.innerHTML = svg(wanted ? "pause" : "play");
  button.setAttribute(
    "aria-label",
    wanted ? "Pause the side step" : "Play the side step",
  );
}
function seek() {
  if (target === null || film.seeking || film.readyState < 1) return;
  const time = target;
  target = null;
  film.currentTime = time;
  film.classList.add("on");
}
film.addEventListener("seeked", seek);
film.addEventListener("loadedmetadata", seek);
film.addEventListener("playing", () => film.classList.add("on"));
button.addEventListener("click", () => {
  wanted = !wanted;
  sync();
});
slider.addEventListener("input", () => {
  wanted = false;
  load();
  sync();
  const cm = slider.valueAsNumber;
  target = LENGTH / 2 - (Math.asin(cm / REACH) / (2 * Math.PI)) * LENGTH;
  seek();
  show(cm);
});
(function tick() {
  if (!film.paused && !film.seeking) {
    const cm = REACH * Math.sin((2 * Math.PI * film.currentTime) / LENGTH);
    slider.value = cm;
    show(cm);
  }
  requestAnimationFrame(tick);
})();
new IntersectionObserver(([entry]) => {
  visible = entry.isIntersecting;
  sync();
}).observe(film);

// Hover-oscillation on room cards: lazy-load lightweight ~200 KB MP4 only on hover/focus
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
if (!reducedMotion) {
  for (const card of document.querySelectorAll(".rooms a")) {
    const vid = card.querySelector("video.hover-film");
    if (!vid) continue;
    const start = () => {
      card.classList.add("is-hovering");
      if (!vid.src && vid.dataset.src) vid.src = vid.dataset.src;
      vid.play().then(() => vid.classList.add("ready")).catch(() => {});
    };
    const stop = () => {
      card.classList.remove("is-hovering");
      vid.pause();
    };
    card.addEventListener("pointerenter", start);
    card.addEventListener("pointerleave", stop);
    card.addEventListener("focusin", start);
    card.addEventListener("focusout", stop);
  }
}

// One cell per SideStep run: 10 to reach the low end of the range, 41 for the high end.
for (const row of document.querySelectorAll("[data-cells]"))
  row.innerHTML = Array.from(
    { length: 41 },
    (_, i) => `<i${i < 10 ? "" : ' class="maybe"'}></i>`,
  ).join("");

$("#rays").innerHTML = Array.from({ length: 30 }, (_, i) => {
  const a = (i / 30) * Math.PI * 2;
  const x = Math.cos(a);
  const y = Math.sin(a);
  const reach = Math.min(
    (x > 0 ? 295 : 299) / Math.abs(x),
    (y > 0 ? 191 : 193) / Math.abs(y),
  );
  return `<path d="M322 216l${(x * reach).toFixed(1)} ${(y * reach).toFixed(1)}" opacity=".38"/>`;
}).join("");

// A 4 px gap at 20 units per pixel. Each edge moves inwards by the measured shift.
$("#gaps").innerHTML = [
  ["5%", 6.93, "Closed"],
  ["2%", 2.67, "Closed"],
  ["1%", 1.31, "1.4 px left"],
  ["0.5%", 0.65, "2.7 px left"],
]
  .map(([error, shift, state]) => {
    const w = Math.min(shift * 20, 80);
    const open = Math.max(0, 80 - 2 * w);
    return `<div><svg viewBox="0 0 240 130" role="img" aria-label="${error} depth error: ${state}">
      <defs><pattern id="h${shift}" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><path d="M0 0V7" stroke="#f0f4f2" stroke-width="3.4"/></pattern></defs>
      <path d="M0 0H80V130H0zM160 0H240V130H160z" fill="#f0f4f2"/>
      <path d="M80 0h${w}v130h-${w}zM${160 - w} 0h${w}v130h-${w}z" fill="url(#h${shift})"/>
      ${open ? `<path d="M${120 - open / 2 + 1} 65H${120 + open / 2 - 1}" stroke="#f0f4f2" stroke-width="2"/>` : ""}
    </svg><b>${state}</b><span class="small">at ${error} depth error</span></div>`;
  })
  .join("");

$("#copy").addEventListener("click", async (event) => {
  const node = event.currentTarget;
  try {
    await navigator.clipboard.writeText($("#cmd").textContent);
    node.innerHTML = svg("check");
    node.setAttribute("aria-label", "Copied");
  } catch {
    getSelection().selectAllChildren($("#cmd"));
  }
  setTimeout(() => {
    node.innerHTML = svg("copy");
    node.setAttribute("aria-label", "Copy commands");
  }, 1800);
});
