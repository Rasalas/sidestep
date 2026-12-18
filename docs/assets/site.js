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
let wanted = !matchMedia("(prefers-reduced-motion: reduce)").matches;
let visible = true;
let target = null;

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

// Hover-oscillation on desktop + center-in-view auto-oscillation on touch/mobile devices
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
if (!reducedMotion) {
  const cards = [...document.querySelectorAll(".rooms a")];
  const activate = (card) => {
    const vid = card.querySelector("video.hover-film");
    if (!vid) return;
    card.classList.add("is-hovering");
    if (!vid.src && vid.dataset.src) vid.src = vid.dataset.src;
    vid.play().then(() => vid.classList.add("ready")).catch(() => {});
  };
  const deactivate = (card) => {
    const vid = card.querySelector("video.hover-film");
    if (!vid) return;
    card.classList.remove("is-hovering");
    vid.pause();
  };

  const noHover = matchMedia("(hover: none), (pointer: coarse)").matches;
  if (noHover) {
    let activeCard = null;
    const pickCenter = () => {
      const mid = window.innerHeight / 2;
      let best = null;
      let bestDist = Infinity;
      for (const card of cards) {
        const r = card.getBoundingClientRect();
        const visiblePx = Math.min(r.bottom, window.innerHeight) - Math.max(r.top, 0);
        if (visiblePx < r.height * 0.45) continue;
        const dist = Math.abs((r.top + r.bottom) / 2 - mid);
        if (dist < bestDist) {
          bestDist = dist;
          best = card;
        }
      }
      if (best === activeCard) return;
      if (activeCard) deactivate(activeCard);
      activeCard = best;
      if (activeCard) activate(activeCard);
    };
    let raf = 0;
    const schedule = () => {
      if (raf) return;
      raf = requestAnimationFrame(() => {
        raf = 0;
        pickCenter();
      });
    };
    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", schedule, { passive: true });
    pickCenter();
  } else {
    for (const card of cards) {
      card.addEventListener("pointerenter", () => activate(card));
      card.addEventListener("pointerleave", () => deactivate(card));
      card.addEventListener("focusin", () => activate(card));
      card.addEventListener("focusout", () => deactivate(card));
    }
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
