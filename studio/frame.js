import { Vector3 } from "three";
// Floor and up-axis estimation, taken from the Raumspur studio (web/scale.js).

const vec = (xyz) => new Vector3().fromArray(xyz);
function median(values) {
  values.sort((a, b) => a - b);
  const mid = Math.floor(values.length / 2);
  return (values[mid] + values[values.length - 1 - mid]) / 2;
}

// Looking up at a building tilts the camera's up axis, but its right axis
// usually stays horizontal. Recover the common vertical from varied headings.
export function vertical(cameras) {
  const up = new Vector3();
  const rows = [new Vector3(), new Vector3(), new Vector3()];
  const right = cameras.map((c) => {
    up.add(vec(c.up));
    return vec(c.forward).cross(vec(c.up)).normalize();
  });
  if (up.lengthSq() < 0.01) up.copy(vec(cameras[0].up));
  up.normalize();
  for (const r of right)
    rows.forEach((row, i) =>
      row.addScaledVector(r, r.getComponent(i) / right.length),
    );
  const axis = rows
    .map((row, i) => row.clone().cross(rows[(i + 1) % 3]))
    .sort((a, b) => b.lengthSq() - a.lengthSq())[0];
  if (axis.length() < 0.025) {
    // When the camera always faces forward, camera-up inherits its pitch.
    // Use the travel direction only on long, straight, nearly level runs.
    if (cameras.length < 8) return up;
    const start = vec(cameras[0].position);
    const travel = vec(cameras.at(-1).position).sub(start);
    const length = travel.length();
    if (length < 1e-6) return up;
    travel.normalize();
    if (Math.abs(travel.dot(up)) > 0.24) return up;
    let previous = 0;
    for (const camera of cameras) {
      const offset = vec(camera.position).sub(start);
      const along = offset.dot(travel);
      if (
        Math.abs(travel.dot(vec(camera.forward))) < 0.9 ||
        along < previous - 0.015 * length ||
        offset.addScaledVector(travel, -along).length() > 0.04 * length
      )
        return up;
      previous = along;
    }
    return up.addScaledVector(travel, -up.dot(travel)).normalize();
  }
  axis.normalize();
  if (axis.dot(up) < 0) axis.negate();
  const variance =
    right.reduce((sum, r) => sum + r.dot(axis) ** 2, 0) / right.length;
  return variance < 0.008 && axis.dot(up) > 0.75 ? axis : up;
}

function spansArea(points, normal, height) {
  const a = new Vector3(1, 0, 0);
  if (Math.abs(normal.x) > 0.8) a.set(0, 0, 1);
  a.cross(normal).normalize();
  const b = normal.clone().cross(a);
  const center = points
    .reduce((s, p) => s.add(p), new Vector3())
    .divideScalar(points.length);
  let xx = 0,
    xy = 0,
    yy = 0;
  for (const p of points) {
    const x = p.dot(a) - center.dot(a),
      y = p.dot(b) - center.dot(b);
    xx += x * x;
    xy += x * y;
    yy += y * y;
  }
  // Reject a single horizontal edge or a row of points on a wall.
  const minor = (xx + yy - Math.hypot(xx - yy, 2 * xy)) / (2 * points.length);
  return minor > (height * 0.14) ** 2;
}

export function estimateFrame(cameras, positions) {
  const up = vertical(cameras);
  const centers = cameras.map((c) => vec(c.position));
  const level = median(centers.map((p) => p.dot(up)));
  const points = [];
  // Bound fitting time even for large point clouds.
  const stride = Math.ceil(positions.count / 5000);
  for (let i = 0; i < positions.count; i += stride)
    points.push(new Vector3().fromBufferAttribute(positions, i));
  const lower = points.filter((p) => p.dot(up) < level);
  const minimum = Math.max(18, Math.ceil(points.length * 0.01));
  if (lower.length < minimum) return { up, level };
  let seed = 23;
  const sample = () =>
    lower[
      Math.floor(
        ((seed = (seed * 16807) % 2147483647) / 2147483647) * lower.length,
      )
    ];
  // A low percentile is only a rough hint if no plane survives. It can be
  // a step or a tabletop, so expose it separately from a fitted plane.
  const sorted = lower.map((p) => p.dot(up)).sort((a, b) => a - b);
  const low = sorted[Math.floor(points.length * 0.005)];
  const rough =
    lower.length >= points.length * 0.03 && level > low ? level - low : null;
  let best = 0,
    result = { up, level, rough };
  // RANSAC with a camera-height-relative inlier band. Never assume that the
  // lowest few points are ground; walls, outliers and floating scans are common.
  for (let i = 0; i < 320; i++) {
    const a = sample();
    const n = sample()
      .clone()
      .sub(a)
      .cross(sample().clone().sub(a))
      .normalize();
    if (n.dot(up) < 0) n.negate();
    if (n.dot(up) < 0.95) continue;
    const floor = a.dot(n);
    const heights = centers.map((p) => p.dot(n) - floor);
    const h = median(heights);
    if (
      h <= 1e-6 ||
      heights.filter((v) => v > 0.5 * h && v < 1.5 * h).length <
        0.7 * centers.length
    )
      continue;
    const inliers = [];
    let below = 0,
      nearby = 0;
    for (const p of points) {
      const offset = (p.dot(n) - floor) / h;
      if (Math.abs(offset) < 0.035) inliers.push(p);
      else if (offset < -0.07) below++;
      else if (Math.abs(offset) < 0.105) nearby++;
    }
    const score = inliers.length - 2 * below;
    if (
      inliers.length < minimum ||
      score <= best ||
      below > inliers.length * 0.25 ||
      nearby > inliers.length ||
      !spansArea(inliers, n, h)
    )
      continue;
    const height = h + floor - median(inliers.map((p) => p.dot(n)));
    best = score;
    result = { up: n, height, level: h + floor };
  }
  return result;
}

