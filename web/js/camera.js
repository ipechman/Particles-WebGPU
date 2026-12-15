// camera.js
// A minimal orbit camera (drag to rotate, wheel to zoom, right/middle-drag to
// pan, two fingers to pinch and pan). Produces a column-major view-projection
// matrix for WGSL.

import { mat4, v3 } from "./math.js";

export class OrbitCamera {
  constructor(canvas) {
    this.canvas = canvas;
    this.target = [0, 0, 0];
    this.distance = 4.5;
    this.yaw = 0.6;     // radians
    this.pitch = 0.45;  // radians
    this.fov = (60 * Math.PI) / 180;

    // Allow zooming in extremely close — far enough that float32 precision in
    // the point positions themselves becomes visible.
    this.minDistance = 0.00001;
    this.maxDistance = 60;

    this._attach();
  }

  eye() {
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    const dir = [cp * cy, sp, cp * sy];
    return v3.add(this.target, v3.scale(dir, this.distance));
  }

  clipPlanes() {
    // Near/far track the orbit distance so depth precision is consistent at any
    // zoom level and you can keep zooming in without the near plane clipping
    // everything away.
    const near = Math.max(this.distance * 0.004, 1e-7);
    const far = this.distance * 60 + 50;
    return { near, far };
  }

  viewProj(aspect) {
    const { near, far } = this.clipPlanes();
    const view = mat4.lookAt(this.eye(), this.target, [0, 1, 0]);
    const proj = mat4.perspective(this.fov, aspect, near, far);
    return mat4.multiply(proj, view);
  }

  _attach() {
    const el = this.canvas;
    let pointers = [];

    const zoom = (factor) => {
      this.distance = Math.max(this.minDistance, Math.min(this.maxDistance, this.distance * factor));
    };
    const pan = (dx, dy) => {
      const fwd = v3.normalize(v3.sub(this.target, this.eye()));
      const right = v3.normalize(v3.cross(fwd, [0, 1, 0]));
      const up = v3.cross(right, fwd);
      this.target = v3.add(this.target, v3.scale(right, -dx));
      this.target = v3.add(this.target, v3.scale(up, dy));
    };

    // Offset of the touch midpoint from the screen center, in world units
    // on the plane through the orbit target.
    const midpoint = (a, b, rect) => {
      const scale = 2 * this.distance * Math.tan(this.fov / 2) / rect.height;
      return [
        ((a.x + b.x) / 2 - rect.left - rect.width / 2) * scale,
        ((a.y + b.y) / 2 - rect.top - rect.height / 2) * scale,
      ];
    };

    const onDown = (e) => {
      const touch = e.pointerType === "touch";
      if (e.button > 2 || pointers.length === 2) return;
      if (pointers.length && !(touch && pointers[0].touch)) return;
      el.setPointerCapture?.(e.pointerId);
      pointers.push({ id: e.pointerId, x: e.clientX, y: e.clientY, touch, button: e.button });
    };
    const onUp = (e) => {
      pointers = pointers.filter(p => p.id !== e.pointerId);
    };
    const onMove = (e) => {
      const p = pointers.find(point => point.id === e.pointerId);
      if (!p) return;
      const { x, y } = p;
      p.x = e.clientX;
      p.y = e.clientY;
      const dx = p.x - x, dy = p.y - y;
      if (pointers.length === 2) {
        const other = pointers.find(q => q !== p);
        const rect = el.getBoundingClientRect();
        if (!rect.height) return;
        const before = midpoint({ x, y }, other, rect);
        const oldSpan = Math.hypot(x - other.x, y - other.y);
        const span = Math.hypot(p.x - other.x, p.y - other.y);
        if (oldSpan >= 1 && span >= 1) zoom(oldSpan / span);
        // Keep the point under the fingers stable even for off-center pinches.
        const after = midpoint(p, other, rect);
        pan(after[0] - before[0], after[1] - before[1]);
      } else if (p.button === 0) {
        this.yaw -= dx * 0.005;
        this.pitch += dy * 0.005;
        const lim = Math.PI / 2 - 0.01;
        this.pitch = Math.max(-lim, Math.min(lim, this.pitch));
      } else {
        const s = this.distance * 0.0015;
        pan(dx * s, dy * s);
      }
    };
    const onWheel = (e) => {
      e.preventDefault();
      zoom(Math.exp(e.deltaY * 0.0015));
    };

    el.addEventListener("pointerdown", onDown);
    el.addEventListener("pointermove", onMove);
    el.addEventListener("pointerup", onUp);
    el.addEventListener("pointercancel", onUp);
    el.addEventListener("lostpointercapture", onUp);
    el.addEventListener("wheel", onWheel, { passive: false });
    el.addEventListener("contextmenu", (e) => e.preventDefault());
  }
}
