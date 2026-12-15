import assert from "node:assert/strict";
import test from "node:test";
import { OrbitCamera } from "../web/js/camera.js";

function setup(pointerType = "touch") {
  const canvas = new EventTarget();
  canvas.getBoundingClientRect = () => ({ left: 50, top: 20, width: 400, height: 300 });
  const camera = new OrbitCamera(canvas);
  camera.yaw = camera.pitch = 0;
  const send = (type, pointerId, clientX, clientY, button = 0) => {
    canvas.dispatchEvent(Object.assign(new Event(type), { pointerType, pointerId, clientX, clientY, button }));
  };
  return { camera, send };
}

test("pinch follows the touch midpoint and two fingers pan without rotating", () => {
  const { camera, send } = setup();
  const distance = camera.distance;
  send("pointerdown", 1, 250, 170); // Canvas center
  send("pointerdown", 2, 350, 170);
  send("pointermove", 2, 450, 170);
  assert.equal(camera.distance, distance / 2);
  // The stationary finger still points at the orbit target.
  assert.deepEqual(camera.target, [0, 0, 0]);

  send("pointermove", 1, 260, 190);
  send("pointermove", 2, 460, 190);
  const scale = 2 * camera.distance * Math.tan(camera.fov / 2) / 300;
  assert.ok(Math.abs(camera.distance - distance / 2) < 1e-10);
  assert.ok(Math.abs(camera.target[2] - 10 * scale) < 1e-10);
  assert.ok(Math.abs(camera.target[1] - 20 * scale) < 1e-10);
  assert.equal(camera.yaw, 0);
  assert.equal(camera.pitch, 0);
});

test("ignore extra touches, resume from the remaining finger and clear interrupted drags", () => {
  const { camera, send } = setup();
  send("pointerdown", 1, 100, 100);
  send("pointerdown", 2, 200, 100);
  send("pointerdown", 3, 300, 100);
  send("pointermove", 3, 20, 50);
  send("pointerup", 3);
  assert.deepEqual(camera.target, [0, 0, 0]);
  send("pointermove", 2, 250, 100);
  send("pointercancel", 1);
  send("pointermove", 2, 260, 100);
  assert.equal(camera.yaw, -0.05);
  send("lostpointercapture", 2);
  send("pointermove", 2, 320, 200);
  send("pointermove", 1, 320, 200);
  assert.equal(camera.yaw, -0.05);
  assert.equal(camera.pitch, 0);
});

test("desktop drag, both pan buttons and wheel retain their sensitivities", () => {
  const { camera, send } = setup("mouse");
  for (const button of [1, 2]) {
    send("pointerdown", 1, 100, 100, button);
    send("pointermove", 1, 110, 100);
    send("pointerup", 1);
  }
  assert.deepEqual(camera.target, [0, 0, 20 * camera.distance * 0.0015]);
  send("pointerdown", 1, 100, 100);
  send("pointermove", 1, 120, 80);
  send("pointerup", 1);
  send("pointermove", 1, 170, 120);
  assert.equal(camera.yaw, -0.1);
  assert.equal(camera.pitch, -0.1);
  const before = camera.distance;
  const wheel = Object.assign(new Event("wheel", { cancelable: true }), { deltaY: -100 });
  camera.canvas.dispatchEvent(wheel);
  assert.equal(wheel.defaultPrevented, true);
  assert.equal(camera.distance, before * Math.exp(-0.15));
});
