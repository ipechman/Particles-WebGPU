import assert from "node:assert/strict";
import { resolve } from "node:path";

export async function runControlsChecks({ page, check, settled, artifacts }) {
  await check("shortcuts respect keyboard activation and the hint clears the panel", async () => {
    await settled();
    const panel = await page.locator("#ui").boundingBox();
    const hint = await page.locator("#hint").boundingBox();
    assert.ok(hint.x >= panel.x + panel.width && hint.x + hint.width <= page.viewportSize().width);
    assert.ok(await page.locator("#controls").evaluate(el => el.scrollWidth <= el.clientWidth),
      "The controls should only scroll vertically");

    const morphing = await page.locator("#animate").isChecked();
    await page.getByRole("button", { name: "Collapse controls", expanded: true }).press("Space");
    assert.equal(await page.locator("#preset").isVisible(), false);
    assert.equal(await page.locator("#animate").isChecked(), morphing);
    await page.getByRole("button", { name: "Expand controls", expanded: false }).press("Space");
    assert.equal(await page.locator("#preset").isVisible(), true);
    await page.keyboard.down("h");
    await page.keyboard.down("h"); // Auto-repeat must not immediately undo the shortcut.
    await page.keyboard.up("h");
    assert.equal(await page.locator("#ui").isVisible(), false);
    await page.keyboard.press("h");
    assert.equal(await page.locator("#ui").isVisible(), true);
  });

  await check("narrow touch screens start with the fractal accessible", async () => {
    const viewport = { width: 390, height: 844 };
    const mobile = await page.context().browser().newPage({ viewport, hasTouch: true });
    try {
      await mobile.goto(new URL("?particles=32768&accum=32768&grid=16", page.url()).href);
      await mobile.waitForFunction(() => Boolean(window.__app));
      await mobile.keyboard.press("Space");
      await mobile.waitForFunction(() => window.__app.engine.frameMode === "idle");
      const shape = () => mobile.evaluate(() => window.__app.blender.getCurrentShape());
      const paused = await shape();
      await mobile.dispatchEvent("body", "keydown", { key: "f", ctrlKey: true });
      assert.deepEqual(await shape(), paused, "Ctrl+F must not randomize the paused shape");

      const hint = await mobile.locator("#hint").boundingBox();
      assert.ok(hint.x >= 0 && hint.x + hint.width <= viewport.width);
      assert.match(await mobile.locator("#hint").innerText(), /pinch · zoom/);
      assert.equal(await mobile.evaluate(() => document.elementFromPoint(innerWidth / 2, innerHeight / 2).id), "gpu");
      await mobile.screenshot({ path: resolve(artifacts, "mobile-controls.png") });
      await mobile.getByRole("button", { name: "Expand controls", expanded: false }).tap();
      assert.equal(await mobile.locator("#preset").isVisible(), true);
      assert.equal(await mobile.locator("#hint").isVisible(), false);
      await mobile.getByRole("button", { name: "Collapse controls", expanded: true }).tap();
      await mobile.setViewportSize({ width: viewport.height, height: viewport.width });
      assert.equal(await mobile.locator("#preset").isVisible(), false, "Rotation preserves the chosen layout");
    } finally {
      await mobile.close();
    }
  });
}
