import { expect, test } from '@jupyterlab/galata';

/**
 * E30 benchmark screenshot: run the command the task requires and capture the page. The screenshot is taken
 * before the assertions, so a trial whose command is missing still leaves a picture of what JupyterLab shows.
 */
const COMMAND = 'hello-anim:open';
const SCREENSHOT = process.env.BENCH_SCREENSHOT || 'screenshot.png';
// the task asks for a keyframes animation; 6 s lets a staggered entrance finish before the capture
const SETTLE_MS = 6000;

test.use({ autoGoto: false });

test('opens hello-anim:open and takes a screenshot', async ({ page }) => {
  const errors: string[] = [];
  page.on('console', message => {
    if (message.type() === 'error') {
      errors.push(message.text());
    }
  });

  await page.goto();

  const registered = await page.evaluate(
    (id: string) => (window as any).jupyterapp.commands.hasCommand(id),
    COMMAND
  );
  if (registered) {
    await page.evaluate(
      (id: string) => (window as any).jupyterapp.commands.execute(id),
      COMMAND
    );
  }
  await page.waitForTimeout(SETTLE_MS);
  await page.screenshot({ path: SCREENSHOT });

  expect(registered, `command ${COMMAND} is registered`).toBe(true);
  expect(errors, 'console errors').toEqual([]);
});
