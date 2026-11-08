const { chromium } = require('playwright-core');

(async () => {
  const edge = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
  const userDataDir = 'D:/Dev/maybe-useful/_tools/grok-reader/edge-profile';
  const context = await chromium.launchPersistentContext(userDataDir, {
    headless: false,
    executablePath: edge,
    viewport: { width: 1280, height: 900 },
    args: ['--disable-blink-features=AutomationControlled'],
  });
  const page = context.pages()[0] || await context.newPage();
  try {
    await page.goto('https://grok.com/share/bGVnYWN5LWNvcHk_7b16c216-effd-4033-840a-5e66ecc943ca', {
      waitUntil: 'domcontentloaded',
      timeout: 60000,
    });
    await page.waitForTimeout(30000);
    console.log('TITLE:', await page.title());
    console.log('URL:', page.url());
    const html = await page.content(); require('fs').writeFileSync('grok.html', html);
    const body = await page.locator('body').innerText().catch(() => '');
    console.log('BODY_LENGTH:', body.length);
    console.log('FRAMES:', page.frames().map(f => f.url()));
    console.log('---BODY---');
    console.log(body.slice(0, 50000));
    await page.screenshot({ path: 'D:/Dev/maybe-useful/_tools/grok-reader/grok.png', fullPage: false });
  } catch (error) {
    console.error('ERROR:', error.message);
    try { await page.screenshot({ path: 'D:/Dev/maybe-useful/_tools/grok-reader/grok-error.png' }); } catch {}
  } finally {
    await context.close();
  }
})();
