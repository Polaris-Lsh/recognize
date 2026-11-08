const { chromium } = require('playwright-core');
(async () => {
  const context = await chromium.launchPersistentContext('D:/Dev/maybe-useful/_tools/grok-reader/edge-profile', {
    headless: false,
    executablePath: 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    viewport: { width: 1280, height: 900 },
    args: ['--disable-blink-features=AutomationControlled'],
  });
  const page = context.pages()[0] || await context.newPage();
  page.on('response', async (r) => {
    const u = r.url();
    if (u.includes('grok.com') && (u.includes('api') || u.includes('share') || u.includes('conversation'))) {
      console.log('RESP', r.status(), u);
      try {
        const ct = r.headers()['content-type'] || '';
        if (ct.includes('json')) {
          const t = await r.text();
          if (t.includes('视觉') || t.includes('模拟') || t.includes('conversation')) {
            console.log('JSON', t.slice(0, 500));
            require('fs').appendFileSync('net-bodies.txt', u + '\n' + t.slice(0, 2000000) + '\n---\n');
          }
        }
      } catch {}
    }
  });
  await page.goto('https://grok.com/share/bGVnYWN5LWNvcHk_0ae966fe-6d6b-432d-8ba3-987cfd6552ae', {waitUntil:'domcontentloaded', timeout:60000});
  await page.waitForTimeout(35000);
  console.log('TITLE', await page.title());
  console.log('URL', page.url());
  const perf = await page.evaluate(() => performance.getEntriesByType('resource').map(e => e.name).filter(n => /api|share|conversation|graphql|rest/i.test(n)));
  console.log('PERF', JSON.stringify(perf.slice(0,50), null, 2));
  await context.close();
})();
