import assert from 'node:assert/strict';
import test from 'node:test';

import { createAppServer } from '../server.js';

async function withTestServer(fn) {
  const server = createAppServer();
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const address = server.address();
  assert.equal(address.address, '127.0.0.1', 'Server must bind strictly to 127.0.0.1');
  const baseUrl = `http://127.0.0.1:${address.port}`;
  try {
    await fn(baseUrl);
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
}

test('GET / serves index.html with per-request CSP nonce and hardened security headers', async () => {
  await withTestServer(async (baseUrl) => {
    const res1 = await fetch(`${baseUrl}/`);
    assert.equal(res1.status, 200);
    assert.match(res1.headers.get('content-type') || '', /^text\/html/);
    assert.equal(res1.headers.get('x-content-type-options'), 'nosniff');
    assert.equal(res1.headers.get('x-frame-options'), 'DENY');
    assert.equal(res1.headers.get('cross-origin-resource-policy'), 'same-origin');
    assert.match(res1.headers.get('permissions-policy') || '', /camera=\(\)/);

    const csp1 = res1.headers.get('content-security-policy') || '';
    assert.match(csp1, /worker-src 'self'/, 'CSP must allow same-origin AI Web Worker');
    const nonceMatch1 = csp1.match(/'nonce-([^']+)'/);
    assert.ok(nonceMatch1, `Expected CSP nonce in header: ${csp1}`);
    const html1 = await res1.text();
    const scriptTags = html1.match(/<script\b[^>]*>/g) || [];
    assert.equal(scriptTags.length, 2, 'Expected FOUC theme script + main module script');
    for (const tag of scriptTags) {
      assert.ok(
        tag.includes(`nonce="${nonceMatch1[1]}"`),
        `Every HTML script tag must carry matching per-request CSP nonce: ${tag}`
      );
    }
    assert.ok(
      html1.includes('<meta name="color-scheme" content="light dark">'),
      'HTML head must declare light dark color-scheme support'
    );
    assert.ok(
      html1.includes('role="tablist"'),
      'Topbar must expose accessible tablist navigation'
    );
    assert.ok(!html1.includes('{{CSP_NONCE}}'), 'Template placeholder must be replaced');

    // Second request must rotate cryptographic nonce
    const res2 = await fetch(`${baseUrl}/`);
    const csp2 = res2.headers.get('content-security-policy') || '';
    const nonceMatch2 = csp2.match(/'nonce-([^']+)'/);
    assert.ok(nonceMatch2);
    assert.notEqual(nonceMatch1[1], nonceMatch2[1], 'CSP nonce must be freshly generated per request');
  });
});

test('Shared simulation engine and frontend ES modules are served with text/javascript MIME type', async () => {
  await withTestServer(async (baseUrl) => {
    for (const route of [
      '/engine/simulation.js',
      '/engine/tracks.js',
      '/engine/ai/trainer.js',
      '/engine/ai/mlp.js',
      '/js/main.js',
      '/js/ai-worker.js',
      '/js/ai-chart.js',
      '/js/ai-theory.js',
      '/styles.css',
    ]) {
      const res = await fetch(`${baseUrl}${route}`);
      assert.equal(res.status, 200, `Expected 200 for ${route}`);
      const expectedMime = route.endsWith('.css') ? /^text\/css/ : /^text\/javascript/;
      assert.match(res.headers.get('content-type') || '', expectedMime);
    }
  });
});

test('Server blocks path traversal, disallowed HTTP methods, and cross-site Fetch Metadata requests', async () => {
  await withTestServer(async (baseUrl) => {
    // Path traversal attempts (raw and percent-encoded)
    const traversalPaths = [
      '/../package.json',
      '/%2e%2e/package.json',
      '/engine/%2e%2e/server.js',
      '/js/..%2f..%2fserver.js',
      '/server.js',
    ];
    for (const badPath of traversalPaths) {
      const res = await fetch(`${baseUrl}${badPath}`);
      assert.ok(
        res.status === 403 || res.status === 404,
        `Expected 403/404 for ${badPath}, got ${res.status}`
      );
    }

    // Disallowed HTTP methods
    for (const method of ['POST', 'PUT', 'DELETE']) {
      const res = await fetch(`${baseUrl}/`, { method });
      assert.equal(res.status, 405, `Expected 405 for ${method}`);
      assert.equal(res.headers.get('allow'), 'GET, HEAD');
    }

    // Cross-site Fetch Metadata non-navigational subresource fetch
    const crossSiteRes = await fetch(`${baseUrl}/engine/simulation.js`, {
      headers: {
        'Sec-Fetch-Site': 'cross-site',
        'Sec-Fetch-Mode': 'cors',
        'Sec-Fetch-Dest': 'script',
      },
    });
    assert.equal(crossSiteRes.status, 403);
  });
});
