/**
 * Zero-dependency hardened local Node.js HTTP server for the 2D Circuit Racing Game.
 * Serves `public/` static assets and shares `src/engine/` ES modules directly with the browser.
 *
 * Security notes:
 * - Binds strictly to 127.0.0.1 by default (never 0.0.0.0 in dev/test).
 * - Enforces strict HTTP method allow-list (GET, HEAD), path traversal boundary checks,
 *   Fetch Metadata cross-site isolation, and per-request CSP nonces.
 * - TODO(security): If multi-user accounts, persistent server-side leaderboards, or file uploads
 *   are added in a future phase, add server-side authentication (OAuth/Argon2), CSRF protection,
 *   rate limiting, and parameterized database queries.
 */

import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PUBLIC_DIR = path.resolve(__dirname, 'public');
const ENGINE_DIR = path.resolve(__dirname, 'src', 'engine');

const ALLOWED_METHODS = new Set(['GET', 'HEAD']);

const MIME_TYPES = Object.freeze({
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
});

/**
 * Applies standard defense-in-depth HTTP security headers.
 */
function setSecurityHeaders(res, nonce = null) {
  const scriptDirective = nonce
    ? `script-src 'nonce-${nonce}' 'strict-dynamic'`
    : "script-src 'self'";

  const csp = [
    "default-src 'self'",
    scriptDirective,
    "worker-src 'self'",
    "style-src 'self'",
    "img-src 'self' data:",
    "font-src 'self'",
    "connect-src 'self'",
    "object-src 'none'",
    "base-uri 'none'",
    "frame-ancestors 'none'",
    "form-action 'self'",
  ].join('; ');

  res.setHeader('Content-Security-Policy', csp);
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('X-Frame-Options', 'DENY');
  res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
  res.setHeader('Permissions-Policy', 'camera=(), geolocation=(), microphone=()');
  res.setHeader('Cross-Origin-Opener-Policy', 'same-origin-allow-popups');
  res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
  res.setHeader('Cache-Control', 'no-store');
  res.setHeader('Vary', 'Sec-Fetch-Dest, Sec-Fetch-Mode, Sec-Fetch-Site');
}

/**
 * Rejects suspicious cross-site non-navigational requests via Fetch Metadata headers.
 */
function isAllowedFetchMetadata(req) {
  const site = req.headers['sec-fetch-site'];
  if (!site) return true; // Direct navigation / legacy / non-browser test client
  if (site === 'same-origin' || site === 'none') return true;

  const mode = req.headers['sec-fetch-mode'];
  const dest = req.headers['sec-fetch-dest'];
  if (
    site === 'cross-site' &&
    mode === 'navigate' &&
    req.method === 'GET' &&
    dest !== 'object' &&
    dest !== 'embed'
  ) {
    return true;
  }
  return false;
}

/**
 * Safely resolves a URL pathname into an allowlisted root directory,
 * enforcing a trailing path separator check to block partial-prefix and traversal attacks.
 */
function resolveSafeFilePath(urlPathname) {
  if (urlPathname.includes('\0') || urlPathname.includes('\\')) {
    return null;
  }

  const segments = urlPathname.split('/');
  if (segments.some((seg) => seg === '..' || seg === '.')) {
    return null;
  }

  let baseDir = PUBLIC_DIR;
  let relativePart = urlPathname === '/' ? 'index.html' : urlPathname.replace(/^\/+/, '');

  if (urlPathname === '/engine' || urlPathname.startsWith('/engine/')) {
    baseDir = ENGINE_DIR;
    relativePart = urlPathname.slice('/engine/'.length);
    if (!relativePart) return null;
  }

  const resolved = path.resolve(baseDir, relativePart);
  if (!resolved.startsWith(baseDir + path.sep)) {
    return null;
  }

  const ext = path.extname(resolved).toLowerCase();
  if (!Object.hasOwn(MIME_TYPES, ext)) {
    return null;
  }

  return { resolved, ext };
}

function sendPlainError(res, statusCode, message) {
  setSecurityHeaders(res);
  res.writeHead(statusCode, { 'Content-Type': 'text/plain; charset=utf-8' });
  res.end(message);
}

export function createAppServer() {
  return http.createServer(async (req, res) => {
    try {
      if (!req.method || !ALLOWED_METHODS.has(req.method)) {
        res.setHeader('Allow', 'GET, HEAD');
        sendPlainError(res, 405, 'Method Not Allowed');
        return;
      }

      if (!isAllowedFetchMetadata(req)) {
        sendPlainError(res, 403, 'Forbidden');
        return;
      }

      const rawUrl = req.url || '/';
      if (/%(?:2e|2f|5c|00)/i.test(rawUrl)) {
        sendPlainError(res, 403, 'Forbidden');
        return;
      }

      let decodedPathname;
      try {
        const parsed = new URL(rawUrl, 'http://127.0.0.1');
        decodedPathname = decodeURIComponent(parsed.pathname);
      } catch {
        sendPlainError(res, 400, 'Bad Request');
        return;
      }

      if (decodedPathname === '/favicon.ico') {
        setSecurityHeaders(res);
        res.writeHead(204);
        res.end();
        return;
      }

      const target = resolveSafeFilePath(decodedPathname);
      if (!target) {
        sendPlainError(res, 403, 'Forbidden');
        return;
      }

      let content;
      try {
        const stat = await fs.stat(target.resolved);
        if (!stat.isFile()) {
          sendPlainError(res, 404, 'Not Found');
          return;
        }
        content = await fs.readFile(target.resolved);
      } catch (err) {
        if (err && err.code === 'ENOENT') {
          sendPlainError(res, 404, 'Not Found');
          return;
        }
        sendPlainError(res, 500, 'Internal Server Error');
        return;
      }

      if (target.ext === '.html') {
        const nonce = crypto.randomBytes(16).toString('base64');
        const htmlText = content.toString('utf-8').replaceAll('{{CSP_NONCE}}', nonce);
        setSecurityHeaders(res, nonce);
        res.writeHead(200, { 'Content-Type': MIME_TYPES['.html'] });
        res.end(req.method === 'HEAD' ? undefined : htmlText);
        return;
      }

      setSecurityHeaders(res);
      res.writeHead(200, { 'Content-Type': MIME_TYPES[target.ext] });
      res.end(req.method === 'HEAD' ? undefined : content);
    } catch {
      sendPlainError(res, 500, 'Internal Server Error');
    }
  });
}

const isMainModule =
  process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;

if (isMainModule) {
  const port = Number.parseInt(process.env.PORT || '3000', 10) || 3000;
  const host = '127.0.0.1';
  const server = createAppServer();
  server.listen(port, host, () => {
    console.log(`Circuit Racer server running at http://${host}:${port}`);
  });
}
