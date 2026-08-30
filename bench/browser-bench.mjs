#!/usr/bin/env node
/**
 * Run the browser benchmark in real Chrome and print what the page logged.
 * Serves the repo over localhost because the engine loads the lexicon by fetch.
 *
 *   node bench/browser-bench.mjs [--cost 0.42] [--reps 15]
 */
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { dirname, resolve, join, extname } from 'node:path';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const require = createRequire('/home/shane/projects/PerceptionLabs/webshot/');
const puppeteer = require('puppeteer-core');

const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.bin': 'application/octet-stream' };

const server = createServer(async (req, res) => {
  const url = new URL(req.url, 'http://localhost');
  const p = url.pathname === '/' ? '/bench/browser/index.html' : url.pathname;
  try {
    const body = await readFile(join(ROOT, p));
    res.writeHead(200, { 'content-type': TYPES[extname(p)] ?? 'application/octet-stream' });
    res.end(body);
  } catch {
    res.writeHead(404); res.end('not found');
  }
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const port = server.address().port;

const browser = await puppeteer.launch({
  executablePath: '/opt/google/chrome/chrome',
  headless: true,
  args: ['--no-sandbox', '--disable-dev-shm-usage'],
});
const page = await browser.newPage();
const done = new Promise((resolve) => {
  page.on('console', (msg) => {
    const t = msg.text();
    if (t === 'BENCH_DONE') resolve();
    else console.log(t);
  });
  page.on('pageerror', (e) => { console.error('PAGE ERROR', e.message); resolve(); });
});
const qs = process.argv.slice(2).join('&').replace(/--/g, '').replace(/ /g, '=');
await page.goto(`http://127.0.0.1:${port}/?${qs}`, { waitUntil: 'domcontentloaded' });
await Promise.race([done, new Promise((r) => setTimeout(r, 180000))]);
await browser.close();
server.close();
