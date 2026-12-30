import chromium from '@sparticuz/chromium'; import { chromium as pw } from 'playwright-core'; import { spawn } from 'node:child_process'; import fs from 'node:fs'; import os from 'node:os'; import path from 'node:path';
export const root = path.resolve(import.meta.dirname, '..'), PHOTO = path.join(root, 'test/files/chelsea.jpg'), DOG = path.join(root, 'test/files/dog.jpg');
/** Start the real server and a real browser. Returns a page maker and a stop function. args: other start options for the browser. */
export async function start(args = chromium.args) {
  const data = fs.mkdtempSync(path.join(os.tmpdir(), 'swm-')), port = 8700 + Math.floor(Math.random() * 500), php = spawn('php', ['-S', `127.0.0.1:${port}`, '-t', path.join(root, 'web')], { env: { ...process.env, SWM_DATA: data, PHP_CLI_SERVER_WORKERS: '4' }, stdio: 'ignore', detached: true }), at = `http://127.0.0.1:${port}/`;
  for (let i = 0; i < 50; i++) { try { await fetch(at + 'api/index.php'); break; } catch { await new Promise(r => setTimeout(r, 100)); } }
  const b = await pw.launch({ executablePath: await chromium.executablePath(), args, headless: true }), errors = [];
  const page = async (o = {}) => { const c = await b.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, ...o }), g = await c.newPage(); g.setDefaultTimeout(45000); g.on('pageerror', e => errors.push(e.message)); return g; };
  return { page, at, errors, stop: async () => { await b.close(); try { process.kill(-php.pid); } catch { } fs.rmSync(data, { recursive: true, force: true }); } };
}
export const ready = g => g.waitForFunction(() => __swm.photos.length && __swm.photos.every(p => p.cut || p.fail) && __swm.stickers.every(s => s.img));
