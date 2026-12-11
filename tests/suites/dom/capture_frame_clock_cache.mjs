import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../../../src/therapy/server/static/sw.js', import.meta.url), 'utf8');
const cacheName = source.match(/const CACHE = "([^"]+)"/)[1];
const version = cacheName.slice('therapy-shell-'.length);

test('install isolates the frame shell and lets older windows finish before their cache is removed', async () => {
  const oldNames = ['therapy-shell-v62', 'therapy-shell-capture-v62'];
  const stores = new Map(oldNames.map(name => [name, new Map([['/app.js', 'old']])]));
  const handlers = new Map();
  const windows = [{id: 'older', postMessage() {}}];
  let claimed = false, skipped = false;
  const context = vm.createContext({
    AbortSignal,
    fetch: async () => new Response('new', {headers: {'X-Therapy-Shell-Manifest': version}}),
    self: {
      registration: {},
      addEventListener: (name, fn) => handlers.set(name, fn),
      skipWaiting: async () => { skipped = true; },
      clients: {
        matchAll: async () => windows,
        claim: async () => { claimed = true; },
      },
    },
    caches: {
      open: async name => {
        if (!stores.has(name)) stores.set(name, new Map());
        return {put: async (path, response) => stores.get(name).set(path, await response.text())};
      },
      keys: async () => [...stores.keys()],
      delete: async name => stores.delete(name),
    },
  });
  vm.runInContext(source, context);
  let pending;
  const waitUntil = promise => { pending = promise; };
  handlers.get('install')({waitUntil});
  await pending;
  for (const name of oldNames) assert.deepEqual([...stores.get(name)], [['/app.js', 'old']]);
  assert.equal(skipped, false);
  assert.ok(stores.get(cacheName).has('/capture-v62/frame-clock.js'));
  handlers.get('message')({waitUntil, data: {type: 'SKIP_WAITING'}, source: windows[0]});
  await pending;
  assert.equal(skipped, true);
  handlers.get('activate')({waitUntil});
  await pending;
  assert.equal(claimed, false);
  assert.deepEqual([...stores.keys()], [...oldNames, cacheName]);
  handlers.get('message')({waitUntil, data: {type: 'sw_version', pageVersion: cacheName}, source: windows[0]});
  await pending;
  assert.deepEqual([...stores.keys()], [cacheName]);
});
