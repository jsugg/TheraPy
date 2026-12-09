import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../../../src/therapy/server/static/sw.js', import.meta.url), 'utf8');

test('install isolates the frame shell and activation removes the previous cache', async () => {
  const oldNames = ['therapy-shell-v62', 'therapy-shell-capture-v62'];
  const stores = new Map(oldNames.map(name => [name, new Map([['/app.js', 'old']])]));
  const handlers = new Map();
  let installedName, shell, claimed = false, skipped = false;
  const context = vm.createContext({
    self: {
      addEventListener: (name, fn) => handlers.set(name, fn),
      skipWaiting: async () => { skipped = true; },
      clients: {
        matchAll: async () => [{postMessage() {}}],
        claim: async () => { claimed = true; },
      },
    },
    caches: {
      open: async name => {
        installedName = name;
        if (!stores.has(name)) stores.set(name, new Map());
        return {addAll: async paths => {
          shell = [...paths];
          for (const path of paths) stores.get(name).set(path, 'new');
        }};
      },
      keys: async () => [...stores.keys()],
      delete: async name => stores.delete(name),
    },
  });
  vm.runInContext(source, context);
  let pending;
  handlers.get('install')({waitUntil: promise => { pending = promise; }});
  await pending;
  assert.equal(oldNames.includes(installedName), false, 'install must not write into a cache still served by an old worker');
  for (const name of oldNames) assert.deepEqual([...stores.get(name)], [['/app.js', 'old']]);
  assert.equal(skipped, true);
  assert.ok(shell.includes('/capture-v62/frame-clock.js'));
  handlers.get('activate')({waitUntil: promise => { pending = promise; }});
  await pending;
  assert.deepEqual([...stores.keys()], [installedName]);
  assert.equal(claimed, true);
  assert.deepEqual([...stores.get(installedName).keys()], shell);
});
