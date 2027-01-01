const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");

const staticDir = path.resolve(__dirname, "../../../src/therapy/server/static/ui");
const source = readFileSync(path.join(staticDir, "crisis-resources.js"), "utf8");
const bundle = readFileSync(path.join(staticDir, "crisis-contacts-bundle.js"), "utf8");

class Element extends EventTarget {
  children = [];
  value = "";
  open = false;
  showModal() { this.open = true; }
  attributes = new Map();
  setAttribute(name, value) { this.attributes.set(name, String(value)); }
  querySelector(selector) {
    return this.children.find(child => "." + child.className === selector) ?? null;
  }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  get childElementCount() { return this.children.length; }
}

function deferred() {
  let resolve;
  const promise = new Promise((done) => { resolve = done; });
  return { promise, resolve };
}

const flush = () => new Promise((resolve) => setImmediate(resolve));
const header = (country) => new Response(null, { headers: { "X-Therapy-Crisis-Country": country } });
const contactsFor = (country) => ({
  country,
  detected_country: country,
  countries: ["BR", "GB", "US"],
  contacts: [{ label: country, value: { BR: "188", GB: "116 123", US: "988" }[country] }],
  directory: null,
});
const json = (data) => new Response(JSON.stringify(data));

function controller(initial, { earlyOpen = false } = {}) {
  const elements = new Map();
  function element(id) {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  }
  const document = Object.assign(new EventTarget(), {
    getElementById: element,
    documentElement: { classList: { contains: () => earlyOpen } },
    querySelector: () => null,
    createElement: () => new Element(),
  });
  const fake = { fetch: async () => json(initial) };
  const context = vm.createContext({
    document,
    Event,
    Option: class { constructor(text, value) { Object.assign(this, { text, value }); } },
    I18n: { locale: () => "en", t: (key) => key },
    localStorage: { getItem: () => "BR" },
    fetch: (...args) => fake.fetch(...args),
  });
  context.window = context;
  if (earlyOpen) element("crisis-resources").showModal();
  vm.runInContext(bundle, context);
  vm.runInContext(source, context);
  const resources = context.CrisisResources;
  function country() {
    let current;
    resources.announce({
      readyState: "open",
      send: (body) => { current = JSON.parse(body).country; },
    });
    return current;
  }
  const publications = [];
  document.addEventListener("therapy:crisis-country", () => publications.push(country()));
  return {
    resources,
    fake,
    country,
    publications,
    dialog: element("crisis-resources"),
    picker: element("crisis-country"),
    status: element("crisis-country-status"),
    numbers: () => element("crisis-contacts").children.flatMap(
      (row) => row.children.filter((child) => child.href).map((child) => child.href),
    ),
  };
}

test("initialization fills public contacts for a covered dialog that is already open", () => {
  const app = controller(null, { earlyOpen: true });
  assert.deepEqual(app.numbers(), ["tel:188", "tel:192"]);
});

test("a failed country save keeps the confirmed contacts and its error", async () => {
  const app = controller(contactsFor("BR"));
  await app.resources.open();
  assert.deepEqual(app.numbers(), ["tel:188"]);
  const put = deferred();
  app.fake.fetch = (_url, options) => options?.method === "PUT"
    ? put.promise : Promise.resolve(json(contactsFor("BR")));
  app.picker.value = "US";
  app.picker.dispatchEvent(new Event("change"));
  await flush();
  const whileSaving = app.numbers();
  put.resolve(new Response(JSON.stringify({ detail: "save failed" }), { status: 500 }));
  await flush();

  assert.equal(app.status.textContent, "crisisSaveFailed");
  assert.equal(app.picker.value, "");
  assert.deepEqual(app.numbers(), ["tel:188"], "failed PUT emptied confirmed contacts");
  assert.deepEqual(whileSaving, ["tel:188"], "pending PUT hid confirmed contacts");
  assert.equal(app.country(), "BR");
});

for (const open of [true, false]) {
  test(`a superseded timezone result stays silent with the dialog ${open ? "open" : "closed"}`, async () => {
    const app = controller(contactsFor("BR"));
    if (open) await app.resources.open();
    else app.resources.setCountry("BR");
    app.publications.length = 0;
    const earlier = deferred();
    const later = deferred();
    const laterStarted = deferred();
    const old = app.resources.reportTimezone(() => earlier.promise);
    const next = app.resources.reportTimezone(() => {
      laterStarted.resolve();
      return later.promise;
    });
    earlier.resolve(json({ crisis: contactsFor("US") }));
    await old;
    await laterStarted.promise;
    assert.equal(app.country(), "BR", "superseded timezone report published while a newer request was pending");
    assert.deepEqual(app.publications, []);
    if (open) assert.deepEqual(app.numbers(), ["tel:188"]);

    app.fake.fetch = async () => json(contactsFor("GB"));
    later.resolve(json({ crisis: contactsFor("GB") }));
    await next;
    await flush();
    assert.deepEqual(app.publications, ["GB"]);
    if (open) assert.deepEqual(app.numbers(), ["tel:116123"]);
  });
}

test("a superseded override reset stays silent while a detection is pending", async () => {
  const app = controller({ ...contactsFor("US"), country_override: "US", detected_country: "BR" });
  await app.resources.open();
  app.publications.length = 0;
  const put = deferred();
  const putStarted = deferred();
  app.fake.fetch = () => {
    putStarted.resolve();
    return put.promise;
  };
  app.picker.value = "";
  app.picker.dispatchEvent(new Event("change"));
  await putStarted.promise;
  const later = deferred();
  const laterStarted = deferred();
  const next = app.resources.reportTimezone(() => {
    laterStarted.resolve();
    return later.promise;
  });
  put.resolve(json(contactsFor("BR")));
  await laterStarted.promise;
  assert.equal(app.country(), "US", "superseded PUT published while a newer request was pending");
  assert.deepEqual(app.publications, []);
  assert.deepEqual(app.numbers(), ["tel:988"]);

  app.fake.fetch = async () => json(contactsFor("GB"));
  later.resolve(json({ crisis: contactsFor("GB") }));
  await next;
  await flush();
  assert.deepEqual(app.publications, ["GB"]);
  assert.deepEqual(app.numbers(), ["tel:116123"]);
});

test("an open dialog and its prompt switch together after the refreshed read", async () => {
  const app = controller(contactsFor("BR"));
  await app.resources.open();
  const read = deferred();
  const readStarted = deferred();
  app.fake.fetch = () => {
    readStarted.resolve();
    return read.promise;
  };
  await app.resources.reportTimezone(async () => header("US"));
  await readStarted.promise;
  assert.equal(app.country(), "BR");
  assert.deepEqual(app.numbers(), ["tel:188"]);

  read.resolve(json(contactsFor("US")));
  await flush();
  assert.equal(app.country(), "US");
  assert.deepEqual(app.numbers(), ["tel:988"]);
});

test("reopening the dialog does not show contacts superseded while closed", async () => {
  const app = controller(contactsFor("BR"));
  await app.resources.open();
  app.dialog.open = false;
  await app.resources.reportTimezone(async () => json({ crisis: contactsFor("US") }));
  assert.equal(app.country(), "US");

  const read = deferred();
  app.fake.fetch = () => read.promise;
  const opened = app.resources.open();
  assert.deepEqual(app.numbers(), ["tel:988"]);
  read.resolve(json(contactsFor("US")));
  await opened;
  assert.deepEqual(app.numbers(), ["tel:988"]);
});
