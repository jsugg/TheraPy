import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";

const script = readFileSync(new URL("../../../src/therapy/server/static/ui/signin.js", import.meta.url), "utf8");
const minimum = Number(process.argv[2]);

async function check(language, mode) {
  const fields = new Map();
  function field(id) {
    if (!fields.has(id)) fields.set(id, {
      dataset: {}, value: "", focus() {}, setAttribute() {}, removeAttribute() {},
      addEventListener(type, action) { this[type] = action; },
    });
    return fields.get(id);
  }
  const register = mode === "register";
  const form = field("credentials");
  form.elements = {email: field("email"), password: field("password"), confirm: field("confirm")};
  field("google").form = {elements: {return_to: {}}, append() {}, addEventListener() {}};
  const posts = [];
  runInNewContext(script, {
    URLSearchParams, navigator: {language}, window: {addEventListener() {}},
    document: {documentElement: {}, getElementById: field, createElement: () => ({})},
    history: {replaceState() {}},
    location: {hash: register ? "#invite=test" : "#reset=test", search: "", pathname: "/", assign() {}},
    async fetch(path, init) {
      if (path.endsWith("/inspect")) return {ok: true, json: async () => ({state: register ? "pending" : "valid"})};
      if (init.method === "POST") posts.push([path, JSON.parse(init.body).password]);
      return {ok: true, json: async () => ({})};
    },
  });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(form.dataset.mode, mode);
  const label = field("password-label").textContent;
  field("email").value = "friend@example.test";
  const submit = async password => {
    field("password").value = field("confirm").value = password;
    await form.submit({preventDefault() {}});
  };
  const short = "a".repeat(minimum - 2) + "🌱";
  await submit(short);
  assert.equal(field("form-error").dataset.state, "password_too_short");
  assert.equal(posts.length, 0);
  const error = field("form-error").textContent;
  await submit(short + "x");
  assert.deepEqual(posts, [[register ? "/api/auth/register" : "/api/auth/password-reset/confirm", short + "x"]]);
  return [label, error];
}

const expected = {
  en: [`Password (at least ${minimum} characters)`, `Use at least ${minimum} characters for your password.`],
  es: [`Contraseña (al menos ${minimum} caracteres)`, `Usa al menos ${minimum} caracteres en tu contraseña.`],
  pt: [`Senha (pelo menos ${minimum} caracteres)`, `Use pelo menos ${minimum} caracteres na sua senha.`],
};
const messages = [];
for (const [lang, copy] of Object.entries(expected)) {
  for (const mode of ["register", "reset"]) {
    const actual = await check(lang, mode);
    assert.deepEqual(actual, copy, `${lang} ${mode} password label and error`);
    messages.push(...actual);
  }
}
console.log(JSON.stringify(messages));
