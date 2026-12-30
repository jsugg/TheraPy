/* What the person likes to be called and their birthday: asked when the app opens
 * without them, edited from More, and what their birthday week changes. */
(() => {
  "use strict";

  const gate = window.TherapyAccountGate;
  const KNOWN_KEY = "profileKnown";
  // A silent server may not keep anybody at the door: no answer in this time, no question.
  const LOAD_TIMEOUT_MS = 4000;
  const SAVE_TIMEOUT_MS = 8000;
  const STALE_MS = 60_000;
  const OLDEST_YEARS = 120;
  const LABELS = { profile: "profile" };

  let profile = null;
  let loadedAt = -Infinity;
  let revision = 0;

  I18n.extend({
    en: {
      profile: "Profile",
      profileAskTitle: "About you",
      profileAskWhy: "It helps me talk with you. You can change it later in the menu, under Profile.",
      profileName: "What do you like to be called?",
      profileBirthday: "When is your birthday?",
      profileDay: "Day", profileMonth: "Month", profileYear: "Year",
      profileNameMissing: "Write what you like to be called.",
      profileDateWrong: "Check the day, month and year.",
      profileNotSaved: "I couldn't save this. You can go in now, and I'll ask again next time.",
      birthdayCelebration: "Birthday celebration",
      birthdayCelebrationDesc: "Birthday hats that week, and a happy birthday when we talk that day. On by default.",
    },
    es: {
      profile: "Perfil",
      profileAskTitle: "Sobre ti",
      profileAskWhy: "Me ayuda a hablar contigo. Puedes cambiarlo después en el menú, en Perfil.",
      profileName: "¿Cómo te gusta que te llamen?",
      profileBirthday: "¿Cuándo es tu cumpleaños?",
      profileDay: "Día", profileMonth: "Mes", profileYear: "Año",
      profileNameMissing: "Escribe cómo te gusta que te llamen.",
      profileDateWrong: "Revisa el día, el mes y el año.",
      profileNotSaved: "No pude guardarlo. Puedes entrar ahora y te lo preguntaré la próxima vez.",
      birthdayCelebration: "Celebración de cumpleaños",
      birthdayCelebrationDesc: "Gorros de cumpleaños esa semana y una felicitación cuando hablemos ese día. Activada por defecto.",
    },
    pt: {
      profile: "Perfil",
      profileAskTitle: "Sobre você",
      profileAskWhy: "Isso me ajuda a conversar com você. Dá para mudar depois no menu, em Perfil.",
      profileName: "Como você gosta que te chamem?",
      profileBirthday: "Quando é seu aniversário?",
      profileDay: "Dia", profileMonth: "Mês", profileYear: "Ano",
      profileNameMissing: "Escreva como você gosta que te chamem.",
      profileDateWrong: "Confira o dia, o mês e o ano.",
      profileNotSaved: "Não consegui salvar. Você pode entrar agora, e eu pergunto de novo na próxima vez.",
      birthdayCelebration: "Comemoração de aniversário",
      birthdayCelebrationDesc: "Chapéus de aniversário na semana e parabéns quando conversarmos no dia. Ligada por padrão.",
    },
  });

  window.TherapyProfile = Object.freeze({ row, isControl, choose });

  const complete = () => Boolean(profile?.name && profile?.birthday);

  async function request(path, method = "GET", body = undefined) {
    const response = await fetch(path, {
      method,
      cache: "no-store",
      headers: body === undefined ? {} : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: AbortSignal.timeout(method === "GET" ? LOAD_TIMEOUT_MS : SAVE_TIMEOUT_MS),
    });
    if (!response.ok) throw new Error(`${method} ${path} failed (${response.status})`);
    return response.json();
  }

  function accept(next) {
    profile = next;
    window.AccountPrefs?.set(KNOWN_KEY, complete() ? "1" : "");
    window.Companion?.setBirthdayWeek((next.birthday_week ?? []).map(Date.parse));
  }

  async function load() {
    const asked = ++revision;
    loadedAt = performance.now();
    try {
      const next = await request("/api/profile");
      if (asked === revision) accept(next);
    } catch {
      // Offline or an older server: nothing to show or ask this time.
      loadedAt = -Infinity;
    }
  }

  async function save(changes) {
    const asked = ++revision;
    const next = await request("/api/profile", "PATCH", changes);
    if (asked === revision) accept(next);
  }

  // ---- The form, shared by the first opening and the Profile section -----

  function element(tag, props = {}, children = []) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
      if (key === "i18n") {
        node.dataset.i18n = value;
        node.textContent = I18n.t(value);
      } else node.setAttribute(key, value);
    }
    node.append(...children);
    return node;
  }

  function field(label, control) {
    return element("label", {}, [element("span", { i18n: label }), control]);
  }

  function monthName(index) {
    const name = new Intl.DateTimeFormat(I18n.locale(), { month: "long", timeZone: "UTC" })
      .format(Date.UTC(2000, index, 1));
    return name.charAt(0).toLocaleUpperCase(I18n.locale()) + name.slice(1);
  }

  function dateFrom(day, month, year) {
    if (!/^\d{1,2}$/.test(day) || !month || !/^\d{4}$/.test(year)) return null;
    const date = new Date(2000, 0, 1);
    date.setFullYear(Number(year), Number(month) - 1, Number(day));
    if (date.getMonth() !== Number(month) - 1) return null;
    const oldest = new Date();
    oldest.setHours(0, 0, 0, 0);
    oldest.setFullYear(oldest.getFullYear() - OLDEST_YEARS);
    if (date > new Date() || date < oldest) return null;
    return `${year}-${month.padStart(2, "0")}-${day.padStart(2, "0")}`;
  }

  function profileForm(onSaved, onFailed) {
    const digits = (name, length, autocomplete, enterkeyhint) => {
      const input = element("input", {
        name, type: "text", inputmode: "numeric", pattern: "[0-9]*",
        maxlength: length, autocomplete, spellcheck: "false", enterkeyhint,
      });
      input.addEventListener("beforeinput", (event) => {
        if (event.inputType === "insertText" && typeof event.data === "string" && !/\d/.test(event.data)) {
          event.preventDefault();
        }
      });
      const sanitize = () => {
        const raw = input.value;
        const clean = raw.replace(/\D+/g, "").slice(0, length);
        if (clean === raw) return;
        const start = input.selectionStart;
        const caret = start == null ? clean.length : raw.slice(0, start).replace(/\D+/g, "").length;
        input.value = clean;
        if (start != null) {
          const next = Math.min(caret, clean.length);
          input.setSelectionRange(next, next);
        }
      };
      input.addEventListener("input", sanitize);
      input.addEventListener("compositionend", sanitize);
      input.addEventListener("paste", (event) => {
        const pasted = event.clipboardData?.getData("text");
        if (typeof pasted !== "string") return;
        const clean = pasted.replace(/\D+/g, "");
        if (clean === pasted) return;
        event.preventDefault();
        const start = input.selectionStart ?? input.value.length;
        const end = input.selectionEnd ?? input.value.length;
        const nextValue = (input.value.slice(0, start) + clean + input.value.slice(end)).replace(/\D+/g, "").slice(0, length);
        const caret = Math.min(start + clean.length, nextValue.length);
        input.value = nextValue;
        input.setSelectionRange(caret, caret);
      });
      return input;
    };
    const name = element("input", {
      name: "name", type: "text", maxlength: 40, autocomplete: "given-name", autocapitalize: "words", enterkeyhint: "next",
    });
    const day = digits("day", 2, "bday-day", "next");
    const month = element("select", { name: "month", autocomplete: "bday-month" }, [
      element("option", { value: "" }),
      ...Array.from({ length: 12 }, (_, index) => {
        const option = element("option", { value: String(index + 1) });
        option.textContent = monthName(index);
        return option;
      }),
    ]);
    const year = digits("year", 4, "bday-year", "done");
    const message = element("p", { id: "profile-message", class: "profile-message", role: "alert" });
    const submit = element("button", { type: "submit", class: "is-primary primary", i18n: "save" });
    const form = element("form", { class: "profile-form", novalidate: "" }, [
      field("profileName", name),
      element("fieldset", {}, [
        element("legend", { i18n: "profileBirthday" }),
        field("profileDay", day), field("profileMonth", month), field("profileYear", year),
      ]),
      message, submit,
    ]);
    if (profile?.name) name.value = profile.name;
    if (profile?.birthday) {
      [year.value, month.value, day.value] = profile.birthday.split("-").map((part) => String(Number(part)));
    }

    const mark = (controls, wrong) => {
      for (const control of controls) {
        for (const [key, value] of [["aria-invalid", "true"], ["aria-describedby", "profile-message"]]) {
          if (wrong) control.setAttribute(key, value);
          else control.removeAttribute(key);
        }
      }
    };
    const say = (key) => {
      if (key) message.dataset.i18n = key;
      else delete message.dataset.i18n;
      message.textContent = key ? I18n.t(key) : "";
    };
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const wanted = name.value.trim();
      const birthday = dateFrom(day.value.trim(), month.value, year.value.trim());
      mark([name], !wanted);
      mark([day, month, year], !birthday);
      say(!wanted ? "profileNameMissing" : !birthday ? "profileDateWrong" : null);
      if (!wanted || !birthday) return (wanted ? day : name).focus();
      submit.disabled = true;
      try {
        await save({ name: wanted, birthday });
        onSaved();
      } catch (error) {
        console.warn("[profile not saved]", error);
        say(onFailed ? "profileNotSaved" : "requestFailed");
        onFailed?.(form);
      } finally {
        submit.disabled = false;
      }
    });
    return form;
  }

  // ---- The first opening ------------------------------------------------

  function ask(signal) {
    return new Promise((resolve) => {
      const dialog = element("dialog", {
        id: "profile-ask", "aria-labelledby": "profile-ask-title",
        "data-therapy-gate": "", "data-therapy-onboarding": "",
      }, [
        element("h1", { id: "profile-ask-title", i18n: "profileAskTitle" }),
        element("p", { i18n: "profileAskWhy" }),
        profileForm(() => dialog.close(), (form) => {
          if (form.querySelector(".profile-continue")) return;
          const goIn = element("button", { type: "button", class: "profile-continue is-quiet", i18n: "continue" });
          goIn.addEventListener("click", () => dialog.close());
          form.append(goIn);
        }),
        ...[gate.crisisButton?.()].filter(Boolean),
      ]);
      const done = () => {
        dialog.remove();
        resolve();
      };
      dialog.addEventListener("cancel", (event) => event.preventDefault());
      dialog.addEventListener("close", done, { once: true });
      signal.addEventListener("abort", done, { once: true });
      document.body.append(dialog);
      dialog.showModal();
      // The PIN's picture must not come back when this closes.
      void Promise.allSettled(dialog.getAnimations().map((animation) => animation.finished))
        .then(() => document.querySelector("[data-gate-leaving]")?.remove());
    });
  }

  gate?.registerOnboardingStep?.(async ({ signal }) => {
    const loading = load();
    // Once the answers are known, opening the app never waits for them again.
    if (window.AccountPrefs?.get(KNOWN_KEY) === "1") return;
    await loading;
    if (!signal.aborted && profile && !complete()) await ask(signal);
  });

  // ---- More ---------------------------------------------------------------

  function isControl(id) {
    return Object.hasOwn(LABELS, id);
  }

  function row(id, group) {
    const value = profile?.name;
    return {
      id, label: I18n.t(LABELS[id]), ...(value ? { value } : {}), ...(group === undefined ? {} : { group }),
    };
  }

  async function choose(id) {
    if (!profile) await load();
    if (!profile) {
      Toast.show({ message: I18n.t("requestFailed"), duration: 6000, noticeKey: "request-failed" });
      return "back";
    }
    return openProfile();
  }

  function icon(href) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", "icon");
    svg.setAttribute("aria-hidden", "true");
    const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    use.setAttribute("href", href);
    svg.append(use);
    return svg;
  }

  function openProfile() {
    const close = element("button", { type: "button", class: "icon-button owner-close", "aria-label": I18n.t("close") }, [icon("#i-x")]);
    close.addEventListener("click", () => dialog.close());
    const head = element("header", { class: "owner-head" }, [
      element("h2", { id: "profile-title", i18n: "profile" }), close,
    ]);
    const dialog = element("dialog", {
      id: "profile-dialog", class: "owner-accounts", "aria-labelledby": "profile-title",
    }, [head, profileForm(() => window.TherapyMore.returnToMore()), celebration()]);
    dialog.addEventListener("click", (event) => {
      if (event.target === dialog) dialog.close();
    });
    dialog.addEventListener("close", () => dialog.remove());
    document.body.append(dialog);
    window.TherapyMore.attachBack(dialog, { header: head });
    dialog.showModal();
  }

  // The celebration sits with the birthday it celebrates, and saves the moment it is switched.
  function celebration() {
    const toggle = element("button", {
      type: "button", role: "switch", class: "profile-switch",
      "aria-checked": String(profile.celebrate), "aria-describedby": "profile-celebrate-desc",
    }, [element("span", { i18n: "birthdayCelebration" })]);
    const failed = element("p", { class: "profile-option-error", role: "alert" });
    // This switch saves by itself, under a form that has a Save button: it says that it did.
    const kept = element("p", { class: "profile-option-saved", role: "status" });
    let saving = false;
    toggle.addEventListener("click", async () => {
      if (saving) return;
      saving = true;
      const wanted = toggle.getAttribute("aria-checked") !== "true";
      toggle.setAttribute("aria-checked", String(wanted));
      failed.textContent = "";
      kept.textContent = "";
      try {
        await save({ celebrate: wanted });
        kept.textContent = I18n.t("saved");
      } catch {
        toggle.setAttribute("aria-checked", String(!wanted));
        failed.textContent = I18n.t("requestFailed");
      }
      saving = false;
    });
    return element("div", { class: "profile-option" }, [
      toggle, element("p", { id: "profile-celebrate-desc", i18n: "birthdayCelebrationDesc" }), kept, failed,
    ]);
  }

  // ---- Keeping up ---------------------------------------------------------

  // Another device may have changed an answer or the option while this page waited.
  function returned() {
    if (document.visibilityState === "visible"
      && !document.documentElement.classList.contains("therapy-covered")
      && performance.now() - loadedAt > STALE_MS) void load();
  }
  document.addEventListener("therapy:uncovered", returned);
  document.addEventListener("visibilitychange", returned);
  // The week follows the person's clock, which the server may only now have learned.
  document.addEventListener("therapy:timezone", () => {
    if (profile && profile.timezone !== window.DateGroups.timezone()) void load();
  });
  if (!gate) void load();
})();
