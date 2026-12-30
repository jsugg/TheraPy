(() => {
  "use strict";

  const locationCodes = new Set(`
    AD AE AF AG AI AL AM AO AQ AR AS AT AU AW AX AZ BA BB BD BE BF BG BH BI BJ
    BL BM BN BO BQ BR BS BT BV BW BY BZ CA CA-NU CC CD CF CG CH CI CK CL CM CN
    CO CR CU CV CW CX CY CZ DE DJ DK DM DO DZ EC EE EG EH ER ES ET FI FJ FK FM
    FO FR GA GB GD GE GF GG GH GI GL GM GN GP GQ GR GS GT GU GW GY HK HM HN HR
    HT HU ID IE IL IM IN IO IQ IR IS IT JE JM JO JP KE KG KH KI KM KN KP KR KW
    KY KZ LA LB LC LI LK LR LS LT LU LV LY MA MC MD ME MF MG MH MK ML MM MN MO
    MP MQ MR MS MT MU MV MW MX MY MZ NA NC NE NF NG NI NL NO NP NR NU NZ OM PA
    PE PF PG PH PK PL PM PN PR PS PT PW PY QA RE RO RS RU RW SA SB SC SD SE SG
    SH SI SJ SK SL SM SN SO SR SS ST SV SX SY SZ TC TD TF TG TH TJ TK TL TM TN
    TO TR TT TV TW TZ UA UG UM US UY UZ VA VC VE VG VI VN VU WF WS YE YT ZA ZM
    ZW
  `.trim().split(/\s+/));
  const bundle = window.CrisisContactsBundle;
  const vettedNumbers = Object.fromEntries(
    Object.entries(bundle?.contacts ?? {}).map(([location, entries]) =>
      [location, entries.map((entry) => entry.value)]),
  );

  const dialog = document.getElementById("crisis-resources");
  const picker = document.getElementById("crisis-country");
  const contacts = document.getElementById("crisis-contacts");
  const countryNow = document.getElementById("crisis-country-now");
  const fallback = document.getElementById("crisis-fallback");
  const localEmergency = document.getElementById("crisis-local-emergency");
  const regionalEmergency = document.getElementById("crisis-regional-emergency");
  const deploymentText = document.getElementById("crisis-deployment-text");
  const status = document.getElementById("crisis-country-status");
  const countrySettings = document.getElementById("crisis-country-settings");
  const offlineSettings = document.getElementById("crisis-offline-settings");
  const offlinePicker = document.getElementById("crisis-offline-country");
  const secondarySlot = document.getElementById("crisis-secondary-slot");
  const secondaryRenderers = new Set();
  const locationKey = "therapy.crisisPublicLocation";
  const covered = () => document.documentElement.classList.contains("therapy-covered");
  const restricted = () => covered() || Boolean(document.querySelector("[data-therapy-onboarding]:modal"));
  let offlineLocation;
  let restrictedOpen = false;
  let usingOffline = false;
  let hydration;
  let lifetime;

  function renderersAllowed() {
    return dialog?.open && !restrictedOpen && !restricted() && (!lifetime || lifetime.current());
  }

  function clearSecondary() {
    hydration?.abort();
    hydration = null;
    secondarySlot?.replaceChildren();
  }

  function registerSecondaryRenderer(fn) {
    secondaryRenderers.add(fn);
    return () => secondaryRenderers.delete(fn);
  }

  function hydrateSecondary() {
    clearSecondary();
    if (!secondarySlot || !renderersAllowed() || secondaryRenderers.size === 0) return;
    const operation = hydration = new AbortController();
    for (const render of secondaryRenderers) {
      void Promise.resolve().then(() => {
        if (!operation.signal.aborted) return render({ signal: operation.signal });
      }).then((node) => {
        if (node instanceof Node && hydration === operation && renderersAllowed()) {
          secondarySlot.append(node);
        }
      }).catch(() => {});
    }
  }

  let selected = "";
  let country;
  let displayedSnapshot;
  let acknowledged;
  let saveFailed = false;
  let statusMessage = "";
  let revision = 0;
  let latestRead = 0;
  let mutations = Promise.resolve();

  function publishCountry(value) {
    if (country === value) return;
    country = value;
    document.dispatchEvent(new Event("therapy:crisis-country"));
  }

  function announce(channel) {
    if (channel?.readyState === "open" && country !== undefined) {
      channel.send(JSON.stringify({ type: "crisis_country", country }));
    }
  }

  function fetchWithConfirmedCountry(path, options = {}) {
    const headers = new Headers(options.headers);
    headers.set("X-Therapy-Confirmed-Crisis-Country", country ?? "unknown");
    return fetch(path, { ...options, headers });
  }

  function showStatus(message = "") {
    statusMessage = message;
    const key = saveFailed ? "crisisSaveFailed" : message;
    status.textContent = key ? I18n.t(key) : "";
  }

  // Whose numbers these are, said before the numbers themselves.
  let namedLocation = null;
  function nameCountry(location = namedLocation) {
    namedLocation = location;
    if (!countryNow) return;
    let place = "";
    if (location && contacts.childElementCount) {
      try {
        place = location === "CA-NU" ? I18n.t("crisisNunavut")
          : new Intl.DisplayNames([I18n.locale()], { type: "region" }).of(location);
      } catch { place = location; }
    }
    countryNow.textContent = place ? I18n.t("crisisCountryNow", { country: place }) : "";
  }

  function setEmergencyGuidance(guidance) {
    if (localEmergency) localEmergency.hidden = Boolean(guidance);
    if (regionalEmergency) regionalEmergency.textContent = guidance || "";
  }

  function showPending() {
    picker.disabled = true;
    if (!usingOffline && (displayedSnapshot && snapshotLocation(displayedSnapshot)) !== country) {
      displayedSnapshot = undefined;
      contacts.replaceChildren();
      nameCountry(null);
      deploymentText.textContent = "";
      setEmergencyGuidance(null);
      fallback.hidden = false;
    }
    showStatus();
  }

  function isCurrentRevision(current) {
    return current === revision;
  }

  function mutate(update) {
    const current = ++revision;
    if (dialog?.open) showPending();
    const task = mutations.then(() => update(current));
    mutations = task.then(() => {}, () => {});
    return task;
  }

  function snapshotLocation(data) {
    return data.location === undefined ? data.country : data.location;
  }

  function normalizeDialNumber(value) {
    const dial = value.replace(/[\s-]/g, "");
    return /^[+*]?\d+$/.test(dial) ? dial : null;
  }

  function vettedDialNumber(vetted, value) {
    const dial = normalizeDialNumber(value);
    if (!dial) return null;
    return vetted?.map(normalizeDialNumber).find(number => number === dial) ?? null;
  }

  function hasSnapshot(data) {
    if (!Array.isArray(data?.contacts) || !Array.isArray(data?.countries)) return false;
    const isCountryCode = (code) => code !== "CA-NU" && locationCodes.has(code);
    const location = snapshotLocation(data);
    const vetted = vettedNumbers[location];
    const configured = data.editing === "environment-only";
    return (location === null || locationCodes.has(location))
      && (data.detected_country == null || isCountryCode(data.detected_country))
      && data.countries.every(isCountryCode)
      && data.contacts.every((item) => (
        typeof item?.label === "string" && typeof item.value === "string"
        && (!vetted || configured || vettedDialNumber(vetted, item.value))
      ))
      && (data.contacts.length > 0 || (typeof data.resources === "string" && data.resources.length > 0));
  }

  async function request(options) {
    const response = await fetch("/api/crisis-resources", options);
    const data = await response.json();
    if (!hasSnapshot(data)) {
      throw new Error("Crisis contacts unavailable");
    }
    return { data, ok: response.ok };
  }

  function renderCountryOptions(data, selection) {
    const names = typeof Intl.DisplayNames === "function"
      ? new Intl.DisplayNames([I18n.locale()], { type: "region" })
      : null;
    const name = (code) => names?.of(code) || code;
    const auto = I18n.t("crisisCountryAuto");
    const options = data.countries.map((code) => new Option(name(code), code));
    options.sort((a, b) => a.text.localeCompare(b.text, I18n.locale()));
    picker.replaceChildren(new Option(
      data.detected_country ? auto + " · " + name(data.detected_country) : auto, "",
    ), ...options);
    picker.value = selection;
  }

  function contactLabel(data, contact) {
    return data.translations?.[I18n.locale()]?.labels?.[contact.value] || contact.label;
  }

  // A row per contact: its name, then the number as the thing to press. The
  // separator stays in the text for anyone reading it aloud or copying it.
  function contactRow(label) {
    const item = document.createElement("li");
    const name = document.createElement("span");
    name.className = "crisis-contact-name";
    name.textContent = label;
    const separator = document.createElement("span");
    separator.className = "sr-only";
    separator.textContent = " · ";
    item.append(name, separator);
    return item;
  }

  function emergencyGuidance(data) {
    return data.translations?.[I18n.locale()]?.emergency_guidance ?? data.emergency_guidance;
  }

  function render(data) {
    if (restrictedOpen || restricted()) return;
    usingOffline = false;
    offlineSettings.hidden = true;
    countrySettings.hidden = false;
    if (status) status.hidden = false;
    for (const field of [picker, ...(picker.labels || [])]) field.hidden = false;
    selected = data.country_override || "";
    renderCountryOptions(data, selected);

    const location = snapshotLocation(data);
    const vetted = vettedNumbers[location];
    const configured = data.editing === "environment-only";
    const configuredDialable = configured && location !== "CA-NU" && Boolean(vetted);
    const generic = !vetted && !configured && (Boolean(data.directory) || data.contacts.length > 0);
    contacts.replaceChildren();
    for (const contact of generic ? [] : data.contacts) {
      const { value } = contact;
      const label = contactLabel(data, contact);
      const item = contactRow(label);
      const dial = vettedDialNumber(vetted, value) ?? (configuredDialable ? normalizeDialNumber(value) : null);
      if (dial) {
        const number = document.createElement("a");
        number.href = "tel:" + dial;
        number.textContent = value;
        // Its name stays the number; whom it calls is said with it, as its description.
        const name = item.querySelector(".crisis-contact-name");
        name.id = `crisis-contact-${contacts.children.length}`;
        number.setAttribute("aria-describedby", name.id);
        item.append(number);
      } else {
        const number = document.createElement("span");
        number.className = "crisis-contact-number";
        number.textContent = value;
        item.append(number);
      }
      contacts.append(item);
    }
    // A deployment's own contacts are whoever it chose, not this country's.
    nameCountry(configured ? null : location);
    setEmergencyGuidance(generic ? null : emergencyGuidance(data));
    fallback.hidden = !(generic || data.directory);
    deploymentText.textContent = contacts.childElementCount || !fallback.hidden ? "" : data.resources;
    displayedSnapshot = data;
    if (vetted) {
      try { localStorage.setItem(locationKey, location); } catch { /* Storage can be unavailable. */ }
    }
    publishCountry(location);
    picker.disabled = false;
    showStatus();
  }

  function suggestedLocation() {
    const zone = Intl.DateTimeFormat().resolvedOptions().timeZone;
    const inferred = bundle?.timezones[zone];
    if (inferred === "CA-NU") return inferred;
    try {
      const recent = localStorage.getItem(locationKey);
      if (Object.hasOwn(vettedNumbers, recent)) return recent;
    } catch { /* Storage can be unavailable. */ }
    return Object.hasOwn(vettedNumbers, country) ? country : inferred;
  }

  function renderOffline() {
    if (!dialog || !offlinePicker) return;
    usingOffline = true;
    countrySettings.hidden = true;
    offlineSettings.hidden = !bundle;
    displayedSnapshot = undefined;
    contacts.replaceChildren();
    deploymentText.textContent = "";
    const location = offlineLocation ?? suggestedLocation();
    const language = I18n.locale();
    const names = typeof Intl.DisplayNames === "function"
      ? new Intl.DisplayNames([language], { type: "region" })
      : null;
    const locations = Object.keys(vettedNumbers).map((code) => new Option(
      code === "CA-NU" ? I18n.t("crisisNunavut") : names?.of(code) || code, code,
    ));
    locations.sort((a, b) => a.text.localeCompare(b.text, language));
    offlinePicker.replaceChildren(new Option(I18n.t("crisisCountryChoose"), ""), ...locations);
    offlinePicker.value = location || "";
    for (const entry of bundle?.contacts[location] ?? []) {
      const label = language === "en" ? entry.label : entry["label_" + language];
      const item = contactRow(label || entry.label);
      const link = document.createElement("a");
      link.href = "tel:" + normalizeDialNumber(entry.value);
      link.textContent = entry.value;
      item.append(link);
      contacts.append(item);
    }
    nameCountry(location);
    setEmergencyGuidance(location === "CA-NU" ? bundle.nunavutGuidance[language] : null);
    fallback.hidden = contacts.childElementCount > 0 && location !== "CA-NU";
  }

  offlinePicker?.addEventListener("change", () => {
    offlineLocation = offlinePicker.value;
    renderOffline();
  });

  document.addEventListener("therapy:covered", () => {
    revision++;
    clearSecondary();
    if (dialog?.open) {
      restrictedOpen = true;
      renderOffline();
      showStatus();
    }
  });
  dialog?.addEventListener("close", () => {
    if (dialog.open) return;
    revision++;
    lifetime?.observer?.disconnect();
    lifetime = undefined;
    clearSecondary();
    restrictedOpen = false;
  });

  document.addEventListener("therapy:ui-language", () => {
    if (!dialog?.open) return;
    if (usingOffline) {
      renderOffline();
      return;
    }
    if (countrySettings?.hidden || restricted()) return;
    const data = displayedSnapshot;
    if (data) {
      renderCountryOptions(data, picker.value);
      Array.from(contacts.children).forEach((item, index) => {
        item.firstChild.textContent = contactLabel(data, data.contacts[index]);
      });
      nameCountry();
      if (regionalEmergency?.textContent) setEmergencyGuidance(emergencyGuidance(data));
    }
    showStatus(statusMessage);
  });

  function publishDetectedCountry(value) {
    if (acknowledged && snapshotLocation(acknowledged) !== value) {
      acknowledged = undefined;
    }
    publishCountry(value);
  }

  async function refresh(isRelevant = () => true) {
    if (!renderersAllowed()) {
      if (dialog?.open) renderOffline();
      return;
    }
    const current = revision;
    const read = ++latestRead;
    const isCurrent = () => isCurrentRevision(current) && read === latestRead && isRelevant() && renderersAllowed();
    if (!isCurrent()) return;
    showPending();
    try {
      await mutations;
      if (!isCurrent()) return;
      const { data } = await request();
      if (!isCurrent()) return;
      acknowledged = data;
      for (const field of [picker, ...(picker.labels || [])]) field.hidden = false;
      render(data);
    } catch {
      if (!isCurrent()) return;
      if (acknowledged) render(acknowledged);
      else renderOffline();
      showStatus("crisisLoadFailed");
    }
  }

  function setCountry(value) {
    revision++;
    if (dialog?.open) void refresh();
    else publishDetectedCountry(value);
  }

  function reportTimezone(send) {
    return mutate(async (current) => {
      let snapshot;
      try {
        const response = await send();
        const data = await response.clone?.().json().catch(() => null);
        if (hasSnapshot(data?.crisis)) {
          snapshot = acknowledged = data.crisis;
          if (isCurrentRevision(current)) {
            latestRead++;
            render(snapshot);
          }
        }
        return response;
      } finally {
        if (!snapshot && isCurrentRevision(current)) {
          if (acknowledged) render(acknowledged);
          if (dialog?.open) void refresh();
        }
      }
    });
  }

  function open({ inline = false } = {}) {
    if (!dialog || dialog.open) return;
    if (!window.TherapyMore?.openedFromMore?.() && typeof dialog.querySelectorAll === "function") {
      for (const stale of dialog.querySelectorAll("[data-more-back]")) stale.remove();
    }
    restrictedOpen = inline || restricted();
    if (status) status.hidden = restrictedOpen;
    if (!restrictedOpen && acknowledged && snapshotLocation(acknowledged) === country) render(acknowledged);
    else renderOffline();
    dialog.showModal();
    lifetime?.observer?.disconnect();
    let ended = false;
    const observer = typeof MutationObserver === "function" ? new MutationObserver(() => { ended = true; }) : null;
    observer?.observe(dialog, { attributes: true, attributeFilter: ["open"] });
    lifetime = { observer, current() {
      if (observer?.takeRecords().length) ended = true;
      return !ended;
    } };
    if (!restrictedOpen) {
      hydrateSecondary();
      return refresh();
    }
  }

  picker?.addEventListener("change", () => {
    if (!renderersAllowed()) return;
    const selection = picker.value || null;
    void mutate(async (current) => {
      try {
        const { data, ok } = await request({
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ country: selection }),
        });
        acknowledged = data;
        saveFailed = !ok;
        showStatus();
        if (!isCurrentRevision(current)) return;
        render(data);
      } catch {
        saveFailed = true;
        showStatus();
        if (!isCurrentRevision(current)) return;
        if (acknowledged) render(acknowledged);
        else picker.value = selected;
        picker.disabled = false;
      }
    });
  });

  window.CrisisResources = Object.freeze({
    open, announce, setCountry, reportTimezone, fetchWithConfirmedCountry, registerSecondaryRenderer,
  });
  if (dialog?.open) {
    restrictedOpen = true;
    if (status) status.hidden = true;
    renderOffline();
  }
})();
