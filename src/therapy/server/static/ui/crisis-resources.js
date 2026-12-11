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
  const vettedNumbers = {
    "AR": ["0800-999-0091", "911"],
    "AU": ["13 11 14", "000"],
    "BR": ["188", "192"],
    "CA": ["988", "911"],
    "CA-NU": ["988"],
    "CL": ["*4141", "131"],
    "CO": ["106", "123"],
    "DE": ["116 123", "112"],
    "ES": ["024", "112"],
    "FR": ["3114", "112"],
    "GB": ["116 123", "999"],
    "IE": ["116 123", "112"],
    "IN": ["14416", "112"],
    "IT": ["02 2327 2327", "112"],
    "JP": ["0120-061-338", "119"],
    "MX": ["800-911-2000", "911"],
    "NL": ["113", "112"],
    "NZ": ["0508 828 865", "1737", "111"],
    "PE": ["113", "106", "116"],
    "PT": ["1411", "112"],
    "US": ["988", "911"],
    "UY": ["0800 0767", "*0767", "911"]
  };

  const dialog = document.getElementById("crisis-resources");
  const picker = document.getElementById("crisis-country");
  const contacts = document.getElementById("crisis-contacts");
  const fallback = document.getElementById("crisis-fallback");
  const localEmergency = document.getElementById("crisis-local-emergency");
  const regionalEmergency = document.getElementById("crisis-regional-emergency");
  const deploymentText = document.getElementById("crisis-deployment-text");
  const status = document.getElementById("crisis-country-status");
  const countrySettings = document.getElementById("crisis-country-settings");
  let selected = "";
  let country;
  let displayedCountry;
  let acknowledged;
  let saveFailed = false;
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
    const key = saveFailed ? "crisisSaveFailed" : message;
    status.textContent = key ? I18n.t(key) : "";
  }

  function setEmergencyGuidance(guidance) {
    if (localEmergency) localEmergency.hidden = Boolean(guidance);
    if (regionalEmergency) regionalEmergency.textContent = guidance || "";
  }

  function showPending() {
    picker.disabled = true;
    if (displayedCountry !== country) {
      contacts.replaceChildren();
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

  function render(data) {
    if (document.documentElement?.classList.contains("therapy-covered")) return;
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
    selected = data.country_override || "";
    picker.value = selected;

    const location = snapshotLocation(data);
    const vetted = vettedNumbers[location];
    const configured = data.editing === "environment-only";
    const configuredDialable = configured && location !== "CA-NU" && Boolean(vetted);
    const generic = !vetted && !configured && (Boolean(data.directory) || data.contacts.length > 0);
    contacts.replaceChildren();
    for (const { label, value } of generic ? [] : data.contacts) {
      const item = document.createElement("li");
      item.textContent = label + " · ";
      const dial = vettedDialNumber(vetted, value) ?? (configuredDialable ? normalizeDialNumber(value) : null);
      if (dial) {
        const number = document.createElement("a");
        number.href = "tel:" + dial;
        number.textContent = value;
        item.append(number);
      } else {
        item.append(value);
      }
      contacts.append(item);
    }
    setEmergencyGuidance(generic ? null : data.emergency_guidance);
    fallback.hidden = !(generic || data.directory);
    deploymentText.textContent = contacts.childElementCount || !fallback.hidden ? "" : data.resources;
    displayedCountry = location;
    publishCountry(displayedCountry);
    picker.disabled = false;
    showStatus();
  }

  function publishDetectedCountry(value) {
    if (acknowledged && snapshotLocation(acknowledged) !== value) {
      acknowledged = undefined;
    }
    publishCountry(value);
  }

  async function refresh(isRelevant = () => true) {
    const current = revision;
    const read = ++latestRead;
    const isCurrent = () => isCurrentRevision(current) && read === latestRead && isRelevant();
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
      // With no countries to offer, the picker would only sit there disabled.
      else for (const field of [picker, ...(picker.labels || [])]) field.hidden = true;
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

  async function open() {
    if (!dialog || dialog.open) return;
    if (countrySettings) countrySettings.hidden = false;
    for (const element of [picker, status, ...(picker.labels || [])]) element.hidden = false;
    dialog.showModal();
    let closed = false;
    const lifetime = typeof MutationObserver === "function"
      ? new MutationObserver(() => { closed = true; })
      : null;
    lifetime?.observe(dialog, { attributes: true, attributeFilter: ["open"] });
    try {
      await refresh(() => dialog.open && !closed && !lifetime?.takeRecords().length);
    } finally {
      lifetime?.disconnect();
    }
  }

  picker?.addEventListener("change", () => {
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
    open, announce, setCountry, reportTimezone, fetchWithConfirmedCountry,
  });
})();
