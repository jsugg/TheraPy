(() => {
  "use strict";

  // One recency rule for every dated list in the app. The sessions slide-over
  // and the memory claim list group identically because they share this, not
  // because two copies happen to agree today.
  //
  // Everything here is evaluated in the *stored* timezone, not the
  // browser's. They agree while the zone is auto-detected; they diverge the
  // moment the owner sets one by hand, and then "Today" has to mean today
  // where their check-ins are scheduled, not where the laptop happens to be.
  let timezone = "";

  window.DateGroups = Object.freeze({
    group, dayDifference, whenInWords, formatEntryTime, setTimezone, timezone: () => timezone,
  });

  function setTimezone(zone) {
    const next = String(zone || "");
    if (next === timezone) return;
    // Verified before it is adopted: an unusable zone here would throw inside
    // every list render, so a bad value must fall back to local time rather
    // than take the history browser down with it.
    if (next && !usable(next)) {
      console.warn("[unusable timezone; grouping stays local]", next);
      return;
    }
    timezone = next;
    document.dispatchEvent(new Event("therapy:timezone"));
  }

  function usable(zone) {
    try {
      new Intl.DateTimeFormat("en-CA", { timeZone: zone }).format(new Date());
      return true;
    } catch {
      return false;
    }
  }

  //: Returns an I18n key, not a label — callers translate.
  function group(value) {
    const date = new Date(value);
    const days = Number.isFinite(date.getTime()) ? dayDifference(date) : 8;
    if (days === 0) return "today";
    if (days === 1) return "yesterday";
    if (days < 7) return "thisWeek";
    return "earlier";
  }

  // Calendar days apart, not elapsed hours: 23:50 yesterday is "yesterday".
  function dayDifference(date) {
    const start = civilDay(date);
    const today = civilDay(new Date());
    if (start === null || today === null) return 8;
    return Math.max(0, Math.round((today - start) / 86400000));
  }

  // The calendar date *in the stored zone*, as a UTC-midnight timestamp so two
  // of them subtract to whole days. `en-CA` because it formats as YYYY-MM-DD,
  // which is the one thing every engine agrees on.
  function civilDay(date) {
    if (!Number.isFinite(date.getTime())) return null;
    if (!timezone) {
      return Date.UTC(date.getFullYear(), date.getMonth(), date.getDate());
    }
    const [year, month, day] = new Intl.DateTimeFormat("en-CA", {
      timeZone: timezone, year: "numeric", month: "2-digit", day: "2-digit",
    }).format(date).split("-").map(Number);
    return Date.UTC(year, month - 1, day);
  }

  // A deliberately vague "when" for the next scheduled contact: weekday plus
  // part-of-day in the *stored* zone, returned as i18n keys the caller composes
  // into a hedged phrase. The scheduler is probabilistic, so a precise clock
  // time would be a lie — "Probably Thursday evening" is the honest amount.
  function whenInWords(value) {
    const date = new Date(value);
    const day = civilDay(date);
    if (day === null) return null;
    const weekdays = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"];
    const weekday = weekdays[(new Date(day).getUTCDay() + 6) % 7];
    return { weekday, daypart: daypart(date) };
  }

  function daypart(date) {
    const hour = zonedHour(date);
    if (hour < 5) return "daypartNight";
    if (hour < 12) return "daypartMorning";
    if (hour < 17) return "daypartAfternoon";
    if (hour < 21) return "daypartEvening";
    return "daypartNight";
  }

  // The hour in the stored zone, robustly: `formatToParts` avoids parsing a
  // locale-formatted string, and `% 24` folds the "24" some engines emit at
  // midnight back to 0.
  function zonedHour(date) {
    const parts = new Intl.DateTimeFormat("en-GB", {
      timeZone: timezone || undefined, hour: "2-digit", hour12: false,
    }).formatToParts(date);
    const hour = parts.find((part) => part.type === "hour");
    return hour ? Number(hour.value) % 24 : 0;
  }

  // Compact localized day/time for one past check-in entry in the stored zone:
  // Today/Yesterday rows carry the clock time ("10:00 AM"); older rows carry
  // short weekday + day + clock time ("Sat, Dec 26 · 10:00 AM" / "sáb, 26 dic · 10:00").
  function formatEntryTime(value, locale = "en") {
    const date = new Date(value);
    if (!Number.isFinite(date.getTime())) return "";
    const lang = locale === "pt" ? "pt-BR" : (locale === "es" ? "es" : "en");
    const zone = timezone || undefined;
    const days = dayDifference(date);
    try {
      const time = new Intl.DateTimeFormat(lang, {
        timeZone: zone, hour: "numeric", minute: "2-digit",
      }).format(date);
      if (days <= 1) return time;
      const dayPart = new Intl.DateTimeFormat(lang, {
        timeZone: zone, weekday: "short", month: "short", day: "numeric",
      }).format(date);
      return `${dayPart} · ${time}`;
    } catch {
      return "";
    }
  }
})();
