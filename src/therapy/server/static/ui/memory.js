(() => {
  "use strict";

  const tabs = [];
  const panels = [];

  let view = null;
  let translationToken = 0;
  const controls = document.createElement("div");
  const toggle = document.createElement("button");
  const status = document.createElement("span");
  const stop = document.createElement("button");

  window.MemorySurface = Object.freeze({
    init, select, setClaims, statement, invalidateTranslations, clearTranslations,
    bindPushSettings, bindCheckIns, digestText,
    decorate, appendQuote, counts, approve, accountHeaders, defer, current,
    renderReflectionControls, formatReflectionStatus,
  });

  I18n.extend({
    en: {
      outreachLoading: "Loading…", outreachLoadFailed: "Couldn’t load",
      observationCount_one: "{count} observation", observationCount_other: "{count} observations",
      connectionCount_one: "{count} connection", connectionCount_other: "{count} connections",
      confirmedCount_one: "{count} confirmed", confirmedCount_other: "{count} confirmed",
      memoryFiltered: "Filtered", missingEndpoint: "Outside this list",
      memoryQuote: "Source excerpt", quote_en: "English", quote_es: "Spanish", quote_pt: "Portuguese",
      quote_unknown: "Language unknown", translatedLabel: "AI translation",
      originalToSave: "Check the original statement", originalNotice: "Confirm only if you agree with this wording.",
      translateOnce: "Just this time", translateVisits: "Translate each time I open Memories",
      visitsNotice: "For this account and language on this device. Only new translations may use credits.",
      stopVisits: "Turn off automatic translation", preferenceFailed: "Couldn’t update the translation preference.",
      duplicateClaim: "A memory with this wording already exists. Change the wording to save your edit.",
      cleanupTitle: "Remove references to “{value}”?",
      cleanupDetails: "Explanations to remove ({explanations}) · Saved copies to update ({copies}). This cannot be undone.",
      cleanupSchedules: "Removing the topic will pause scheduled check-ins ({schedules}).",
      memoryChanged: "This memory changed. Updating to the latest version.",
      memoryEndpointUnavailable: "This connection can’t be saved because a linked memory was declined or removed.",
      pushSettings: "Settings", pushSetupFailed: "Couldn’t turn on notifications. Please try again.",
      pushPermissionGranted: "Your browser allows notifications. Turn them on here to finish setup.",
      pushPreparing: "Preparing", pushPreparingDetail: "Getting this device ready for notifications…",
      pushDeviceUnavailable: "This device isn’t ready for notifications. Check again to retry setup.",
      pushServerUnavailable: "Push notifications are unavailable on this server. You’ll see check-ins when you open the app.",
      pushSendTest: "Send test notification",
      pushSendingTest: "Sending test…",
      pushTestSent: "Test sent. Tap the notification to confirm it arrived. If nothing appeared, check your device's notification settings for this app.",
      pushTestConfirmed: "Confirmed. Notifications are working on this device.",
      pushTestOsBlocked: "Your device blocked the test notification. Allow notifications for this app in App info or browser settings, then turn push on again.",
      pushTestExpired: "This browser's notification registration had expired. Turn push on again to refresh it.",
      pushTestFailed: "Couldn't send a test notification right now. Please try again.",
      translateMemories: "Translate memories", memoryOriginals: "Show originals",
      translationCount_one: "Translate {count} item?", translationCount_other: "Translate {count} items?",
      translateNotice: "English translations are saved to your account. Only new or changed text from these memories and connections goes to your AI provider and may use credits. Originals stay unchanged.",
      translatingMemories: "Translating…", translatedMemories: "AI translation · Check the original before saving.",
      protectedMemories: "Protected items stay in their original language.",
      translationFailed: "Couldn’t translate. The originals are still here.",
      checkInWaiting: "Just checking in — how are you doing today?",
      checkInWaitingAbout: "Just checking in to see how you are. Want to talk about {topic}?",
      greetingWaiting: "One observation is waiting for your take: {statement}",
      digestWaiting: "Your written digest is ready, further down this page.",
      waitedNoDevice: "No device has notifications on, so this waited for you here.",
      waitedNotSent: "No notification was sent for this one. It waited for you here.",
      waitedNoDeviceMany: "No device has notifications on, so these waited for you here.",
      waitedNotSentMany: "No notification was sent for these. They waited for you here.",
      showMoreWaiting_one: "Show {count} more message", showMoreWaiting_other: "Show {count} more messages",
      showMoreReflections_one: "Show {count} more reflection", showMoreReflections_other: "Show {count} more reflections",
      checkInSeen: "Seen in the app",
      checkInsKept_one: "{count} message stayed in the app and was not sent to any device.",
      checkInsKept_other: "{count} messages stayed in the app and were not sent to any device.",
      digestHeading: "Reflection digest", digestReading: "Suggested reading",
      reflectionNotNow: "Not now",
      reflectionMakesSense: "Yeah, makes sense",
      reflectionDiscuss: "Not sure, let's talk about it",
      reflectionNeverRaise: "Never bring this up again",
      neverRaiseTitle: "Never bring this up again?",
      neverRaiseDesc: "This goes on your list of topics the companion never raises first. You can still bring it up yourself, and you can take it off the list in Limits any time.",
      neverRaiseConfirm: "Never bring this up",
      reflectionSnoozedToast: "Okay. It'll be under Reflections whenever you want it.",
      reflectionConfirmedToast: "Good to know. I'll keep it in mind.",
      reflectionSeeHowNoted: "See how I noted it",
      reflectionSnoozedUntil: "Snoozed until {date}",
      reflectionOffered_today: "Offered today",
      reflectionOffered_yesterday: "Offered yesterday",
      reflectionOffered_thisWeek: "Offered this week",
      reflectionOffered_earlier: "Offered earlier",
      reflectionOffered: "Offered",
      mutedThemeEntry: "Never raise first: {quotes}",
      mutedThemesHeading: "Muted reflection topics",
    },
    pt: {
      outreachLoading: "Carregando…", outreachLoadFailed: "Não foi possível carregar",
      observationCount_one: "{count} observação", observationCount_other: "{count} observações",
      connectionCount_one: "{count} conexão", connectionCount_other: "{count} conexões",
      confirmedCount_one: "{count} confirmação", confirmedCount_other: "{count} confirmações",
      memoryFiltered: "Filtro aplicado", missingEndpoint: "Fora desta lista",
      memoryQuote: "Trecho da fonte", quote_en: "inglês", quote_es: "espanhol", quote_pt: "português",
      quote_unknown: "Idioma desconhecido", translatedLabel: "Tradução por IA",
      originalToSave: "Confira o texto original", originalNotice: "Confirme apenas se concordar com este texto.",
      translateOnce: "Só desta vez", translateVisits: "Traduzir sempre que eu abrir Memórias",
      visitsNotice: "Para esta conta e idioma neste dispositivo. Só novas traduções podem consumir créditos.",
      stopVisits: "Desativar tradução automática", preferenceFailed: "Não foi possível mudar a preferência de tradução.",
      duplicateClaim: "Já existe uma memória com esse texto. Altere o texto para salvar.",
      cleanupTitle: "Remover referências a “{value}”?",
      cleanupDetails: "Explicações a remover ({explanations}) · Cópias salvas a atualizar ({copies}). Essa ação não pode ser desfeita.",
      cleanupSchedules: "A remoção do tema vai pausar os agendamentos ({schedules}).",
      memoryChanged: "Esta memória mudou. Atualizando para a versão atual.",
      memoryEndpointUnavailable: "Esta conexão não pode ser salva porque uma memória ligada foi recusada ou removida.",
      pushSettings: "Ajustes", pushSetupFailed: "Não foi possível ativar as notificações. Tente de novo.",
      pushPermissionGranted: "O navegador permite notificações. Ative-as aqui para concluir a configuração.",
      pushPreparing: "Preparando", pushPreparingDetail: "Preparando este dispositivo para receber notificações…",
      pushDeviceUnavailable: "Este dispositivo ainda não está pronto para receber notificações. Toque em Verificar de novo.",
      pushServerUnavailable: "As notificações estão indisponíveis neste servidor. Você verá os check-ins ao abrir o app.",
      pushSendTest: "Enviar notificação de teste",
      pushSendingTest: "Enviando teste…",
      pushTestSent: "Teste enviado. Toque na notificação para confirmar. Se nada aparecer, confira as configurações de notificação do app no dispositivo.",
      pushTestConfirmed: "Confirmado. As notificações estão funcionando neste dispositivo.",
      pushTestOsBlocked: "Seu dispositivo bloqueou a notificação de teste. Permita notificações para este app nas informações do app ou do navegador e ative novamente.",
      pushTestExpired: "O registro de notificações deste navegador expirou. Ative as notificações novamente para renovar.",
      pushTestFailed: "Não foi possível enviar a notificação de teste agora. Tente de novo.",
      translateMemories: "Traduzir memórias", memoryOriginals: "Ver originais",
      translationCount_one: "Traduzir {count} item?", translationCount_other: "Traduzir {count} itens?",
      translateNotice: "As traduções para o português ficam salvas na sua conta. Seu provedor de IA só recebe textos novos ou alterados destas memórias e relações, o que pode consumir créditos. Os originais não mudam.",
      translatingMemories: "Traduzindo…", translatedMemories: "Tradução por IA · Confira o original antes de salvar.",
      protectedMemories: "Os itens protegidos ficam no idioma original.",
      translationFailed: "Não foi possível traduzir. Os originais continuam aqui.",
      checkInWaiting: "Passei para saber de você. Como você está hoje?",
      checkInWaitingAbout: "Passando para saber como você está. Quer falar sobre {topic}?",
      greetingWaiting: "Uma observação espera a sua opinião: {statement}",
      digestWaiting: "Seu resumo escrito está pronto, mais abaixo nesta página.",
      waitedNoDevice: "Nenhum aparelho está com as notificações ativadas, então esta mensagem esperou por você aqui.",
      waitedNotSent: "Nenhuma notificação foi enviada desta vez. A mensagem esperou por você aqui.",
      waitedNoDeviceMany: "Nenhum aparelho está com as notificações ativadas, então estas mensagens esperaram por você aqui.",
      waitedNotSentMany: "Nenhuma notificação foi enviada para estas mensagens. Elas esperaram por você aqui.",
      showMoreWaiting_one: "Mostrar mais {count} mensagem", showMoreWaiting_other: "Mostrar mais {count} mensagens",
      showMoreReflections_one: "Mostrar mais {count} reflexão", showMoreReflections_other: "Mostrar mais {count} reflexões",
      checkInSeen: "Visto no app",
      checkInsKept_one: "{count} mensagem ficou só no app e não foi enviada a nenhum aparelho.",
      checkInsKept_other: "{count} mensagens ficaram só no app e não foram enviadas a nenhum aparelho.",
      digestHeading: "Resumo das reflexões", digestReading: "Sugestões de leitura",
      reflectionNotNow: "Agora não",
      reflectionMakesSense: "Sim, faz sentido",
      reflectionDiscuss: "Não tenho certeza, vamos conversar",
      reflectionNeverRaise: "Nunca mais toque nesse assunto",
      neverRaiseTitle: "Nunca mais tocar nesse assunto?",
      neverRaiseDesc: "Este tema entra na sua lista de tópicos que sua companhia nunca puxa primeiro. Você ainda pode trazê-lo quando quiser e remover da lista em Limites a qualquer momento.",
      neverRaiseConfirm: "Nunca mais tocar nisso",
      reflectionSnoozedToast: "Tudo bem. Vai ficar em Reflexões quando você quiser.",
      reflectionConfirmedToast: "Bom saber. Vou manter isso em mente.",
      reflectionSeeHowNoted: "Ver como anotei",
      reflectionSnoozedUntil: "Adiada até {date}",
      reflectionOffered_today: "Mostrada hoje",
      reflectionOffered_yesterday: "Mostrada ontem",
      reflectionOffered_thisWeek: "Mostrada esta semana",
      reflectionOffered_earlier: "Mostrada há algum tempo",
      reflectionOffered: "Mostrada",
      mutedThemeEntry: "Nunca puxar primeiro: {quotes}",
      mutedThemesHeading: "Temas silenciados",
    },
    es: {
      outreachLoading: "Cargando…", outreachLoadFailed: "No se pudo cargar",
      observationCount_one: "{count} observación", observationCount_other: "{count} observaciones",
      connectionCount_one: "{count} conexión", connectionCount_other: "{count} conexiones",
      confirmedCount_one: "{count} confirmación", confirmedCount_other: "{count} confirmaciones",
      memoryFiltered: "Filtro aplicado", missingEndpoint: "Fuera de esta lista",
      memoryQuote: "Fragmento de la fuente", quote_en: "inglés", quote_es: "español", quote_pt: "portugués",
      quote_unknown: "Idioma desconocido", translatedLabel: "Traducción por IA",
      originalToSave: "Comprueba el texto original", originalNotice: "Confirma solo si estás de acuerdo con este texto.",
      translateOnce: "Solo esta vez", translateVisits: "Traducir cada vez que abra Recuerdos",
      visitsNotice: "Para esta cuenta e idioma en este dispositivo. Solo las traducciones nuevas pueden consumir créditos.",
      stopVisits: "Desactivar traducción automática", preferenceFailed: "No se pudo cambiar la preferencia de traducción.",
      duplicateClaim: "Ya existe un recuerdo con ese texto. Cambia el texto para guardar.",
      cleanupTitle: "¿Eliminar referencias a «{value}»?",
      cleanupDetails: "Explicaciones para eliminar ({explanations}) · Copias guardadas para actualizar ({copies}). Esta acción no se puede deshacer.",
      cleanupSchedules: "Al eliminar el tema, se pausarán los avisos programados ({schedules}).",
      memoryChanged: "Este recuerdo cambió. Actualizando a la versión actual.",
      memoryEndpointUnavailable: "Esta conexión no se puede guardar porque un recuerdo vinculado fue rechazado o eliminado.",
      pushSettings: "Ajustes", pushSetupFailed: "No se pudieron activar las notificaciones. Inténtalo de nuevo.",
      pushPermissionGranted: "Tu navegador permite las notificaciones. Actívalas aquí para terminar la configuración.",
      pushPreparing: "Preparando", pushPreparingDetail: "Preparando este dispositivo para recibir notificaciones…",
      pushDeviceUnavailable: "Este dispositivo aún no está listo para recibir notificaciones. Presiona Comprobar de nuevo.",
      pushServerUnavailable: "Las notificaciones no están disponibles en este servidor. Verás los mensajes de seguimiento al abrir la app.",
      pushSendTest: "Enviar notificación de prueba",
      pushSendingTest: "Enviando prueba…",
      pushTestSent: "Prueba enviada. Toca la notificación para confirmar. Si no apareció nada, revisa los ajustes de notificaciones de la app en tu dispositivo.",
      pushTestConfirmed: "Confirmado. Las notificaciones funcionan en este dispositivo.",
      pushTestOsBlocked: "Tu dispositivo bloqueó la notificación de prueba. Permite las notificaciones en la información de la app o del navegador y vuelve a activarlas.",
      pushTestExpired: "El registro de notificaciones de este navegador expiró. Activa las notificaciones de nuevo para renovarlo.",
      pushTestFailed: "No se pudo enviar la notificación de prueba ahora. Inténtalo de nuevo.",
      translateMemories: "Traducir recuerdos", memoryOriginals: "Ver originales",
      translationCount_one: "¿Traducir {count} elemento?", translationCount_other: "¿Traducir {count} elementos?",
      translateNotice: "Las traducciones al español se guardan en tu cuenta. Tu proveedor de IA solo recibe textos nuevos o modificados de estos recuerdos y relaciones, lo que puede consumir créditos. Los originales no cambian.",
      translatingMemories: "Traduciendo…", translatedMemories: "Traducción por IA · Comprueba el original antes de guardar.",
      protectedMemories: "Los elementos protegidos se muestran en el idioma original.",
      translationFailed: "No se pudo traducir. Aún puedes ver los originales.",
      checkInWaiting: "Paso a saludarte. ¿Cómo estás hoy?",
      checkInWaitingAbout: "Paso a ver cómo estás. ¿Quieres hablar sobre {topic}?",
      greetingWaiting: "Una observación espera tu opinión: {statement}",
      digestWaiting: "Tu resumen escrito está listo, más abajo en esta página.",
      waitedNoDevice: "Ningún dispositivo tiene activadas las notificaciones, así que este mensaje te esperó aquí.",
      waitedNotSent: "Esta vez no se envió ninguna notificación. El mensaje te esperó aquí.",
      waitedNoDeviceMany: "Ningún dispositivo tiene activadas las notificaciones, así que estos mensajes te esperaron aquí.",
      waitedNotSentMany: "No se envió ninguna notificación para estos mensajes. Te esperaron aquí.",
      showMoreWaiting_one: "Mostrar {count} mensaje más", showMoreWaiting_other: "Mostrar {count} mensajes más",
      showMoreReflections_one: "Mostrar {count} reflexión más", showMoreReflections_other: "Mostrar {count} reflexiones más",
      checkInSeen: "Visto en la app",
      checkInsKept_one: "{count} mensaje se quedó en la app y no se envió a ningún dispositivo.",
      checkInsKept_other: "{count} mensajes se quedaron en la app y no se enviaron a ningún dispositivo.",
      digestHeading: "Resumen de reflexiones", digestReading: "Lecturas sugeridas",
      reflectionNotNow: "Ahora no",
      reflectionMakesSense: "Sí, tiene sentido",
      reflectionDiscuss: "No estoy seguro, hablemos de esto",
      reflectionNeverRaise: "No vuelvas a sacar este tema",
      neverRaiseTitle: "¿No volver a sacar este tema?",
      neverRaiseDesc: "Este tema se agrega a tu lista de temas que tu compañía nunca saca primero. Aún puedes mencionarlo tú y quitarlo de Límites en cualquier momento.",
      neverRaiseConfirm: "No volver a sacarlo",
      reflectionSnoozedToast: "De acuerdo. Quedará en Reflexiones cuando quieras verlo.",
      reflectionConfirmedToast: "Gracias por decírmelo. Lo tendré en cuenta.",
      reflectionSeeHowNoted: "Ver cómo lo anoté",
      reflectionSnoozedUntil: "Pospuesta hasta {date}",
      reflectionOffered_today: "Mostrada hoy",
      reflectionOffered_yesterday: "Mostrada ayer",
      reflectionOffered_thisWeek: "Mostrada esta semana",
      reflectionOffered_earlier: "Mostrada hace un tiempo",
      reflectionOffered: "Mostrada",
      mutedThemeEntry: "No sacar primero: {quotes}",
      mutedThemesHeading: "Temas silenciados",
    },
  });

  function accountHeaders() {
    const id = window.TherapyAccountGate?.accountId;
    return id ? { "X-Therapy-Account": id } : {};
  }

  function counts(payload, filtered) {
    const confirmed = [...payload.nodes, ...payload.edges].filter(item => item.status === "confirmed");
    const label = (key, count) => count ? I18n.plural(key, count) : I18n.t(key + "_other", { count });
    return [filtered && I18n.t("memoryFiltered"), label("observationCount", payload.nodes.length),
      label("connectionCount", payload.edges.length), label("confirmedCount", confirmed.length)]
      .filter(Boolean).join(" · ");
  }

  function appendQuote(root, entry) {
    const language = String(entry.language || "").toLowerCase().split(/[-_]/)[0];
    const known = ["en", "es", "pt"].includes(language);
    const label = document.createElement("span");
    label.dataset.i18n = known ? "quote_" + language : "quote_unknown";
    label.textContent = I18n.t(label.dataset.i18n);
    root.append(" · ", label);
    if (entry.observed_at && Number.isFinite(Date.parse(entry.observed_at))) {
      const date = document.createElement("time");
      date.dateTime = entry.observed_at;
      date.textContent = new Date(date.dateTime).toLocaleDateString(I18n.locale());
      root.append(" · ", date);
    }
    const quote = document.createElement("span");
    quote.lang = known ? language : "und";
    quote.textContent = "“" + (entry.quote_text ?? entry.text) + "”";
    root.append(" — ", quote);
  }

  function decorate(item, claim) {
    item.querySelector(".claim-translation, .claim-evidence")?.remove();
    const translated = view?.show && view.translations.has(claim);
    const excerpt = view?.failed && view.eligible.has(claim)
      && claim.quotes?.find(q => q.text && (!q.source_state || q.source_state === "active"));
    if (!translated && !excerpt) return;
    const label = document.createElement(translated ? "small" : "blockquote");
    label.className = translated ? "claim-translation" : "claim-evidence";
    label.textContent = I18n.t(translated ? "translatedLabel" : "memoryQuote");
    if (!translated) appendQuote(label, excerpt);
    item.querySelector(".meta").after(label);
  }

  function current(kind, claim) {
    return view?.claims.get(kind + ":" + claim.id) === claim;
  }

  async function approve(claim) {
    const active = view;
    if (!active) return false;
    if (!active.failed && !active.show) return true;
    const token = translationToken;
    const translated = active.show && active.translations.get(claim);
    const subtitle = translated
      ? [claim.statement, "", I18n.t("translatedLabel"), translated].join("\n")
      : claim.statement;
    const choice = await Sheet.open({
      title: I18n.t("originalToSave"), subtitle,
      options: [{ id: "confirm", label: I18n.t("confirm"), description: I18n.t("originalNotice") }],
      cancelLabel: I18n.t("cancel"),
    });
    return active === view && token === translationToken && choice === "confirm";
  }

  function defer(options) {
    function listen(method) {
      window[method]("pagehide", cancel);
      document[method]("therapy:account-changed", cancel);
      document[method]("therapy:ui-language", cancel);
    }
    function undo() {
      listen("removeEventListener");
      options.onUndo?.();
    }
    function cancel() {
      pending.cancel();
      undo();
    }
    const pending = Toast.show({
      ...options, onUndo: undo,
      onExpire: () => {
        listen("removeEventListener");
        return options.onExpire();
      },
      onError: error => {
        if (error.status !== 409 || error.code === "duplicate_claim") return options.onError(error);
        options.onUndo?.();
        invalidateTranslations();
        void options.onConflict?.();
        const message = error.code === "endpoint_unavailable" ? "memoryEndpointUnavailable" : "memoryChanged";
        Toast.show({ message: I18n.t(message), duration: 6000 });
      },
    });
    listen("addEventListener");
  }

  function statement(claim) {
    return (view?.show && view.translations?.get(claim)) || claim.statement;
  }

  function display(show, message = "") {
    view.show = show;
    view.failed = message === "translationFailed";
    toggle.disabled = false;
    toggle.textContent = I18n.t(show ? "memoryOriginals" : "translateMemories");
    status.textContent = message ? I18n.t(message) : "";
    if (show && view.translations.size < view.eligible.size) {
      const notice = I18n.t("protectedMemories");
      status.textContent = view.translations.size ? status.textContent + " " + notice : notice;
    }
    const names = new Map(view.payload.nodes.map(node => [node.id, statement(node)]));
    for (const item of document.querySelectorAll("#memory-panel-memories [data-claim-id]")) {
      const claim = view.claims.get(item.dataset.claimKind + ":" + item.dataset.claimId);
      if (!claim) continue;
      if (item.dataset.pendingAction !== "edit") {
        item.querySelector(".claim-statement").textContent = statement(claim);
      }
      decorate(item, claim);
      const link = item.querySelector(".claim-relationship");
      if (link) link.textContent = view.relationship(claim, names);
    }
    for (const line of document.querySelectorAll("#pending-insights [data-memory-key]")) {
      const claim = view.claims.get(line.dataset.memoryKey);
      if (claim) {
        line.textContent = statement(claim);
        line.nextElementSibling.hidden = !show || !view.translations.has(claim);
      }
    }
    view.draw(view.payload);
  }

  function invalidateTranslations() {
    ++translationToken;
    if (!view) return;
    if (view.show || view.failed) display(false);
    delete view.translations;
    toggle.disabled = false;
    toggle.textContent = I18n.t("translateMemories");
    status.textContent = "";
  }

  function clearTranslations() {
    invalidateTranslations();
    view = null;
    controls.hidden = true;
  }

  function visitKey() {
    const gate = window.TherapyAccountGate;
    if (!gate?.settled || !gate.accountId) return null;
    return "memory.translateVisits:" + gate.accountId + ":" + I18n.locale();
  }

  function enabled(key) {
    try { return key && localStorage.getItem(key) === "1"; } catch { return false; }
  }

  function setClaims(payload, api, draw, relationship, opening = false) {
    ++translationToken;
    const claims = new Map();
    for (const node of payload.nodes) claims.set("node:" + node.id, node);
    for (const edge of payload.edges) claims.set("edge:" + edge.id, edge);
    const language = I18n.locale();
    const eligible = new Set([...claims.values()].filter(claim =>
      ["en", "es", "pt"].includes(claim.statement_language) && claim.statement_language !== language));
    view = { payload, api, draw, relationship, claims, eligible, show: false };
    toggle.textContent = I18n.t("translateMemories");
    toggle.disabled = false;
    status.textContent = "";
    const key = visitKey();
    stop.textContent = I18n.t("stopVisits");
    stop.hidden = !enabled(key);
    controls.hidden = !eligible.size && stop.hidden;
    toggle.hidden = !eligible.size;
    view.opening = opening;
    translateVisit();
  }

  function translateVisit() {
    if (!view?.opening || document.getElementById("model-workspace").hidden
        || document.getElementById("memory-panel-memories").hidden) return;
    view.opening = false;
    if (view.eligible.size && enabled(visitKey())) void translate(true);
  }

  async function translate(automatic = false) {
    const active = view;
    if (!active?.eligible.size) return;
    const token = translationToken;
    const stale = () => active !== view || token !== translationToken;
    if (active.translations) {
      display(!active.show, active.show ? "" : "translatedMemories");
      return;
    }
    const language = I18n.locale();
    const key = visitKey();
    if (!automatic) {
      const offerVisits = key && !enabled(key);
      const options = [{ id: "translate", label: I18n.t(offerVisits ? "translateOnce" : "translateMemories") }];
      if (offerVisits) options.push({
        id: "visits", label: I18n.t("translateVisits"), description: I18n.t("visitsNotice"),
      });
      const choice = await Sheet.open({
        title: I18n.plural("translationCount", active.eligible.size), subtitle: I18n.t("translateNotice"),
        options, cancelLabel: I18n.t("cancel"),
      });
      if (stale() || toggle.disabled || key !== visitKey()) return;
      if (choice === "visits" && key) {
        try {
          localStorage.setItem(key, "1");
          stop.hidden = false;
        } catch {
          status.textContent = I18n.t("preferenceFailed");
          return;
        }
      } else if (choice !== "translate") return;
    }
    toggle.disabled = true;
    toggle.textContent = I18n.t("translatingMemories");
    const translations = new Map();
    const items = [...active.claims].filter(([, claim]) => active.eligible.has(claim)).map(([key, claim]) => ({
      kind: key.split(":")[0], id: Number(claim.id), statement: claim.statement,
    }));
    try {
      let revision;
      for (let start = 0; start < items.length;) {
        let size = 0;
        const batch = [];
        while (start < items.length && batch.length < 10) {
          size += items[start].statement.length;
          if (size > 6000) break;
          batch.push(items[start++]);
        }
        if (!batch.length) throw new Error();
        if (automatic && (key !== visitKey() || !enabled(key))) {
          display(false);
          return;
        }
        const result = await active.api("/api/graph/translations", {
          method: "POST", headers: { "Content-Type": "application/json", ...accountHeaders() },
          body: JSON.stringify({ language, items: batch, revision }),
        });
        if (stale()) return;
        if (automatic && (key !== visitKey() || !enabled(key))) {
          display(false);
          return;
        }
        if (typeof result.revision !== "string" || !result.revision.trim()
            || (revision !== undefined && result.revision !== revision)) throw new Error();
        revision ??= result.revision;
        if (!Array.isArray(result.translations) || result.translations.length !== batch.length) throw new Error();
        batch.forEach(({ kind, id, statement }, index) => {
          const row = result.translations[index];
          if (row.id !== id || row.kind !== kind || !row.statement?.trim()) throw new Error();
          if ("original" in row) {
            if (row.original !== true || row.statement !== statement) throw new Error();
            return;
          }
          translations.set(active.claims.get(kind + ":" + id), row.statement);
        });
      }
      active.translations = translations;
      display(true, "translatedMemories");
    } catch {
      if (!stale()) display(false, "translationFailed");
    }
  }

  document.addEventListener("therapy:ui-language", () => {
    for (const date of document.querySelectorAll(".claim-detail time")) {
      date.textContent = new Date(date.dateTime).toLocaleDateString(I18n.locale());
    }
    if (!view) return;
    const { payload, api, draw, relationship } = view;
    setClaims(payload, api, draw, relationship);
    display(false);
  });
  document.addEventListener("therapy:account-changed", () => {
    if (view && !document.getElementById("model-workspace").hidden) window.Sheet?.close();
    clearTranslations();
  });
  window.addEventListener("pagehide", invalidateTranslations);

  function waitingText(message) {
    if (message.channel === "check_in") {
      const topic = message.about || message.context;
      return topic
        ? I18n.t("checkInWaitingAbout", { topic }) : I18n.t("checkInWaiting");
    }
    if (message.channel === "greeting") return I18n.t("greetingWaiting", { statement: message.statement });
    if (message.channel === "digest") return I18n.t("digestWaiting");
    return message.message;
  }

  // The server writes these two headings in English; its bullets never match them.
  function digestText(content) {
    const headings = { "Reflection digest": "digestHeading", "Suggested reading": "digestReading" };
    return content.split("\n")
      .map((line) => (Object.hasOwn(headings, line) ? I18n.t(headings[line]) : line)).join("\n");
  }

  function formatReflectionStatus(insight) {
    if (insight?.state === "snoozed" && insight.snoozed_until) {
      const parsed = new Date(insight.snoozed_until);
      if (!Number.isNaN(parsed.getTime())) {
        const formatted = new Intl.DateTimeFormat(I18n.locale(), {
          weekday: "long", day: "numeric", month: "long",
        }).format(parsed);
        return I18n.t("reflectionSnoozedUntil", { date: formatted });
      }
    }
    if (insight?.delivered_at) {
      const when = window.DateGroups?.group?.(insight.delivered_at);
      if (when) return I18n.t(`reflectionOffered_${when}`);
    }
    return I18n.t("reflectionOffered");
  }

  function renderReflectionControls(reflection, options = {}) {
    const {
      api, claim, onDone, onDiscuss, onDiscussInPlace, onConfirmOpenMemory, confirmDialog,
    } = options;
    const bar = document.createElement("div");
    bar.className = "item-actions reflection-controls";
    bar.dataset.reflectionId = String(reflection.id);
    const quotes = Array.isArray(reflection.quotes) && reflection.quotes.length
      ? reflection.quotes.map((q) => `"${q}"`).join(" · ")
      : String(reflection.statement_snapshot || "");

    const makeBtn = (labelKey, actionName, handler, extraClass = "") => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `reflection-btn${extraClass ? ` ${extraClass}` : ""}`;
      btn.dataset.reflectionAction = actionName;
      btn.dataset.i18n = labelKey;
      btn.textContent = I18n.t(labelKey);
      btn.addEventListener("click", async () => {
        if (btn.disabled) return;
        const buttons = [...bar.querySelectorAll("button")];
        buttons.forEach((b) => { b.disabled = true; });
        try {
          await handler();
        } catch (error) {
          buttons.forEach((b) => { b.disabled = false; });
          Toast?.reportFailure?.(error);
        }
      });
      return btn;
    };

    bar.append(
      makeBtn("reflectionNotNow", "snooze", async () => {
        const headers = { ...accountHeaders(), "Content-Type": "application/json" };
        await api(`/api/insights/${encodeURIComponent(reflection.id)}/snooze`, {
          method: "POST", headers, body: JSON.stringify({ days: 7 }),
        });
        Toast?.show?.({ message: I18n.t("reflectionSnoozedToast"), duration: 5000 });
        await onDone?.("snooze", reflection);
      }),
      makeBtn("reflectionMakesSense", "confirm", async () => {
        const deferConfirm = Boolean(claim && (view?.show || view?.failed));
        if (claim && !await approve(claim)) {
          bar.querySelectorAll("button").forEach((b) => { b.disabled = false; });
          return;
        }
        if (!bar.isConnected) return;
        const headers = { ...accountHeaders(), "Content-Type": "application/json" };
        const version = {};
        if (reflection.statement_snapshot) version.expected_statement = reflection.statement_snapshot;
        if (claim?.last_seen) version.expected_last_seen = claim.last_seen;
        if (deferConfirm) {
          defer({
            message: I18n.t("changePending"),
            undoLabel: I18n.t("undo"),
            duration: 5000,
            onUndo: () => {
              bar.querySelectorAll("button").forEach((b) => { b.disabled = false; });
            },
            onExpire: async () => {
              await api(`/api/insights/${encodeURIComponent(reflection.id)}/confirm`, {
                method: "POST", headers, body: JSON.stringify(version),
              });
              await onDone?.("confirm", reflection);
            },
            onConflict: onDone,
            onError: Toast.reportFailure,
          });
          return;
        }
        await api(`/api/insights/${encodeURIComponent(reflection.id)}/confirm`, {
          method: "POST", headers, body: JSON.stringify(version),
        });
        Toast?.show?.({
          message: I18n.t("reflectionConfirmedToast"),
          undoLabel: onConfirmOpenMemory ? I18n.t("reflectionSeeHowNoted") : undefined,
          onUndo: onConfirmOpenMemory ? () => onConfirmOpenMemory(reflection) : undefined,
          duration: 6000,
        });
        await onDone?.("confirm", reflection);
      }, "confirm"),
      makeBtn("reflectionDiscuss", "discuss", async () => {
        if (onDiscussInPlace) {
          await onDiscussInPlace(reflection);
          await onDone?.("discuss", reflection);
          return;
        }
        const headers = { ...accountHeaders(), "Content-Type": "application/json" };
        const persona = window.Companion?.current?.() || "luna";
        const result = await api(`/api/insights/${encodeURIComponent(reflection.id)}/discuss`, {
          method: "POST",
          headers,
          body: JSON.stringify({ persona, language: I18n.locale() }),
        });
        if (onDiscuss) {
          await onDiscuss(result);
        } else if (result?.session_id) {
          document.dispatchEvent(new CustomEvent("therapy:session-open", {
            detail: {
              sessionId: result.session_id,
              startVoice: true,
              autoPlayTurnId: result?.opening_turn?.has_audio ? result.opening_turn.id : null,
            },
          }));
        }
        await onDone?.("discuss", reflection);
      }),
      makeBtn("reflectionNeverRaise", "never-raise", async () => {
        const desc = quotes
          ? `${quotes}\n\n${I18n.t("neverRaiseDesc")}`
          : I18n.t("neverRaiseDesc");
        let ok = false;
        if (confirmDialog) {
          ok = await confirmDialog(I18n.t("neverRaiseTitle"), desc, I18n.t("neverRaiseConfirm"));
        } else if (window.Sheet?.open) {
          const picked = await window.Sheet.open({
            title: I18n.t("neverRaiseTitle"),
            subtitle: desc,
            options: [{ id: "confirm", label: I18n.t("neverRaiseConfirm"), tone: "danger" }],
            cancelLabel: I18n.t("cancel"),
          });
          ok = picked === "confirm";
        }
        if (!ok) {
          bar.querySelectorAll("button").forEach((b) => { b.disabled = false; });
          return;
        }
        const headers = accountHeaders();
        await api(`/api/insights/${encodeURIComponent(reflection.id)}/never-raise`, {
          method: "POST", headers,
        });
        await onDone?.("never-raise", reflection);
      }, "danger"),
    );
    return bar;
  }

  function bindCheckIns(api, reflectionHandlers = {}) {
    const root = document.getElementById("in-app-outreach");
    const SEEN_DWELL_MS = 1500;
    const onScreen = new Set();
    const dwellTimers = new Map();
    const reported = new Set();
    let observer = null;
    let pendingReceipt = null;

    function isVisibleAndUncovered() {
      return document.visibilityState === "visible"
        && !document.documentElement.classList.contains("therapy-covered");
    }

    function cancelDwell(id) {
      const timer = dwellTimers.get(id);
      if (timer !== undefined) {
        clearTimeout(timer);
        dwellTimers.delete(id);
      }
    }

    function cancelAllDwells() {
      for (const id of [...dwellTimers.keys()]) cancelDwell(id);
    }

    // Loading or scrolling past a card proves nothing: require continuous
    // on-screen dwell while visible and uncovered before marking seen.
    function syncSeenTimers() {
      if (!isVisibleAndUncovered()) {
        cancelAllDwells();
        return;
      }
      if (pendingReceipt && onScreen.has(pendingReceipt.card.dataset.messageId)
          && pendingReceipt.card.getClientRects().length) {
        const { opened } = pendingReceipt;
        pendingReceipt = null;
        opened();
      }
      for (const id of [...dwellTimers.keys()]) {
        if (!onScreen.has(id)) cancelDwell(id);
      }
      for (const id of onScreen) {
        if (reported.has(id) || dwellTimers.has(id)) continue;
        dwellTimers.set(id, setTimeout(() => {
          dwellTimers.delete(id);
          if (!onScreen.has(id) || reported.has(id) || !isVisibleAndUncovered()) return;
          reported.add(id);
          onScreen.delete(id);
          api(`/api/proactivity/in-app/${encodeURIComponent(id)}/seen`, { method: "POST" })
            .catch((error) => {
              reported.delete(id);
              console.warn("[check-in seen report failed]", error);
            });
        }, SEEN_DWELL_MS));
      }
    }
    document.addEventListener("visibilitychange", syncSeenTimers);
    document.addEventListener("therapy:covered", cancelAllDwells);
    document.addEventListener("therapy:uncovered", syncSeenTimers);

    function whenCardVisible(card, opened) {
      pendingReceipt = { card, opened };
      revealPendingCard();
    }

    function revealPendingCard() {
      if (pendingReceipt && isVisibleAndUncovered() && pendingReceipt.card.getClientRects().length) {
        pendingReceipt.card.scrollIntoView({ block: "nearest" });
      }
    }
    document.addEventListener("therapy:memory-tab", revealPendingCard);
    document.addEventListener("therapy:uncovered", revealPendingCard);
    document.addEventListener("visibilitychange", revealPendingCard);


    function choices(message) {
      const anchored = message.about || message.context || message.rendered_text;
      const options = [{ id: "talk", label: I18n.t(anchored ? "checkInTalk" : "checkInStart") }];
      if (message.insight_id || message.disposition === "acted") return options;
      if (message.id) {
        options.push({ id: "snooze", label: I18n.t("reflectionNotNow") },
          { id: "dismiss", label: I18n.t("checkInSkip") });
      }
      if (anchored) options.push({ id: "mute", label: I18n.t("checkInMute") });
      return options;
    }

    async function act(message, action) {
      const account = window.TherapyAccountGate?.accountId;
      const headers = accountHeaders();
      if (action === "talk") {
        const path = message.insight_id
          ? `/api/insights/${encodeURIComponent(message.insight_id)}/discuss`
          : `/api/proactivity/jobs/${encodeURIComponent(message.job_id)}/discuss`;
        const result = await api(path, {
          method: "POST", headers: { ...headers, "Content-Type": "application/json" },
          body: JSON.stringify({ persona: window.Companion?.current?.() || "luna", language: I18n.locale() }),
        });
        if (account === window.TherapyAccountGate?.accountId) await reflectionHandlers.onDiscuss(result);
        return;
      }
      if (action === "mute") {
        const topic = message.about || message.context || message.rendered_text;
        await api("/api/proactivity/topics/suppress", {
          method: "POST", headers: { ...headers, "Content-Type": "application/json" },
          body: JSON.stringify({ topic }),
        });
        if (account !== window.TherapyAccountGate?.accountId) return;
        // A standing rule, set from a card: said as it is when set under Coming up, with Undo.
        if (window.Toast) {
          window.Toast.show({
            message: I18n.t("topicMuted", { topic: topic }),
            undoLabel: I18n.t("undo"),
            duration: 6000,
            onUndo: async () => {
              if (account !== window.TherapyAccountGate?.accountId) return;
              await api("/api/proactivity/topics/unsuppress", {
                method: "POST", headers: { ...headers, "Content-Type": "application/json" },
                body: JSON.stringify({ topic }),
              });
              if (account !== window.TherapyAccountGate?.accountId) return;
              window.Toast.show({ message: I18n.t("topicUnmuted", { topic: topic }), duration: 5000 });
              await reflectionHandlers.onDone?.();
            },
            onError: window.Toast.reportFailure,
          });
        }
      }
      if (message.id) {
        const path = action === "mute" ? "dismiss" : action;
        try {
          await api(`/api/proactivity/in-app/${encodeURIComponent(message.id)}/${path}`, { method: "POST", headers });
        } catch (error) {
          // A successful topic mute can itself withdraw this card.
          if (action !== "mute" || error.status !== 404) throw error;
        }
      }
      if (account !== window.TherapyAccountGate?.accountId) return;
      if (action === "snooze") Toast.show({ message: I18n.t("checkInDeferred") });
      await reflectionHandlers.onDone();
    }

    function actionButtons(message) {
      const bar = document.createElement("div");
      bar.className = "check-in-actions";
      for (const { id, label } of choices(message)) {
        const button = document.createElement("button");
        button.type = "button";
        button.dataset.action = id;
        if (id === "talk") button.className = "primary";
        button.textContent = label;
        button.addEventListener("click", async () => {
          for (const other of bar.children) other.disabled = true;
          bar.setAttribute("aria-busy", "true");
          button.textContent = label + "…";
          try {
            await act(message, id);
          } catch (error) {
            if (error.status === 404) {
              bar.closest(".outreach-message").textContent = I18n.t("checkInUnavailable");
              return;
            }
            button.textContent = I18n.t("tryAgainNow");
            for (const other of bar.children) other.disabled = false;
          } finally {
            bar.removeAttribute("aria-busy");
          }
        });
        bar.append(button);
      }
      return bar;
    }

    async function previewCheckIn(message, title, onTalk) {
      const account = window.TherapyAccountGate?.accountId;
      let retry = null;
      while (account === window.TherapyAccountGate?.accountId) {
        const options = choices(message);
        const failed = options.find(option => option.id === retry);
        if (failed) failed.label += " — " + I18n.t("tryAgainNow");
        previewing = true;
        const choice = await Sheet.open({
          title, subtitle: message.rendered_text || waitingText(message),
          options, cancelLabel: I18n.t("close"),
        }, { focusId: retry });
        previewing = false;
        if (!choice || account !== window.TherapyAccountGate?.accountId) return;
        try {
          if (choice === "talk" && onTalk) await onTalk();
          else await act(message, choice);
          return true;
        } catch (error) {
          if (account !== window.TherapyAccountGate?.accountId) return;
          if (error.status === 404) {
            Toast.show({ message: I18n.t("checkInUnavailable") });
            return;
          }
          if (held.size && !await waitForRelease()) return;
          if (!isVisibleAndUncovered() || previewBusy()) throw error;
          retry = choice;
        }
      }
    }

    const previewBusy = () => Sheet.isOpen() || document.querySelector("dialog:modal");
    let previewing = false;
    const held = new Set();
    let deferred = null;
    const mic = document.getElementById("mic");
    window.addEventListener("pointerdown", event => {
      if (event.isPrimary && event.button === 0 && event.target instanceof Node && mic?.contains(event.target)) {
        held.add(event.pointerId);
      }
    }, true);
    mic.addEventListener("keydown", event => {
      if (event.key === " " || event.key === "Enter") held.add(event.key);
    });
    function waitForRelease() {
      return new Promise(resolve => {
        deferred?.(false);
        deferred = resolve;
      });
    }
    function release(event) {
      if (event.type === "blur") {
        held.delete(" ");
        held.delete("Enter");
      } else held.delete(event.key ?? event.pointerId);
      if (held.size) return;
      deferred?.(true);
      deferred = null;
    }
    for (const type of ["pointerup", "pointercancel"]) window.addEventListener(type, release, true);
    for (const type of ["keyup", "lostpointercapture", "blur"]) {
      mic.addEventListener(type, release);
    }

    async function exactMessage(jobId) {
      const message = await api(`/api/proactivity/jobs/${encodeURIComponent(jobId)}/message`, {
        headers: accountHeaders(),
      });
      return message.job_id === jobId ? message : null;
    }

    async function previewDuringCall(jobId, title, current, ready) {
      const later = () => {
        Toast.show({ message: I18n.t("checkInInReflections") });
        ready(false);
      };
      if (previewBusy()) return later();
      const account = window.TherapyAccountGate?.accountId;
      let shown = false;
      try {
        const message = await exactMessage(jobId);
        if (!current()) return;
        if (held.size && !await waitForRelease()) return;
        if (!current()) return;
        if (previewBusy() || !message) return later();
        const result = previewCheckIn(message, title);
        shown = Sheet.isOpen();
        if (shown) ready(true);
        return await result;
      } catch (error) {
        if (account !== window.TherapyAccountGate?.accountId || (!shown && !current())) return;
        if (error.status === 404) {
          Toast.show({ message: I18n.t("checkInUnavailable") });
          ready(false);
        } else later();
      }
    }

    function clearWaiting() {
      pendingReceipt = null;
      observer?.disconnect();
      cancelAllDwells();
      observer = null;
      onScreen.clear();
    }
    document.addEventListener("therapy:account-changed", () => {
      clearWaiting();
      if (previewing) Sheet.close();
      reported.clear();
    });

    function loadWaiting(jobId, current, opened) {
      let shown = false;
      let reportedOpen = false;
      let withdrawn = false;
      let inbox;
      function paint(outreach) {
        if (!current()) return;
        if (withdrawn) outreach.messages = (outreach.messages || []).filter(message => message.job_id !== jobId);
        const card = renderWaiting(outreach, jobId);
        if (card && !reportedOpen) {
          shown = true;
          whenCardVisible(card, () => {
            reportedOpen = true;
            opened(jobId);
          });
        }
      }
      const exact = jobId && exactMessage(jobId).then(message => {
        if (message && !shown) paint({ messages: [message] });
        return { message };
      }, error => {
        if (error.status === 404) {
          withdrawn = true;
          paint(inbox || { messages: [] });
        }
        return { error };
      });
      return loadSection(["in-app-outreach"], "/api/proactivity/in-app?consume=false", async outreach => {
        inbox = outreach;
        if (exact && !outreach.messages?.some(message => message.job_id === jobId)) {
          const { message, error } = await exact;
          if (error && error.status !== 404) throw error;
          if (message) outreach.messages = [message, ...(outreach.messages || [])];
        }
        paint(outreach);
      }, current, () => loadWaiting(jobId, current, opened));
    }

    function renderWaiting({ messages = [], devices = 0 }, jobId) {
      const selected = jobId && messages.find(message => message.job_id === jobId);
      if (selected) messages = [selected, ...messages.filter(message => message !== selected)];
      const insights = document.getElementById("pending-insights").parentElement;
      if (jobId) insights.before(root);
      else insights.after(root);
      const previous = root.querySelector(".check-in-hero");
      clearWaiting();
      let target = null;
      // Past two, the newest two show and the rest wait behind one button; when every one of them
      // waited unsent, that is said once above them and not under each.
      const waited = (message) => !message.notified && message.channel !== "greeting";
      const many = messages.length > 2;
      const sayOnce = many && messages.every(waited);
      const ownNote = () => {
        const note = document.createElement("p");
        note.className = "outreach-note";
        note.textContent = I18n.t(devices ? "waitedNotSent" : "waitedNoDevice");
        return note;
      };
      observer = new IntersectionObserver((entries, source) => {
        if (source !== observer) return;
        for (const entry of entries) {
          onScreen[entry.isIntersecting ? "add" : "delete"](entry.target.dataset.messageId);
        }
        syncSeenTimers();
      }, { threshold: 0.5 });
      root.replaceChildren(...messages.map((message) => {
        if (message === selected && previous?.dataset.messageId === message.id) {
          target = previous;
          // Kept as it stands, it may have lost its own line to a group that has since shrunk,
          // or carry one written before the inbox said whether a device has notifications on.
          previous.hidden = false;
          previous.querySelector(".outreach-note")?.remove();
          if (waited(message) && !sayOnce) previous.append(ownNote());
          observer.observe(previous);
          return previous;
        }
        const card = document.createElement("div");
        card.className = "outreach-message";
        card.dataset.messageId = message.id;
        if (jobId && message.job_id === jobId) {
          target = card;
          card.classList.add("check-in-hero");
        }
        const text = document.createElement("p");
        text.className = "reflection-text";
        text.textContent = message.rendered_text || waitingText(message);
        card.append(text);
        if (message.insight_id && message.insight_state !== "confirmed" && message.insight_state !== "dismissed") {
          card.append(renderReflectionControls({
            id: message.insight_id,
            claim_kind: message.claim_kind,
            claim_id: message.claim_id,
            statement_snapshot: message.statement || "",
            quotes: message.quotes || [],
          }, { api, ...reflectionHandlers }));
        }
        if (message.channel === "check_in" && !message.insight_id) card.append(actionButtons(message));
        if (waited(message) && !sayOnce) card.append(ownNote());
        observer.observe(card);
        return card;
      }));
      if (sayOnce) {
        // A card kept from the last paint may still carry its own.
        for (const kept of root.querySelectorAll(".outreach-message .outreach-note")) kept.remove();
        const note = document.createElement("p");
        note.className = "outreach-note";
        note.textContent = I18n.t(devices ? "waitedNotSentMany" : "waitedNoDeviceMany");
        root.prepend(note);
      }
      if (many) {
        const cards = [...root.querySelectorAll(".outreach-message")];
        const rest = cards.slice(2).filter(card => card !== target);
        for (const card of rest) card.hidden = true;
        const more = document.createElement("button");
        more.type = "button";
        more.className = "outreach-more";
        more.textContent = I18n.plural("showMoreWaiting", rest.length);
        more.addEventListener("click", () => {
          for (const card of rest) card.hidden = false;
          more.remove();
          rest[0].tabIndex = -1;
          rest[0].focus();
        });
        if (rest.length) cards[1].after(more);
      }
      if (jobId && !target) {
        const unavailable = document.createElement("p");
        unavailable.className = "check-in-unavailable";
        unavailable.textContent = I18n.t("checkInUnavailable");
        root.prepend(unavailable);
      }
      return target;
    }

    // Reflections shows no settings, but a list of schedules that did not load is not a silent
    // failure: its card is shown there with its retry.
    function showSettings(inside, failed = true) {
      const card = inside?.closest(".notification-settings");
      if (!card) return;
      inside.toggleAttribute("data-load-failed", failed);
      const section = inside?.closest(".muted-topics-section");
      if (section && failed) section.hidden = false;
      if (failed && !card.hasAttribute("data-open")) card.setAttribute("data-open", "failed");
      else if (card.getAttribute("data-open") === "failed" && !card.querySelector("[data-load-failed]")) {
        card.removeAttribute("data-open");
      }
    }

    async function loadSection(ids, path, paint, current, reload) {
      if (!current()) return false;
      const roots = ids.map(id => document.getElementById(id));
      if (roots.includes(root)) clearWaiting();
      for (const container of roots) container.textContent = I18n.t("outreachLoading");
      try {
        const data = await api(path, { headers: accountHeaders() });
        if (!current()) return false;
        await paint(data);
        for (const container of roots) showSettings(container, false);
        return true;
      } catch {
        if (!current()) return false;
        for (const container of roots) {
          const retry = document.createElement("button");
          retry.type = "button";
          retry.textContent = I18n.t("tryAgainNow");
          if (container.querySelector(".check-in-hero")) continue;
          retry.addEventListener("click", reload || (() => loadSection(ids, path, paint, current)));
          if (!container.querySelector(".check-in-unavailable")) container.replaceChildren();
          container.append(I18n.t("outreachLoadFailed") + " — ", retry);
          showSettings(container);
        }
        return false;
      }
    }
    return { loadWaiting, loadSection, previewCheckIn, previewDuringCall };
  }

  function bindPushSettings(api) {
    const panel = document.getElementById("push-panel");
    const button = document.getElementById("push-subscribe");
    const testButton = document.getElementById("push-test");
    const testStatus = document.getElementById("push-test-status");
    const recheck = document.getElementById("push-recheck");
    const remove = document.getElementById("push-unsubscribe");
    const caption = document.getElementById("push-consequence");
    caption.setAttribute("aria-live", "polite");
    const PUSH_STATE_KEYS = {
      on: "pushStateOn", off: "pushStateOff", blocked: "pushStateBlocked",
      unsupported: "pushStateUnavailable", server: "pushStateUnavailable",
      device: "pushStateUnavailable", preparing: "pushPreparing",
      "home-screen": "pushStateHomeScreen", unknown: "pushSettings",
    };
    const unavailable = {
      blocked: ["pushBlocked", "pushBlockedConsequence"],
      unsupported: ["pushUnavailable", "pushUnsupportedConsequence"],
      "home-screen": ["pushAddToHomeScreen", "pushHomeScreenConsequence"],
      server: ["pushStateUnavailable", "pushServerUnavailable"],
      device: ["pushStateUnavailable", "pushDeviceUnavailable"],
      preparing: ["pushPreparing", "pushPreparingDetail"],
    };
    const PUSH_WANTED_PREF = "pushWanted";
    let state = "unknown";
    let prepared = null;
    let revision = 0;
    let testToken = 0;
    let saving = false;
    let testing = false;
    let removing = false;
    let pendingTest = false;
    let postTestTimer = null;
    let deferredVerifyListener = null;
    let syncInFlight = null;
    let renderInFlight = null;
    let lastDiagnosticOutcome = null;
    button.disabled = true;

    function clearPostTestTimer() {
      if (postTestTimer !== null) {
        clearTimeout(postTestTimer);
        postTestTimer = null;
      }
      if (deferredVerifyListener) {
        document.removeEventListener("therapy:uncovered", deferredVerifyListener);
        deferredVerifyListener = null;
      }
    }

    function resetTestState({ clearStatus = true } = {}) {
      ++testToken;
      testing = false;
      pendingTest = false;
      clearPostTestTimer();
      remove.disabled = removing;
      if (testButton) {
        testButton.disabled = state !== "on" || removing;
        label(testButton, "pushSendTest");
      }
      if (clearStatus) setTestStatus("");
    }

    function confirmPushTest() {
      resetTestState();
      setTestStatus("pushTestConfirmed", "ok");
      // The result is said among the notification settings, which have a screen of their own.
      select("outreach", { view: "notifications", focus: false });
    }

    function setTestStatus(key, tone = "") {
      if (!testStatus) return;
      if (!key) {
        delete testStatus.dataset.i18n;
        delete testStatus.dataset.tone;
        testStatus.textContent = "";
        testStatus.hidden = true;
        return;
      }
      label(testStatus, key);
      if (tone) testStatus.dataset.tone = tone;
      else delete testStatus.dataset.tone;
      testStatus.hidden = false;
    }

    async function endpointSubscriptionId(endpoint) {
      const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(endpoint));
      return [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
    }

    function pushWantedState() {
      if (window.AccountPrefs?.get) return window.AccountPrefs.get(PUSH_WANTED_PREF);
      try { return localStorage.getItem(PUSH_WANTED_PREF); } catch { return null; }
    }

    function setPushWanted(wanted) {
      const value = wanted ? "1" : "0";
      if (window.AccountPrefs?.set) {
        window.AccountPrefs.set(PUSH_WANTED_PREF, value);
        return;
      }
      try { localStorage.setItem(PUSH_WANTED_PREF, value); } catch { /* Storage unavailable. */ }
    }

    function reportPushLifecycle(outcome, { deduplicate = false } = {}) {
      if (deduplicate && lastDiagnosticOutcome === outcome) return;
      lastDiagnosticOutcome = outcome;
      window.telemetry?.enqueue?.({ name: "push_lifecycle", outcome });
    }

    function reportMissingSubscription(foreign) {
      if (Notification.permission === "denied") {
        reportPushLifecycle("permission_denied", { deduplicate: true });
      } else if (Notification.permission === "default") {
        reportPushLifecycle("permission_default", { deduplicate: true });
      } else if (Notification.permission === "granted") {
        if (foreign) reportPushLifecycle("foreign_key", { deduplicate: true });
        else if (pushWantedState() !== "0") reportPushLifecycle("granted_no_sub", { deduplicate: true });
      }
    }

    function browserProblem() {
      if (!("serviceWorker" in navigator) || !("PushManager" in window) || typeof Notification === "undefined") {
        const apple = /iPhone|iPad|iPod/i.test(navigator.userAgent)
          || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
        const installed = navigator.standalone || window.matchMedia?.("(display-mode: standalone)").matches;
        return apple && !installed ? "home-screen" : "unsupported";
      }
      return Notification.permission === "denied" ? "blocked" : null;
    }

    function label(element, key) {
      element.dataset.i18n = key;
      element.textContent = I18n.t(key);
    }

    function paint(next, message) {
      state = next;
      panel.dataset.state = state;
      label(document.getElementById("push-state"), PUSH_STATE_KEYS[state]);
      const [action, info] = unavailable[state] || (state === "on"
        ? ["pushEnabled", "pushOnConsequence"] : ["enablePush", "pushOffConsequence"]);
      const chrome = state === "home-screen" && /CriOS/i.test(navigator.userAgent);
      const granted = state === "off" && Notification.permission === "granted";
      label(caption, message || (chrome ? "pushHomeScreenChromeConsequence" : granted ? "pushPermissionGranted" : info));
      label(button, action);
      button.disabled = state !== "off";
      button.hidden = state === "server" || state === "device" || state === "preparing";
      if (testButton) {
        testButton.hidden = state !== "on";
        testButton.disabled = state !== "on" || testing || removing;
        label(testButton, testing ? "pushSendingTest" : "pushSendTest");
      }
      remove.hidden = state !== "on";
      remove.disabled = removing || testing;
      recheck.hidden = state !== "blocked" && state !== "server" && state !== "device";
      recheck.disabled = false;
    }

    async function register(subscription) {
      const { endpoint, keys } = subscription.toJSON();
      const result = await api("/api/push/subscriptions", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ endpoint, p256dh: keys.p256dh, auth: keys.auth }),
        signal: AbortSignal.timeout(10000),
      });
      if (!result.subscription_id) throw new Error();
    }

    async function autoHeal(worker, applicationServerKey, foreign, current) {
      let nextSubscription = null;
      let remainingForeign = foreign;
      try {
        if (foreign) {
          await foreign.unsubscribe();
          remainingForeign = null;
        }
        if (revision !== current) return { status: "stale" };
        nextSubscription = await worker.pushManager.subscribe({
          userVisibleOnly: true, applicationServerKey,
        });
        if (revision !== current) return { status: "stale" };
        await register(nextSubscription);
        if (revision !== current) return { status: "stale" };
        setPushWanted(true);
        reportPushLifecycle("auto_healed");
        lastDiagnosticOutcome = null;
        return { status: "healed" };
      } catch {
        if (nextSubscription) await nextSubscription.unsubscribe().catch(() => {});
        if (revision !== current) return { status: "stale" };
        reportPushLifecycle("auto_heal_failed");
        return { status: "failed", remainingForeign };
      }
    }

    async function renderPushState({ allowAutoHeal = true, isCurrent = () => true } = {}) {
      if (saving) return;
      if (syncInFlight) {
        try { await syncInFlight; } catch { /* handled inside sync */ }
        if (saving) return;
      }
      if (!isCurrent()) return;
      const current = ++revision;
      const active = () => revision === current && isCurrent();
      prepared = null;
      const problem = browserProblem();
      if (problem) {
        if (problem === "blocked") reportPushLifecycle("permission_denied", { deduplicate: true });
        return paint(problem);
      }
      button.disabled = recheck.disabled = true;
      const run = (async () => {
        try {
          // Preflight before the tap. Mobile browsers require the permission prompt
          // to run in the tap itself, before any network await.
          const [key, registration] = await Promise.all([
            api("/api/push/public-key", { cache: "no-store", signal: AbortSignal.timeout(6000) }),
            navigator.serviceWorker.getRegistration?.(),
          ]);
          const applicationServerKey = urlBase64ToUint8Array(key.public_key);
          if (applicationServerKey.length !== 65 || applicationServerKey[0] !== 4) throw new Error();
          if (!active()) return;
          async function prepare(worker) {
            try {
              if (!worker) worker = await window.AppUpdate.ensureRegistration();
              const subscription = await worker.pushManager.getSubscription();
              if (!active()) return;
              // One left by another account, or from before all data was deleted,
              // only works with the key it was made for.
              const madeFor = subscription?.options?.applicationServerKey;
              const foreign = madeFor && new Uint8Array(madeFor).join() !== applicationServerKey.join();
              // The server may have lost this device, and "On" promises it has not.
              if (subscription && !foreign) {
                await register(subscription);
                if (!active()) return;
                setPushWanted(true);
                lastDiagnosticOutcome = null;
                prepared = { registration: worker, applicationServerKey, foreign: null };
                paint(browserProblem() || "on");
                return;
              }
              if (!active()) return;
              if (allowAutoHeal && Notification.permission === "granted" && pushWantedState() === "1") {
                const healed = await autoHeal(worker, applicationServerKey, foreign ? subscription : null, current);
                if (healed.status === "stale" || !active()) return;
                if (healed.status === "healed") {
                  prepared = { registration: worker, applicationServerKey, foreign: null };
                  paint(browserProblem() || "on");
                  return;
                }
                prepared = { registration: worker, applicationServerKey, foreign: healed.remainingForeign };
                paint(browserProblem() || "off");
                return;
              }
              reportMissingSubscription(Boolean(foreign));
              prepared = { registration: worker, applicationServerKey, foreign: foreign && subscription };
              paint(browserProblem() || "off");
            } catch {
              if (active()) paint(browserProblem() || "device");
            }
          }
          if (registration?.pushManager && registration.active?.state === "activated") {
            await prepare(registration);
          } else {
            // Don't hold up the check-in schedule while the app shell installs.
            paint("preparing");
            void prepare();
          }
        } catch {
          if (active()) paint(browserProblem() || "server");
        }
      })();
      renderInFlight = run;
      try {
        await run;
      } finally {
        if (renderInFlight === run) renderInFlight = null;
      }
    }

    async function syncPushIfGranted() {
      if (document.documentElement.classList.contains("therapy-covered")) return;
      const gate = window.TherapyAccountGate;
      if (gate?.accountReady && gate.accountId === undefined) {
        try { await gate.accountReady; } catch { return; }
        if (document.documentElement.classList.contains("therapy-covered")) return;
      }
      const wanted = pushWantedState();
      if (wanted === "0") return;
      const problem = browserProblem();
      if (problem) {
        if (wanted === "1" && problem === "blocked") {
          reportPushLifecycle("permission_denied", { deduplicate: true });
        }
        return;
      }
      if (Notification.permission === "default") {
        if (wanted === "1") reportPushLifecycle("permission_default", { deduplicate: true });
        return;
      }
      if (Notification.permission !== "granted") return;
      if (saving || testing || pendingTest || state === "preparing") return;
      if (renderInFlight) return renderInFlight;
      if (syncInFlight) return syncInFlight;

      const current = ++revision;
      const run = (async () => {
        try {
          const existingRegistration = await navigator.serviceWorker.getRegistration?.();
          if (revision !== current) return;
          if (wanted !== "1") {
            // Existing users who enabled push before pushWanted existed already hold
            // an active subscription. Observe and backfill pushWanted without calling
            // subscribe() or fetching /api/push/public-key when no subscription exists.
            if (!existingRegistration?.pushManager || existingRegistration.active?.state !== "activated") return;
            const existingSub = await existingRegistration.pushManager.getSubscription();
            if (!existingSub || revision !== current) return;
          }
          const key = await api("/api/push/public-key", {
            cache: "no-store",
            signal: AbortSignal.timeout(6000),
          });
          const applicationServerKey = urlBase64ToUint8Array(key.public_key);
          if (applicationServerKey.length !== 65 || applicationServerKey[0] !== 4) return;
          if (revision !== current) return;
          let worker = existingRegistration;
          if (!worker?.pushManager || worker.active?.state !== "activated") {
            if (!window.AppUpdate?.ensureRegistration) return;
            worker = await window.AppUpdate.ensureRegistration();
          }
          if (revision !== current || !worker?.pushManager) return;
          const subscription = await worker.pushManager.getSubscription();
          if (revision !== current) return;
          const madeFor = subscription?.options?.applicationServerKey;
          const foreign = madeFor && new Uint8Array(madeFor).join() !== applicationServerKey.join();
          if (subscription && !foreign) {
            await register(subscription);
            if (revision !== current) return;
            setPushWanted(true);
            lastDiagnosticOutcome = null;
            prepared = { registration: worker, applicationServerKey, foreign: null };
            paint(browserProblem() || "on");
            return;
          }
          if (Notification.permission !== "granted" || pushWantedState() !== "1") return;
          const healed = await autoHeal(worker, applicationServerKey, foreign ? subscription : null, current);
          if (healed.status === "stale" || revision !== current) return;
          if (healed.status === "healed") {
            prepared = { registration: worker, applicationServerKey, foreign: null };
            paint(browserProblem() || "on");
          } else {
            prepared = { registration: worker, applicationServerKey, foreign: healed.remainingForeign };
            paint(browserProblem() || "off");
          }
        } catch {
          // Background sync is silent: never break UI or show an error toast.
        }
      })();
      syncInFlight = run;
      try {
        return await run;
      } finally {
        if (syncInFlight === run) syncInFlight = null;
      }
    }

    button.addEventListener("click", async () => {
      if (saving || !prepared || state !== "off") return;
      if (browserProblem()) return renderPushState();
      resetTestState();
      const { registration, applicationServerKey, foreign } = prepared;
      const current = revision;
      saving = button.disabled = true;
      let subscription;
      try {
        const permission = Notification.permission === "granted"
          ? "granted" : await Notification.requestPermission();
        if (current !== revision) return;
        if (permission !== "granted") {
          reportPushLifecycle(permission === "denied" ? "permission_denied" : "permission_default", { deduplicate: true });
          return paint(permission === "denied" ? "blocked" : "off");
        }
        if (foreign) await foreign.unsubscribe();
        subscription = await registration.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey });
        if (current !== revision) return;
        await register(subscription);
        if (current === revision) {
          setPushWanted(true);
          lastDiagnosticOutcome = null;
          paint("on");
        }
      } catch {
        if (current !== revision) return;
        // A browser-only subscription would otherwise look registered after reopen.
        if (subscription) await subscription.unsubscribe().catch(() => {});
        const problem = browserProblem();
        if (current === revision) paint(problem || "off", problem ? null : "pushSetupFailed");
      } finally {
        saving = false;
      }
    });

    async function verifyAfterTest(currentTest, { final = false } = {}) {
      if (currentTest !== testToken || !pendingTest) return;
      if (document.documentElement.classList.contains("therapy-covered")) {
        clearPostTestTimer();
        deferredVerifyListener = () => {
          deferredVerifyListener = null;
          void verifyAfterTest(currentTest, { final });
        };
        document.addEventListener("therapy:uncovered", deferredVerifyListener, { once: true });
        return;
      }
      try {
        if (typeof Notification !== "undefined" && Notification.permission !== "granted") {
          pendingTest = false;
          clearPostTestTimer();
          setTestStatus("pushTestOsBlocked", "warn");
          await renderPushState({ allowAutoHeal: false });
          return;
        }
        const registration = await navigator.serviceWorker.getRegistration?.();
        if (currentTest !== testToken || !pendingTest) return;
        const subscription = registration ? await registration.pushManager.getSubscription() : null;
        if (currentTest !== testToken || !pendingTest) return;
        if (!subscription) {
          pendingTest = false;
          clearPostTestTimer();
          setTestStatus("pushTestOsBlocked", "warn");
          await renderPushState({ allowAutoHeal: false });
        }
      } catch {
        // Keep the sent guidance visible if inspection fails transiently.
      } finally {
        if (final && currentTest === testToken) pendingTest = false;
      }
    }

    testButton?.addEventListener("click", async () => {
      if (testing || saving || removing || state !== "on") return;
      const currentTest = ++testToken;
      clearPostTestTimer();
      pendingTest = false;
      testing = true;
      testButton.disabled = true;
      remove.disabled = true;
      label(testButton, "pushSendingTest");
      setTestStatus("");
      let subscription = null;
      try {
        const registration = await navigator.serviceWorker.getRegistration?.();
        subscription = registration ? await registration.pushManager.getSubscription() : null;
        if (currentTest !== testToken) return;
        if (!subscription?.endpoint) {
          setTestStatus("pushTestExpired", "warn");
          await renderPushState({ allowAutoHeal: false });
          return;
        }
        const subscription_id = await endpointSubscriptionId(subscription.endpoint);
        if (currentTest !== testToken) return;
        await api("/api/push/test", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ subscription_id }),
          signal: AbortSignal.timeout(10000),
        });
        if (currentTest !== testToken) return;
        pendingTest = true;
        setTestStatus("pushTestSent");
        postTestTimer = setTimeout(() => {
          postTestTimer = null;
          void verifyAfterTest(currentTest, { final: true });
        }, 2500);
      } catch (error) {
        if (currentTest !== testToken) return;
        if (error?.status === 410) {
          await subscription?.unsubscribe().catch(() => {});
          if (currentTest !== testToken) return;
          setTestStatus("pushTestExpired", "warn");
          await renderPushState({ allowAutoHeal: false });
        } else if (error?.status === 404) {
          setTestStatus("pushTestFailed", "warn");
          await renderPushState({ allowAutoHeal: false });
        } else {
          setTestStatus("pushTestFailed", "warn");
        }
      } finally {
        if (currentTest === testToken) {
          testing = false;
          remove.disabled = removing;
          if (testButton) {
            testButton.disabled = state !== "on" || removing;
            label(testButton, "pushSendTest");
          }
        }
      }
    });

    recheck.addEventListener("click", () => {
      resetTestState();
      void renderPushState();
    });
    navigator.serviceWorker?.addEventListener("controllerchange", () => {
      if (state === "device") void renderPushState();
    });
    navigator.serviceWorker?.addEventListener("message", (event) => {
      if (event.data?.type === "push_test_received" && pendingTest) {
        void verifyAfterTest(testToken);
      }
    });
    document.addEventListener("therapy:account-changed", () => {
      ++revision;
      prepared = null;
      state = "unknown";
      resetTestState();
      lastDiagnosticOutcome = null;
      syncInFlight = null;
      renderInFlight = null;
      button.disabled = true;
    });

    function urlBase64ToUint8Array(value) {
      const padding = "=".repeat((4 - value.length % 4) % 4);
      const raw = atob((value + padding).replace(/-/g, "+").replace(/_/g, "/"));
      return Uint8Array.from([...raw].map((character) => character.charCodeAt(0)));
    }

    // The server files a subscription under the SHA-256 of its endpoint, so turning
    // push off needs no id kept from when it was turned on.
    remove.addEventListener("click", async () => {
      if (saving || testing || removing) return;
      removing = true;
      resetTestState();
      try {
        const registration = await navigator.serviceWorker.getRegistration();
        const subscription = registration ? await registration.pushManager.getSubscription() : null;
        if (subscription) {
          const id = await endpointSubscriptionId(subscription.endpoint);
          await api(`/api/push/subscriptions/${id}`, { method: "DELETE" }).catch((error) => {
            if (error.status !== 404) throw error;
          });
          await subscription.unsubscribe();
        }
        setPushWanted(false);
      } catch (error) {
        console.error("[push turn off failed]", error);
        Toast.show({ message: I18n.t("requestFailed"), duration: 6000, noticeKey: "request-failed" });
      } finally {
        removing = false;
        remove.disabled = testing;
        await renderPushState();
      }
    });

    return {
      renderPushState, syncPushIfGranted, confirmPushTest,
      // Never asked means off: there is nothing to look up before saying so.
      knownPushState: () => browserProblem()
        || (state === "unknown" && Notification.permission === "default" ? "off" : state),
      PUSH_STATE_KEYS,
    };
  }

  function init() {
    if (tabs.length) return;
    tabs.push(...document.querySelectorAll("[data-memory-tab]"));
    panels.push(...document.querySelectorAll("[data-memory-panel]"));
    for (const tab of tabs) {
      tab.addEventListener("click", () => select(tab.dataset.memoryTab));
      tab.addEventListener("keydown", onTabKeydown);
    }
    // Reflections holds no settings: its one control opens their screen, and that screen's Back
    // comes back to the tab, where the person was.
    const schedule = document.getElementById("reflections-schedule");
    schedule?.addEventListener("click", () => {
      const workspace = document.getElementById("model-workspace");
      const from = workspace.scrollTop;
      select("outreach", { view: "notifications", focus: false });
      const back = document.createElement("button");
      back.type = "button";
      back.id = "reflections-return";
      back.className = "more-back-btn";
      const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      icon.setAttribute("class", "icon");
      icon.setAttribute("aria-hidden", "true");
      const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
      use.setAttribute("href", "#i-back");
      icon.append(use);
      const label = document.createElement("span");
      label.className = "more-back-label";
      label.textContent = I18n.t("back");
      back.append(icon, label);
      const comeBack = () => {
        if (workspace.dataset.return !== "outreach") return;
        select("outreach", { focus: false });
        workspace.scrollTop = from;
        schedule.focus({ preventScroll: true });
      };
      // The browser's Back takes the same step as the screen's own, when More's history is in play.
      const leave = window.TherapyMore?.pushInner?.(comeBack);
      back.addEventListener("click", () => {
        comeBack();
        leave?.();
      });
      const header = workspace.querySelector(".workspace-header");
      header.prepend(back);
      workspace.dataset.return = "outreach";
      workspace.scrollTop = 0;
      header.querySelector("h2").focus({ preventScroll: true });
    });
    controls.className = "memory-translation";
    controls.hidden = true;
    toggle.type = "button";
    toggle.id = "memory-translate";
    toggle.addEventListener("click", () => translate());
    stop.type = "button";
    stop.id = "memory-stop-translation";
    stop.addEventListener("click", () => {
      const key = visitKey();
      if (!key) return;
      try {
        localStorage.removeItem(key);
        stop.hidden = true;
        controls.hidden = toggle.hidden;
        if (!toggle.hidden) toggle.focus();
      } catch {
        status.textContent = I18n.t("preferenceFailed");
      }
    });
    status.id = "memory-translation-status";
    status.setAttribute("role", "status");
    controls.append(toggle, stop, status);
    document.getElementById("review-queue-wrap")?.before(controls);
    select("memories", { focus: false });
  }

  function select(value, options = {}) {
    init();
    const selected = tabs.find((tab) => tab.dataset.memoryTab === value);
    if (!selected) return false;
    for (const tab of tabs) {
      const active = tab === selected;
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
    }
    for (const panel of panels) panel.hidden = panel.dataset.memoryPanel !== value;
    const workspace = document.getElementById("model-workspace");
    // A way back to Reflections belongs to the one visit that put it there.
    document.getElementById("reflections-return")?.remove();
    delete workspace.dataset.return;
    const heading = workspace.querySelector(".workspace-header h2");
    // Notifications is the Reflections tab shown as its settings alone, under its own name.
    const view = options.view === "notifications" && value === "outreach" ? "notifications" : "";
    heading.dataset.i18n = view ? "proactiveReflections"
      : { memories: "memories", outreach: "reachingOut", data: "yourData" }[value];
    heading.textContent = I18n.t(heading.dataset.i18n);
    workspace.dataset.tab = value;
    workspace.dataset.view = view;
    // Shown alone, with no tabs, that panel is a region under the screen's title.
    const outreach = panels.find((panel) => panel.dataset.memoryPanel === "outreach");
    outreach.setAttribute("role", view ? "region" : "tabpanel");
    outreach.setAttribute("aria-labelledby", view ? "workspace-title" : "memory-tab-outreach");
    // The close button names what it closes.
    const close = document.getElementById("model-close");
    close.dataset.i18nAria = value === "memories" ? "closeMemory" : "close";
    close.setAttribute("aria-label", I18n.t(close.dataset.i18nAria));
    if (value === "memories") translateVisit();
    if (options.focus !== false) selected.focus();
    document.dispatchEvent(new Event("therapy:memory-tab"));
    return true;
  }

  function onTabKeydown(event) {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const current = tabs.indexOf(event.currentTarget);
    const next = event.key === "Home" ? 0
      : event.key === "End" ? tabs.length - 1
        : (current + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
    select(tabs[next].dataset.memoryTab);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, { once: true });
  } else init();
})();
