/* The sign-in page. An invitation or a password-reset link arrives in the URL
 * fragment, which is never sent to the server; it is read once, then removed
 * from the address bar. An invitation stays in this tab's history entry until it
 * is used, so a reload or Back does not lose it. */
(function () {
  "use strict";

  const TEXT = {
    en: {
      google: "Continue with Google",
      invited: "You have been invited. Create your account to start.",
      invitation_expired: "This invitation has expired. Ask for a new one.",
      invitation_revoked: "This invitation was withdrawn. Ask for a new one.",
      invitation_used: "This invitation was already used. If it was yours, sign in.",
      invitation_unknown: "This invitation link is not valid.",
      not_invited: "This Google account has no invitation yet.",
      account_disabled: "This account has been switched off. Ask the person who invited you.",
      expired: "Sign-in took too long. Try again.",
      cancelled: "Sign-in was cancelled.",
      sign_in_failed: "Google sign-in could not be completed. Try again.",
      not_configured: "Sign-in is not set up on this server yet.",
      provider_unreachable: "Google could not be reached. Try again.",
      sign_in_title: "Sign in with email",
      register_title: "Create your account",
      email: "Email",
      password: "Password",
      new_password: "Password (at least 10 characters)",
      confirm: "Confirm password",
      sign_in: "Sign in",
      register: "Create account",
      or: "or",
      reveal: "Show passwords",
      missing_fields: "Enter your email and password.",
      invalid_email: "Enter a valid email address.",
      password_too_short: "Use at least 10 characters for your password.",
      password_too_long: "Use at most 128 characters for your password.",
      passwords_differ: "The two passwords do not match.",
      invalid_credentials: "Invalid email or password.",
      too_many_attempts: "Too many attempts. Wait a few minutes and try again.",
      email_unavailable: "This email cannot be used for a new account. If you already have one, sign in.",
      request_failed: "That did not work. Check your connection and try again.",
      forgot: "Forgot password?",
      reset_request_title: "Reset your password",
      reset_hint: "Enter the email you sign in with. We will send you a link to choose a new password.",
      send_link: "Send reset link",
      link_sent: "If an account with that email exists, we sent a reset link. It expires in 30 minutes.",
      back: "Back to sign in",
      reset_title: "Choose a new password",
      reset: "Reset password",
      reset_expired: "This reset link has expired. Ask for a new one below.",
      reset_used: "This reset link was already used. Ask for a new one below if you still need it.",
      reset_invalid: "This reset link is not valid. Ask for a new one below.",
      reset_unavailable: "Password reset is not available on this server.",
      missing_email: "Enter your email address.",
      missing_password: "Enter your new password.",
    },
    es: {
      google: "Continuar con Google",
      invited: "Te han invitado. Crea tu cuenta para empezar.",
      invitation_expired: "Esta invitación ha caducado. Pide una nueva.",
      invitation_revoked: "Esta invitación fue retirada. Pide una nueva.",
      invitation_used: "Esta invitación ya se usó. Si era tuya, inicia sesión.",
      invitation_unknown: "Este enlace de invitación no es válido.",
      not_invited: "Esta cuenta de Google todavía no tiene invitación.",
      account_disabled: "Esta cuenta está desactivada. Pregunta a quien te invitó.",
      expired: "El inicio de sesión tardó demasiado. Inténtalo de nuevo.",
      cancelled: "Se canceló el inicio de sesión.",
      sign_in_failed: "No se pudo completar el inicio con Google. Inténtalo de nuevo.",
      not_configured: "El inicio de sesión aún no está configurado en este servidor.",
      provider_unreachable: "No se pudo contactar con Google. Inténtalo de nuevo.",
      sign_in_title: "Inicia sesión con tu correo",
      register_title: "Crea tu cuenta",
      email: "Correo electrónico",
      password: "Contraseña",
      new_password: "Contraseña (al menos 10 caracteres)",
      confirm: "Repite la contraseña",
      sign_in: "Iniciar sesión",
      register: "Crear cuenta",
      or: "o",
      reveal: "Mostrar contraseñas",
      missing_fields: "Escribe tu correo y tu contraseña.",
      invalid_email: "Escribe un correo electrónico válido.",
      password_too_short: "Usa al menos 10 caracteres en tu contraseña.",
      password_too_long: "Usa como máximo 128 caracteres en tu contraseña.",
      passwords_differ: "Las dos contraseñas no coinciden.",
      invalid_credentials: "Correo o contraseña incorrectos.",
      too_many_attempts: "Demasiados intentos. Espera unos minutos y vuelve a intentarlo.",
      email_unavailable: "Este correo no se puede usar para una cuenta nueva. Si ya tienes una, inicia sesión.",
      request_failed: "No funcionó. Revisa tu conexión e inténtalo de nuevo.",
      forgot: "¿Olvidaste tu contraseña?",
      reset_request_title: "Restablece tu contraseña",
      reset_hint: "Escribe el correo con el que inicias sesión. Te enviaremos un enlace para elegir una contraseña nueva.",
      send_link: "Enviar enlace",
      link_sent: "Si existe una cuenta con ese correo, te enviamos un enlace. Caduca en 30 minutos.",
      back: "Volver a iniciar sesión",
      reset_title: "Elige una contraseña nueva",
      reset: "Cambiar contraseña",
      reset_expired: "Este enlace ha caducado. Pide uno nuevo aquí abajo.",
      reset_used: "Este enlace ya se usó. Si aún lo necesitas, pide uno nuevo aquí abajo.",
      reset_invalid: "Este enlace no es válido. Pide uno nuevo aquí abajo.",
      reset_unavailable: "Restablecer la contraseña no está disponible en este servidor.",
      missing_email: "Escribe tu correo electrónico.",
      missing_password: "Escribe tu contraseña nueva.",
    },
    pt: {
      google: "Continuar com o Google",
      invited: "Você foi convidado. Crie sua conta para começar.",
      invitation_expired: "Este convite expirou. Peça um novo.",
      invitation_revoked: "Este convite foi retirado. Peça um novo.",
      invitation_used: "Este convite já foi usado. Se era seu, entre.",
      invitation_unknown: "Este link de convite não é válido.",
      not_invited: "Esta conta do Google ainda não tem convite.",
      account_disabled: "Esta conta foi desativada. Fale com quem convidou você.",
      expired: "A entrada demorou demais. Tente de novo.",
      cancelled: "A entrada foi cancelada.",
      sign_in_failed: "Não foi possível concluir a entrada com o Google. Tente de novo.",
      not_configured: "A entrada ainda não está configurada neste servidor.",
      provider_unreachable: "Não foi possível falar com o Google. Tente de novo.",
      sign_in_title: "Entre com seu e-mail",
      register_title: "Crie sua conta",
      email: "E-mail",
      password: "Senha",
      new_password: "Senha (pelo menos 10 caracteres)",
      confirm: "Confirme a senha",
      sign_in: "Entrar",
      register: "Criar conta",
      or: "ou",
      reveal: "Mostrar senhas",
      missing_fields: "Digite seu e-mail e sua senha.",
      invalid_email: "Digite um e-mail válido.",
      password_too_short: "Use pelo menos 10 caracteres na sua senha.",
      password_too_long: "Use no máximo 128 caracteres na sua senha.",
      passwords_differ: "As duas senhas não são iguais.",
      invalid_credentials: "E-mail ou senha inválidos.",
      too_many_attempts: "Muitas tentativas. Espere alguns minutos e tente de novo.",
      email_unavailable: "Este e-mail não pode ser usado para uma conta nova. Se você já tem uma, entre.",
      request_failed: "Não funcionou. Verifique sua conexão e tente de novo.",
      forgot: "Esqueceu a senha?",
      reset_request_title: "Redefina sua senha",
      reset_hint: "Digite o e-mail com que você entra. Vamos enviar um link para escolher uma nova senha.",
      send_link: "Enviar link",
      link_sent: "Se existir uma conta com esse e-mail, enviamos um link. Ele expira em 30 minutos.",
      back: "Voltar para entrar",
      reset_title: "Escolha uma nova senha",
      reset: "Redefinir senha",
      reset_expired: "Este link expirou. Peça um novo abaixo.",
      reset_used: "Este link já foi usado. Se ainda precisar, peça um novo abaixo.",
      reset_invalid: "Este link não é válido. Peça um novo abaixo.",
      reset_unavailable: "A redefinição de senha não está disponível neste servidor.",
      missing_email: "Digite seu e-mail.",
      missing_password: "Digite sua nova senha.",
    },
  };
  const FORM_ERRORS = new Set([
    "invalid_email",
    "password_too_short",
    "password_too_long",
    "email_unavailable",
  ]);
  // The App language chosen in More wins over the browser's, as in the app itself.
  let chosenLang = "";
  try { chosenLang = window.localStorage.getItem("uiLanguage") || ""; } catch (_) { /* no storage */ }
  const browserLang = (chosenLang || navigator.language || "en").toLowerCase().slice(0, 2);
  const lang = browserLang in TEXT ? browserLang : "en";
  const t = (key) => TEXT[lang][key] || TEXT.en[key] || TEXT.en.sign_in_failed;
  document.documentElement.lang = lang;

  const status = document.getElementById("status");
  const google = document.getElementById("google");
  const credentials = document.getElementById("credentials");
  const formError = document.getElementById("form-error");
  const fields = credentials.elements;
  const submit = document.getElementById("submit");
  const fragment = new URLSearchParams(location.hash.slice(1));
  const query = new URLSearchParams(location.search);
  const invite = fragment.get("invite") || (!location.hash && history.state?.invite) || null;
  const resetLink = fragment.get("reset");
  const error = fragment.get("error");
  const safePath = (value) =>
    value && value.startsWith("/") && !value.startsWith("//") && !value.includes("\\");
  const back = query.get("return_to");
  const returnTo = safePath(back) ? back : "/";
  let token = null;
  let resetToken = null;
  let resetAvailable = false;
  const forgot = document.getElementById("forgot");
  const backButton = document.getElementById("back");
  forgot.textContent = t("forgot");
  backButton.textContent = t("back");

  const keepInvitation = (value) =>
    history.replaceState(value ? { invite: value } : null, "", location.pathname + location.search);
  if (location.hash) keepInvitation(invite);
  // A link pasted into this tab changes only the fragment, which loads nothing.
  window.addEventListener("hashchange", () => { if (location.hash) location.reload(); });

  // The app reads this on arrival: it does not lock itself again right after a sign-in in this window.
  function noteSignIn(signedIn) {
    try {
      if (signedIn) sessionStorage.setItem("therapy.signed.in", "1");
      else sessionStorage.removeItem("therapy.signed.in");
    } catch { /* no storage */ }
  }
  noteSignIn(false);
  google.form.addEventListener("submit", () => noteSignIn(true));

  for (const key of ["email", "password", "confirm"]) {
    document.getElementById(`${key}-label`).textContent = t(key);
  }
  document.getElementById("or").textContent = t("or");
  const reveal = document.getElementById("reveal");
  reveal.textContent = t("reveal");
  function showPasswords(shown) {
    reveal.setAttribute("aria-pressed", String(shown));
    for (const key of ["password", "confirm"]) document.getElementById(key).type = shown ? "text" : "password";
  }
  reveal.addEventListener("click", () => showPasswords(reveal.getAttribute("aria-pressed") !== "true"));

  function show(state) {
    status.dataset.state = state;
    status.textContent = t(state);
  }

  function offer(withInvite) {
    const form = google.form;
    form.elements.return_to.value = returnTo;
    if (withInvite) {
      const field = document.createElement("input");
      field.type = "hidden";
      field.name = "invite";
      field.value = withInvite;
      form.append(field);
    }
    google.textContent = t("google");
    google.hidden = false;
  }

  // The field a problem is about is marked, described by the message, and focused.
  const FIELD_FOR = {
    invalid_email: "email",
    password_too_short: "password",
    password_too_long: "password",
    passwords_differ: "confirm",
    email_unavailable: "email",
    missing_email: "email",
    missing_password: "password",
  };

  function markField(name) {
    for (const key of ["email", "password", "confirm"]) {
      fields[key].removeAttribute("aria-invalid");
      fields[key].removeAttribute("aria-describedby");
    }
    const field = name && fields[name];
    if (!field) return;
    field.setAttribute("aria-invalid", "true");
    field.setAttribute("aria-describedby", "form-error");
    field.focus();
  }

  function fail(state) {
    formError.dataset.state = state;
    formError.textContent = t(state);
    markField(FIELD_FOR[state]);
  }

  // sign-in, register, reset-request (ask for a link), reset-sent, reset (new password)
  const TITLES = {
    "sign-in": "sign_in_title",
    register: "register_title",
    "reset-request": "reset_request_title",
    "reset-sent": "reset_request_title",
    reset: "reset_title",
  };
  const SUBMITS = { "sign-in": "sign_in", register: "register", "reset-request": "send_link", reset: "reset" };

  function setMode(mode) {
    const choosing = mode === "register" || mode === "reset";
    const resetting = mode.startsWith("reset");
    credentials.dataset.mode = mode;
    document.getElementById("credentials-title").textContent = t(TITLES[mode]);
    document.getElementById("email-field").hidden = !(mode === "sign-in" || mode === "register" || mode === "reset-request");
    document.getElementById("password-field").hidden = !(mode === "sign-in" || choosing);
    fields.password.setAttribute("autocomplete", choosing ? "new-password" : "current-password");
    document.getElementById("password-label").textContent = t(choosing ? "new_password" : "password");
    document.getElementById("confirm-field").hidden = !choosing;
    reveal.hidden = !choosing;
    if (!choosing) showPasswords(false);
    fields.confirm.required = choosing;
    submit.hidden = mode === "reset-sent";
    submit.textContent = t(SUBMITS[mode] || "sign_in");
    forgot.hidden = !(mode === "sign-in" && resetAvailable);
    backButton.hidden = !resetting;
    google.hidden = resetting;
    credentials.hidden = false;
    document.getElementById("or").hidden = resetting;
  }

  function useCredentials(withInvite) {
    token = withInvite;
    setMode(withInvite ? "register" : "sign-in");
  }

  function clearError() {
    formError.textContent = "";
    delete formError.dataset.state;
    markField(null);
  }

  function hint(state) {
    if (state) show(state);
    else {
      status.textContent = "";
      delete status.dataset.state;
    }
  }

  forgot.addEventListener("click", () => {
    clearError();
    hint("reset_hint");
    setMode("reset-request");
    fields.email.focus();
  });

  backButton.addEventListener("click", () => {
    clearError();
    resetToken = null;
    status.dataset.state = "welcome";
    status.textContent = "";
    useCredentials(null);
    fields.email.focus();
  });

  function problem(email, password) {
    const mode = credentials.dataset.mode;
    if (mode === "reset-request") {
      if (!email) return "missing_email";
      return /^[^@\s]+@[^@\s.]+(\.[^@\s.]+)+$/.test(email) ? null : "invalid_email";
    }
    if (mode === "reset") {
      if (!password) return "missing_password";
      return newPasswordProblem(password);
    }
    if (!email || !password) return "missing_fields";
    if (!/^[^@\s]+@[^@\s.]+(\.[^@\s.]+)+$/.test(email)) return "invalid_email";
    if (!token) return null;
    return newPasswordProblem(password);
  }

  function newPasswordProblem(password) {
    const length = [...password].length;
    if (length < 10) return "password_too_short";
    if (length > 128) return "password_too_long";
    if (password !== fields.confirm.value) return "passwords_differ";
    return null;
  }

  async function post(path, body) {
    try {
      const response = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        cache: "no-store",
      });
      return { response, answer: await response.json().catch(() => ({})) };
    } catch {
      return { response: null, answer: {} };
    }
  }

  async function askForLink(email) {
    submit.disabled = true;
    const { response, answer } = await post("/api/auth/password-reset/request", { email, lang });
    submit.disabled = false;
    const detail = typeof answer.detail === "string" ? answer.detail : "";
    if (response && response.ok) {
      show("link_sent");
      setMode("reset-sent");
      backButton.focus();
    } else if (!response) fail("request_failed");
    else if (response.status === 429) fail("too_many_attempts");
    else if (detail === "password_reset_unavailable") fail("reset_unavailable");
    else fail(detail === "invalid_email" ? detail : "request_failed");
  }

  function linkUnusable(state) {
    resetToken = null;
    show(state in TEXT.en ? state : "reset_invalid");
    setMode(resetAvailable ? "reset-request" : "sign-in");
  }

  async function chooseNewPassword(password) {
    submit.disabled = true;
    const { response, answer } = await post("/api/auth/password-reset/confirm", {
      token: resetToken,
      password,
    });
    if (response && response.ok) {
      noteSignIn(true);
      location.assign(safePath(answer.redirect) ? answer.redirect : "/");
      return;
    }
    submit.disabled = false;
    const detail = typeof answer.detail === "string" ? answer.detail : "";
    if (!response) fail("request_failed");
    else if (response.status === 429) fail("too_many_attempts");
    else if (detail.startsWith("reset_")) linkUnusable(detail);
    else fail(FORM_ERRORS.has(detail) ? detail : "request_failed");
  }

  credentials.addEventListener("submit", async (event) => {
    event.preventDefault();
    const email = fields.email.value.trim();
    const password = fields.password.value;
    const found = problem(email, password);
    if (found) {
      fail(found);
      return;
    }
    clearError();
    if (credentials.dataset.mode === "reset-request") {
      await askForLink(email);
      return;
    }
    if (credentials.dataset.mode === "reset") {
      await chooseNewPassword(password);
      return;
    }
    const body = { email, password };
    if (token) body.token = token;
    body.return_to = returnTo;
    submit.disabled = true;
    let response;
    let answer = {};
    try {
      response = await fetch(token ? "/api/auth/register" : "/api/auth/sign-in", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        cache: "no-store",
      });
      answer = await response.json().catch(() => ({}));
    } catch {
      response = null;
    }
    if (response && response.ok) {
      noteSignIn(true);
      keepInvitation(null);
      window.addEventListener("pageshow", () => location.reload());
      location.assign(safePath(answer.redirect) ? answer.redirect : returnTo);
      return;
    }
    submit.disabled = false;
    const detail = typeof answer.detail === "string" ? answer.detail : "";
    if (!response) {
      fail("request_failed");
    } else if (response.status === 429) {
      fail("too_many_attempts");
    } else if (!token) {
      if (response.status === 401 || detail.startsWith("password_")) fail("invalid_credentials");
      else fail(detail === "invalid_email" ? detail : "request_failed");
    } else if (detail.startsWith("invitation_") && detail in TEXT.en) {
      fail(detail);
      keepInvitation(null);
      for (const field of google.form.querySelectorAll('input[name="invite"]')) field.remove();
      status.textContent = "";
      delete status.dataset.state;
      useCredentials(null);
    } else {
      fail(FORM_ERRORS.has(detail) ? detail : "request_failed");
    }
  });

  // Without the answer, "Forgot password?" stays hidden.
  const options = fetch("/api/auth/signin-options", { cache: "no-store" })
    .then((response) => (response.ok ? response.json() : {}))
    .catch(() => ({}))
    .then((answer) => {
      resetAvailable = answer.password_reset_available === true;
      if (credentials.dataset.mode === "sign-in") forgot.hidden = !resetAvailable;
    });

  if (resetLink) {
    Promise.all([
      options,
      post("/api/auth/password-reset/inspect", { token: resetLink }),
    ]).then(([, { response, answer }]) => {
      offer(null);
      // Unreachable or busy now: the new password's answer will say whether it works.
      const unknown = !response || response.status === 429;
      const state = unknown ? "valid" : response.ok ? answer.state : "invalid";
      if (state === "valid") {
        resetToken = resetLink;
        hint(null);
        setMode("reset");
      } else {
        linkUnusable("reset_" + state);
      }
    });
  } else if (error && !invite) {
    show(error in TEXT.en ? error : "sign_in_failed");
    offer(null);
    useCredentials(null);
  } else if (invite) {
    fetch("/api/auth/invitations/inspect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ token: invite }),
      cache: "no-store",
    })
      .then((response) => (response.ok ? response.json() : { state: "unknown" }))
      .catch(() => ({ state: "pending" }))
      .then(({ state }) => {
        if (state === "pending") {
          show(error in TEXT.en ? error : "invited");
          offer(invite);
          useCredentials(invite);
        } else {
          show("invitation_" + state);
          keepInvitation(null);
          offer(null);
          useCredentials(null);
        }
      });
  } else {
    // The form's own heading already says to sign in.
    status.dataset.state = "welcome";
    offer(null);
    useCredentials(null);
  }
})();
