/* The owner's "Invites & accounts" sheet. The account gate loads this only for
 * the owner; the server refuses these routes to everyone else either way. */
(() => {
  "use strict";

  const COPIED_MS = 2000;
  let dialog = null;
  let latest = null;

  window.OwnerAccounts = Object.freeze({ open });

  async function call(method, path) {
    const response = await fetch(path, {
      method,
      credentials: "same-origin",
      cache: "no-store",
      headers: method === "POST" ? { "content-type": "application/json" } : {},
      body: method === "POST" ? "{}" : undefined,
    });
    if (!response.ok) throw new Error(`${method} ${path} failed (${response.status})`);
    return response.json();
  }

  function element(tag, props = {}, children = []) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
      if (key === "text") node.textContent = value;
      else if (key === "dataset") Object.assign(node.dataset, value);
      else if (key === "class") node.className = value;
      else node.setAttribute(key, value);
    }
    node.append(...children);
    return node;
  }

  // Switching someone off, or ending a link already sent, takes a second press that says so.
  function guarded(label, again, onClick, className) {
    const node = element("button", { type: "button", class: className, text: label });
    let armed = 0;
    const rest = () => {
      if (armed) aloud("");
      clearTimeout(armed);
      armed = 0;
      node.textContent = label;
      delete node.dataset.armed;
    };
    node.addEventListener("click", (event) => {
      if (armed) {
        // The second click of a double-click belongs to the press that armed it.
        if (event.detail > 1) return;
        rest();
        void run(node, onClick);
        return;
      }
      node.textContent = again;
      node.dataset.armed = "";
      // Said aloud too: the changed words on a focused button are not always announced.
      aloud(again);
      armed = setTimeout(rest, 5000);
    });
    node.addEventListener("blur", rest);
    return node;
  }

  function button(label, onClick, className = "") {
    const node = element("button", { type: "button", class: className, text: label });
    node.addEventListener("click", () => { void run(node, onClick); });
    return node;
  }

  async function run(control, action) {
    control.disabled = true;
    say("");
    try {
      await action();
    } catch (error) {
      console.error("[owner accounts]", error);
      say(I18n.t("requestFailed"));
    } finally {
      if (control.isConnected) control.disabled = false;
    }
  }

  function say(text) {
    dialog?.querySelector(".owner-message")?.replaceChildren(text);
  }

  // For a screen reader only: nothing on screen moves under a finger about to press again.
  function aloud(text) {
    dialog?.querySelector(".owner-live")?.replaceChildren(text);
  }

  function day(iso) {
    return new Intl.DateTimeFormat(window.I18n.locale(), { dateStyle: "medium" }).format(new Date(iso));
  }

  function open() {
    dialog?.remove();
    latest = null;
    const close = element("button", { type: "button", class: "icon-button owner-close", "aria-label": I18n.t("close") });
    close.append(icon("#i-x"));
    close.addEventListener("click", () => dialog.close());
    const create = button(I18n.t("createInvite"), createInvite, "primary owner-create");
    const head = element("header", { class: "owner-head" }, [
      element("h2", { id: "owner-accounts-title", text: I18n.t("ownerAccounts") }),
      close,
    ]);
    dialog = element("dialog", { id: "owner-accounts", class: "owner-accounts", "aria-labelledby": "owner-accounts-title" }, [
      head,
      element("p", { class: "owner-sub", text: I18n.t("ownerAccountsIntro") }),
      create,
      element("div", { class: "owner-invite", hidden: "" }),
      element("p", { class: "owner-message", role: "status" }),
      element("p", { class: "owner-live sr-only", role: "status" }),
      element("section", { "aria-labelledby": "owner-invites-title" }, [
        element("h3", { id: "owner-invites-title", text: I18n.t("pendingInvites") }),
        element("ul", { class: "owner-list owner-invites" }),
      ]),
      element("section", { "aria-labelledby": "owner-people-title" }, [
        element("h3", { id: "owner-people-title", text: I18n.t("invitedAccounts") }),
        element("ul", { class: "owner-list owner-people" }),
      ]),
    ]);
    dialog.addEventListener("click", (event) => {
      if (event.target === dialog) dialog.close();
    });
    dialog.addEventListener("close", () => dialog?.remove());
    document.body.append(dialog);
    window.TherapyMore?.attachBack?.(dialog, { header: head });
    dialog.showModal();
    create.focus();
    // The button is off while the lists load, and a browser may blur it: the keyboard goes back in after.
    void run(create, refresh).then(() => {
      if (dialog?.open && !dialog.contains(document.activeElement)) create.focus();
    });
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

  async function refresh() {
    const [invitations, accounts] = await Promise.all([
      call("GET", "/api/auth/invitations"),
      call("GET", "/api/auth/accounts"),
    ]);
    renderInvitations(invitations.invitations.filter(row => row.state === "pending"));
    renderAccounts(accounts.accounts.filter(row => !row.owner));
  }

  async function createInvite() {
    latest = await call("POST", "/api/auth/invitations");
    renderLatest();
    await refresh();
  }

  function renderLatest() {
    const panel = dialog.querySelector(".owner-invite");
    if (!latest) {
      panel.hidden = true;
      panel.replaceChildren();
      return;
    }
    const field = element("input", {
      class: "owner-invite-url",
      type: "text",
      readonly: "",
      "aria-label": I18n.t("inviteLink"),
    });
    field.value = latest.url;
    field.addEventListener("focus", () => field.select());
    const copy = button(I18n.t("copyLink"), () => copyLink(copy, field), "owner-action");
    const actions = element("div", { class: "owner-actions" }, [copy]);
    if (typeof navigator.share === "function") {
      actions.append(button(I18n.t("shareLink"), () => shareLink(latest.url), "owner-action"));
    }
    panel.replaceChildren(
      field,
      element("p", { class: "owner-note", text: I18n.t("inviteLinkNote", { date: day(latest.expires_at) }) }),
      actions,
    );
    panel.hidden = false;
  }

  async function copyLink(control, field) {
    try {
      await navigator.clipboard.writeText(field.value);
    } catch {
      field.focus();
      field.select();
      say(I18n.t("copyManually"));
      return;
    }
    control.textContent = I18n.t("copied");
    setTimeout(() => {
      if (control.isConnected) control.textContent = I18n.t("copyLink");
    }, COPIED_MS);
  }

  async function shareLink(url) {
    try {
      await navigator.share({ title: I18n.t("inviteShareTitle"), url });
    } catch (error) {
      if (error?.name !== "AbortError") throw error;
    }
  }

  function renderInvitations(rows) {
    const list = dialog.querySelector(".owner-invites");
    if (!rows.length) {
      list.replaceChildren(element("li", { class: "owner-empty", text: I18n.t("noPendingInvites") }));
      return;
    }
    list.replaceChildren(...rows.map(row => element("li", { class: "owner-row", dataset: { invitationId: row.id } }, [
      element("div", { class: "owner-text" }, [
        element("span", { class: "owner-label", text: I18n.t("inviteExpires", { date: day(row.expires_at) }) }),
        element("span", { class: "owner-meta", text: I18n.t("inviteCreated", { date: day(row.created_at) }) }),
      ]),
      guarded(I18n.t("revokeInvite"), I18n.t("revokeInviteAgain"), () => revoke(row.id), "owner-action"),
    ])));
  }

  async function revoke(id) {
    await call("DELETE", `/api/auth/invitations/${encodeURIComponent(id)}`);
    if (latest?.id === id) {
      latest = null;
      renderLatest();
    }
    await refresh();
    // The pressed button went with its row.
    if (!dialog.contains(document.activeElement)) dialog.querySelector(".owner-create").focus();
  }

  function renderAccounts(rows) {
    const list = dialog.querySelector(".owner-people");
    if (!rows.length) {
      list.replaceChildren(element("li", { class: "owner-empty", text: I18n.t("noInvitedAccounts") }));
      return;
    }
    list.replaceChildren(...rows.map((row) => {
      const status = row.erase ? "accountErasing" : row.disabled ? "accountDisabled" : "accountActive";
      const item = element("li", { class: "owner-row", dataset: { accountId: row.id, status } }, [
        element("div", { class: "owner-text" }, [
          element("span", { class: "owner-label", text: row.emails.join(", ") || I18n.t("accountNoEmail") }),
          element("span", { class: "owner-meta" }, [
            element("span", { class: "owner-status", text: I18n.t(status) }),
            ` · ${I18n.t("accountJoined", { date: day(row.created_at) })}`,
          ]),
        ]),
      ]);
      if (!row.erase) {
        const action = row.disabled ? "enable" : "disable";
        const flip = () => switchAccount(row.id, action);
        item.append(row.disabled
          ? button(I18n.t("enableAccount"), flip, "owner-action")
          : guarded(I18n.t("disableAccount"), I18n.t("disableAccountAgain"), flip, "owner-action"));
      }
      return item;
    }));
  }

  async function switchAccount(id, action) {
    await call("POST", `/api/auth/accounts/${encodeURIComponent(id)}/${action}`);
    await refresh();
    // The row was redrawn: its new button takes the place of the one that was pressed.
    if (dialog.contains(document.activeElement)) return;
    dialog.querySelector(`[data-account-id="${CSS.escape(id)}"] .owner-action`)?.focus();
  }
})();
