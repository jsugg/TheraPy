(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const CENTER_X = 360;
  const CENTER_Y = 150;
  const MAX_STARS = 40;
  const HIT_R = 50;
  let currentPayload = { nodes: [], edges: [] };
  let selectClaim = () => {};
  let clearType = () => {};
  let activeType = "";
  let drilledType = "";

  window.Constellation = Object.freeze({ render });

  function render(payload, options = {}) {
    const svg = document.getElementById("model-graph");
    if (!svg) return;
    currentPayload = normalizePayload(payload);
    selectClaim = typeof options.onSelect === "function" ? options.onSelect : () => {};
    clearType = typeof options.onClearType === "function" ? options.onClearType : () => {};
    activeType = String(options.activeType || "");
    // Filtering marks the star active and keeps the type view — that is the
    // affordance the redesign asks for, and drilling in instead would hide it.
    // A second tap on the active star opens that type's claims; the centre
    // mark is the way back, and it clears the filter so the graph and the list
    // below it stop telling two different stories.
    if (activeType !== drilledType) drilledType = "";
    const drilled = currentPayload.nodes.filter((node) => typeOf(node) === activeType);
    if (drilledType && drilled.length) renderClaims(svg, drilledType, drilled);
    else renderTypes(svg);
  }

  function normalizePayload(payload) {
    return {
      nodes: Array.isArray(payload?.nodes) ? payload.nodes : [],
      edges: Array.isArray(payload?.edges) ? payload.edges : [],
    };
  }

  function typeOf(node) {
    return String(node?.node_type || node?.type || "other");
  }

  // A type is a snake_case token in the store; a star wears it in words. The
  // list beside the graph capitalises; the compact star labels stay lower.
  function humanize(type) {
    const key = `memoryType_${type}`;
    const label = window.I18n?.t(key);
    return label && label !== key ? label.toLowerCase() : String(type).replaceAll("_", " ");
  }

  function clusterPosition(index, count) {
    if (count < 7) {
      const angle = -Math.PI / 2 + (2 * Math.PI * index) / count;
      return [CENTER_X + Math.cos(angle) * 230, CENTER_Y + Math.sin(angle) * 105];
    }
    // On a crowded orbit, labels along the sides run through the next star.
    // Keep the centre mark in the gap between the two middle columns.
    const row = index < 3 ? 0 : index < 7 ? 1 : 2;
    const start = [0, 3, 7][row];
    const columns = [3, 4, count - 7][row];
    return [(index - start + 0.5) * 720 / columns, 35 + row * 98];
  }

  function renderTypes(svg) {
    svg.replaceChildren(ambientRing(), centerMark(() => backToTypes(svg)));
    const clusters = new Map();
    for (const node of currentPayload.nodes) {
      const type = typeOf(node);
      const values = clusters.get(type) || [];
      values.push(node);
      clusters.set(type, values);
    }
    const orbit = element("g", { class: "constellation-orbit" });
    const entries = [...clusters.entries()];
    entries.forEach(([type, nodes], index) => {
      const [x, y] = clusterPosition(index, entries.length);
      orbit.prepend(line(CENTER_X, CENTER_Y, x, y));
      orbit.append(
        typeCluster(type, nodes, x, y, () => {
          // First tap filters (app.js owns that); tapping the star that is
          // already active is the request to open it.
          if (type !== activeType) return;
          drilledType = type;
          renderClaims(svg, type, nodes);
        }),
      );
    });
    svg.appendChild(orbit);
    // A long name near an edge is moved in until all of it shows.
    for (const label of orbit.querySelectorAll(".graph-label")) {
      let box;
      try { box = label.getBBox(); } catch { continue; }
      if (!box.width) continue;
      const shift = box.x < 6 ? 6 - box.x : Math.min(0, 714 - (box.x + box.width));
      if (shift) label.setAttribute("x", Number(label.getAttribute("x")) + shift);
    }
  }

  function renderClaims(svg, type, nodes) {
    svg.replaceChildren(ambientRing(), centerMark(() => backToTypes(svg)));
    const visible = nodes.slice(0, MAX_STARS);
    const orbit = element("g", { class: "constellation-orbit", "data-type": type });
    visible.forEach((node, index) => {
      const ring = Math.floor(index / 20);
      const inRing = Math.min(20, visible.length - ring * 20);
      const angle = -Math.PI / 2 + (2 * Math.PI * (index % 20)) / Math.max(inRing, 1);
      const radiusX = ring === 0 ? 155 : 250;
      const radiusY = ring === 0 ? 72 : 112;
      const x = CENTER_X + Math.cos(angle) * radiusX;
      const y = CENTER_Y + Math.sin(angle) * radiusY;
      orbit.append(line(CENTER_X, CENTER_Y, x, y), claimStar(node, x, y));
    });
    const label = element("text", {
      class: "graph-type-label",
      x: CENTER_X,
      y: 22,
      "text-anchor": "middle",
    });
    label.textContent = `${humanize(type)} · ${nodes.length}`;
    svg.append(orbit, label);
  }

  // The way out of a drilled-in type: show every type again *and* drop the
  // filter, so the list below stops disagreeing with the graph above.
  function backToTypes(svg) {
    drilledType = "";
    if (activeType) {
      activeType = "";
      clearType();
    }
    renderTypes(svg);
  }

  function centerMark(onActivate) {
    const group = element("g", {
      class: "graph-mark",
      tabindex: "0",
      role: "button",
      "aria-label": window.I18n?.t("sharedMemory") || "Shared memory",
    });
    const image = element("image", {
      x: "340",
      y: "130",
      width: "40",
      height: "40",
      href: "/img/app-mark.svg",
    });
    group.append(hitArea(CENTER_X, CENTER_Y, HIT_R), image);
    activateWithKeyboard(group, onActivate);
    return group;
  }

  function typeCluster(type, nodes, x, y, onActivate) {
    // A type-star carries the status of what it holds — amber while something
    // inside is still waiting to be reviewed. That keeps the page's single
    // accent fill on the active tab, where the budget says it belongs.
    const waiting = nodes.some(
      (node) => node.status === "proposed" || node.status === "needs_revalidation",
    );
    const active = type === activeType;
    const group = element("g", {
      class: `graph-cluster${waiting ? " status-proposed" : ""}${active ? " active" : ""}`,
      tabindex: "0",
      role: "button",
      "aria-label": `${humanize(type)}, ${nodes.length}`,
      "aria-pressed": String(active),
      "data-type": type,
    });
    const r = Math.min(34, 18 + Math.sqrt(nodes.length) * 3);
    const circle = element("circle", { cx: x, cy: y, r });
    const count = element("text", { x, y, "text-anchor": "middle", "dominant-baseline": "central" });
    count.textContent = String(nodes.length);
    // A star at the foot of the graph names itself above, inside the 300-unit view.
    const below = y + r + 24;
    const label = element("text", {
      class: "graph-label",
      x,
      y: below + 8 > 300 ? y - r - 12 : below,
      "text-anchor": "middle",
    });
    label.textContent = humanize(type);
    group.append(hitArea(x, y, HIT_R), circle, count, label);
    activateWithKeyboard(group, onActivate);
    return group;
  }

  function claimStar(node, x, y) {
    const label = String(window.MemorySurface?.statement(node) || node.statement || "");
    const group = element("g", {
      class: `graph-node status-${node.status || "observation"}`,
      tabindex: "0",
      role: "button",
      "aria-label": label,
    });
    const circle = element("circle", { cx: x, cy: y, r: 12 });
    const title = element("title");
    title.textContent = label;
    circle.appendChild(title);
    group.append(hitArea(x, y, 26), circle);
    activateWithKeyboard(group, () => selectClaim(node));
    return group;
  }

  // Drawn at ~0.45x on a phone, so a star needs a 50-unit reach to be thumb-sized.
  function hitArea(cx, cy, r) {
    return element("circle", { class: "graph-hit", cx, cy, r });
  }

  function line(x1, y1, x2, y2) {
    return element("line", { class: "graph-edge", x1, y1, x2, y2 });
  }

  function ambientRing() {
    return element("circle", {
      class: "constellation-ambient",
      cx: CENTER_X,
      cy: CENTER_Y,
      r: 96,
    });
  }

  function activateWithKeyboard(elementNode, callback) {
    elementNode.addEventListener("click", callback);
    elementNode.addEventListener("keydown", (event) => {
      if (!["Enter", " "].includes(event.key)) return;
      event.preventDefault();
      // As a click, so whoever listens for one on the map hears it too.
      elementNode.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });
  }

  function element(name, attributes = {}) {
    const node = document.createElementNS(SVG_NS, name);
    for (const [key, value] of Object.entries(attributes)) {
      node.setAttribute(key, String(value));
    }
    return node;
  }
})();
