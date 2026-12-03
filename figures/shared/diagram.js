/*
 * Helpers for flat diagrams in one SVG, styled by shared/diagram.css (see src/scoring-a-candidate).
 *
 *   <script src="../../shared/diagram.js"></script>
 *   const d = Diagram.on(document.querySelector("svg"));       // or any <g> inside it
 *   d.head(41, 27, "Candidate questions");
 *   d.box(41, 71, 216, 38, "Is it in Europe?");                // variant: "faded", "neutral", "outline"
 *   d.box(410, 83, 88, 50, "Model", { strong: true });
 *   d.arrow([[257, 194], [282, 194], [282, 108], [306, 108]]);  // a polyline ending in an arrowhead
 *   d.rows(537, 38, 279, [{ label: "Uses the euro?", value: "45%", key: true }, ...]);
 *
 * Every element gets the dg-* classes from diagram.css; pass { cls: "mine" } to add a class the figure styles
 * itself. Geometry defaults are in Diagram.defaults; override per call ({ height, gap, ... }) or for the figure.
 */
(function () {
  const NS = "http://www.w3.org/2000/svg";

  const defaults = {
    rowHeight: 25,     // list rows
    rowGap: 4,
    rowPad: 12,        // text inset from a row's left and right edges
    tip: 5,            // arrowhead length and half-width
    smallGap: 15,      // from a box's bottom edge to the baseline of its caption
  };

  function el(parent, tag, attrs, text) {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) node.setAttribute(k, v);
    if (text !== undefined) node.textContent = text;
    parent.appendChild(node);
    return node;
  }

  const classes = (...names) => names.filter(Boolean).join(" ");

  function on(parent) {
    const svg = parent.ownerSVGElement || parent;
    svg.classList.add("dg");

    // Text whose (x, y) is its baseline, or its vertical center with { center: true }
    function text(x, y, str, opts = {}) {
      return el(parent, "text", {
        x, y, class: classes(opts.cls),
        "text-anchor": opts.anchor || "start",
        "dominant-baseline": opts.center ? "central" : undefined,
      }, str);
    }

    return {
      text,
      head: (x, y, str, opts = {}) => text(x, y, str, { ...opts, cls: classes("dg-head", opts.cls) }),
      note: (x, y, str, opts = {}) => text(x, y, str, { anchor: "middle", ...opts, cls: classes("dg-note", opts.cls) }),
      small: (x, y, str, opts = {}) => text(x, y, str, { anchor: "middle", ...opts, cls: classes("dg-small", opts.cls) }),

      // A filled box with its label centered; { caption } adds small text under it
      box(x, y, w, h, label, opts = {}) {
        const variant = opts.variant || "";
        const g = el(parent, "g", { class: opts.cls });
        el(g, "rect", { x, y, width: w, height: h, class: classes("dg-box", variant) });
        if (label !== undefined) {
          el(g, "text", { x: x + w / 2, y: y + h / 2, "text-anchor": "middle", "dominant-baseline": "central",
                          class: classes("dg-label", variant, opts.strong && "strong") }, label);
        }
        if (opts.caption) {
          el(g, "text", { x: x + w / 2, y: y + h + defaults.smallGap, "text-anchor": "middle", class: "dg-small" },
             opts.caption);
        }
        return g;
      },

      // A connector through points [[x, y], ...], with an open arrowhead at the end unless { tip: false }
      arrow(points, opts = {}) {
        const d = points.map(([x, y], i) => `${i ? "L" : "M"}${x} ${y}`).join("");
        const g = el(parent, "g", { class: opts.cls });
        el(g, "path", { d, class: "dg-wire" });
        if (opts.tip !== false) {
          const [x1, y1] = points[points.length - 2], [x2, y2] = points[points.length - 1];
          const len = Math.hypot(x2 - x1, y2 - y1) || 1, ux = (x2 - x1) / len, uy = (y2 - y1) / len;
          const s = opts.tipSize || defaults.tip, bx = x2 - ux * s, by = y2 - uy * s;
          el(g, "path", { class: "dg-tip",
            d: `M${bx - uy * s * 0.9} ${by + ux * s * 0.9}L${x2} ${y2}L${bx + uy * s * 0.9} ${by - ux * s * 0.9}` });
        }
        return g;
      },

      // A fork: one wire from (x, y) to a spine at x = spineX, then an arrow to each target point [x, y]
      fork(x, y, spineX, targets, opts = {}) {
        const ys = targets.map(t => t[1]);
        this.arrow([[x, y], [spineX, y]], { tip: false });
        this.arrow([[spineX, Math.min(...ys, y)], [spineX, Math.max(...ys, y)]], { tip: false });
        targets.forEach(t => this.arrow([[spineX, t[1]], t], opts));
      },

      // A stack of grey rows, each { label, value?, key? }; key rows are drawn in the accent
      rows(x, y, w, items, opts = {}) {
        const h = opts.height || defaults.rowHeight, gap = opts.gap ?? defaults.rowGap, pad = defaults.rowPad;
        const g = el(parent, "g", { class: opts.cls });
        items.forEach((item, i) => {
          const top = y + i * (h + gap), mid = top + h / 2, key = item.key ? "key" : "";
          el(g, "rect", { x, y: top, width: w, height: h, class: "dg-row" });
          el(g, "text", { x: x + pad, y: mid, "dominant-baseline": "central", class: classes("dg-row-text", key) },
             item.label);
          if (item.value !== undefined) {
            el(g, "text", { x: x + w - pad - 1, y: mid, "text-anchor": "end", "dominant-baseline": "central",
                            class: classes("dg-row-value", key) }, item.value);
          }
        });
        return g;
      },

      // The vertical center of row i in a stack drawn by rows(x, y, ...), to aim arrows at
      rowMid: (y, i, opts = {}) =>
        y + i * ((opts.height || defaults.rowHeight) + (opts.gap ?? defaults.rowGap)) + (opts.height || defaults.rowHeight) / 2,
    };
  }

  window.Diagram = { on, defaults };
})();
