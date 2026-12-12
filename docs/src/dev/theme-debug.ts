import { defineToolbarApp } from "astro/toolbar";

// A dev toolbar app: the design tokens and type roles the current page uses, and overlays for the
// 4px grid and the trimmed text boxes. `astro dev` loads it; built pages never include it.

const GRID_KEY = "theme-debug:grid";
const BOXES_KEY = "theme-debug:boxes";
const HIGHLIGHT = "data-theme-debug-hl";
const BOX = "data-theme-debug-box";

const pageCss = `
/* Each part of the page that scrolls or stays put on its own draws its own grid, from its own top:
   the page, which scrolls under the rest; the fixed header and contents bar; the sidebar (or the
   mobile menu, in the top layer above the page) and the contents column, which scroll apart from
   the page; and search, fixed on the viewport. The page's grid sits under all of them, above the
   page's content, so none shows another's lines. */
html[data-grid] :where(
  body,
  header.header,
  mobile-starlight-toc nav,
  #starlight__sidebar > .sidebar-content,
  .right-sidebar > .right-sidebar-panel,
  dialog:modal
)::after {
  content: "";
  position: absolute;
  inset: 0;
  z-index: 9999;
  pointer-events: none;
  background:
    repeating-linear-gradient(to bottom, rgb(0 140 255 / 0.35) 0 1px, transparent 1px calc(6 * var(--g))),
    repeating-linear-gradient(to bottom, rgb(0 140 255 / 0.14) 0 1px, transparent 1px var(--g));
}
html[data-grid] body {
  position: relative;
}
html[data-grid] body::after {
  z-index: calc(var(--sl-z-index-toc) - 1);
}
/* A scrolling part's grid is on its content, so it scrolls with it, and reaches the part's foot
   when the content is shorter: the sidebar's content is a column whose foot can't move, so its
   grid is as tall as the pane below the header; the contents column's panel is a plain block,
   which can be as tall as the column. */
html[data-grid] :is(#starlight__sidebar > .sidebar-content, .right-sidebar > .right-sidebar-panel) {
  position: relative;
}
html[data-grid] #starlight__sidebar > .sidebar-content::after {
  bottom: auto;
  height: max(100%, 100dvh - var(--sl-nav-height));
}
html[data-grid] .right-sidebar > .right-sidebar-panel {
  min-height: 100%;
}
/* The contents column is transparent and in no layer of its own, so it takes one, under the header,
   and the page's color, so the page's grid doesn't show through it. */
html[data-grid] .right-sidebar {
  z-index: var(--sl-z-index-toc);
  background-color: var(--sl-color-bg);
}
html[data-grid] dialog:modal::after {
  position: fixed;
}
/* A box marks a role's trimmed text, its content box, so padding around it (a sidebar row's, a
   fractional cap height's) stays outside. An outline can only take the border box, so its dashes
   are four gradients over the content box, and the element's own color keeps its border box. */
[${BOX}] {
  --dash: rgb(255 0 170 / 0.6) 0 4px, transparent 4px 7px;
  background-image:
    repeating-linear-gradient(to right, var(--dash)),
    repeating-linear-gradient(to right, var(--dash)),
    repeating-linear-gradient(to bottom, var(--dash)),
    repeating-linear-gradient(to bottom, var(--dash)),
    none;
  background-size: 100% 1px, 100% 1px, 1px 100%, 1px 100%, auto;
  background-position: top, bottom, left, right, 0 0;
  background-repeat: no-repeat;
  background-origin: content-box;
  background-clip: content-box, content-box, content-box, content-box, border-box;
}
[${HIGHLIGHT}] { outline: 2px solid rgb(255 0 170) !important; outline-offset: 0; background: rgb(255 0 170 / 0.12); }
`;

const panelCss = `
:host { display: flex; flex-direction: column; min-height: 0; flex: 1; }
.panel { flex: 1; font: 12px/16px ui-sans-serif, system-ui, sans-serif; color: #bfc1c9; display: flex; flex-direction: column; gap: 12px; min-height: 0; }
header { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
h1 { font-size: 15px; line-height: 20px; margin: 0; color: #fff; font-weight: 600; flex: 1; }
h2 { font-size: 11px; line-height: 16px; margin: 0 0 4px; color: #fff; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; }
label { display: flex; align-items: center; gap: 6px; cursor: pointer; white-space: nowrap; }
.meta { color: #8b8e98; }
.scroll { overflow: auto; min-height: 0; flex: 1; display: flex; flex-direction: column; gap: 16px; padding-right: 4px; }
input[type="search"] { flex: 1 1 160px; background: #23262d; border: 1px solid #343841; border-radius: 6px; color: #fff; padding: 4px 8px; font: inherit; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th { text-align: left; color: #8b8e98; font-weight: 500; padding: 2px 8px 2px 0; }
td { padding: 2px 8px 2px 0; vertical-align: middle; white-space: nowrap; }
td.name { font-family: ui-monospace, monospace; color: #fff; }
td.sample { white-space: normal; color: #8b8e98; max-width: 220px; overflow: hidden; text-overflow: ellipsis; }
tbody tr:hover { background: #23262d; cursor: pointer; }
.swatch { display: inline-block; width: 14px; height: 14px; border-radius: 3px; box-shadow: inset 0 0 0 1px rgb(255 255 255 / 0.25); vertical-align: middle; }
.bar { display: inline-block; height: 8px; background: #3b82f6; border-radius: 2px; vertical-align: middle; }
.empty { color: #8b8e98; }
`;

type Token = { name: string; value: string; px: number | undefined; used: boolean };
type Role = {
  label: string;
  first: Element;
  cap: number;
  lh: number;
  size: number;
  weight: string;
  family: string;
  els: Element[];
};

const root = document.documentElement;
const gridPx = () => Number.parseFloat(getComputedStyle(root).fontSize) * 0.25;
const units = (px: number) => {
  const u = px / gridPx();
  return Number.isInteger(Math.round(u * 100) / 100) ? `${Math.round(u)}u` : `${u.toFixed(2)}u`;
};
const firstFamily = (f: string) => f.replace(/,.*$/s, "").replaceAll('"', "").trim();
const esc = (s: string) => s.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);
const pageElements = () =>
  [...document.body.querySelectorAll("*")].filter((e) => !e.closest("astro-dev-toolbar"));

function* styleRules(rules: CSSRuleList): Generator<CSSStyleRule> {
  for (const rule of rules) {
    if (rule instanceof CSSStyleRule) yield rule;
    else if (rule instanceof CSSMediaRule && !matchMedia(rule.conditionText).matches) continue;
    else if (rule instanceof CSSSupportsRule && !CSS.supports(rule.conditionText)) continue;
    if ("cssRules" in rule && rule.cssRules) yield* styleRules(rule.cssRules as CSSRuleList);
  }
}

function allStyleRules(): CSSStyleRule[] {
  const out: CSSStyleRule[] = [];
  for (const sheet of document.styleSheets) {
    if (sheet.ownerNode instanceof Element && sheet.ownerNode.closest("astro-dev-toolbar"))
      continue;
    try {
      out.push(...styleRules(sheet.cssRules));
    } catch {
      // A cross-origin sheet can't be read; none of its rules can declare this site's tokens.
    }
  }
  return out;
}

// Whether a rule applies to something on the page, ignoring interaction states and
// pseudo-elements, which a static query can't match.
const matchCache = new Map<string, boolean>();
function ruleMatchesPage(selector: string): boolean {
  let hit = matchCache.get(selector);
  if (hit !== undefined) return hit;
  const bare = selector
    .replace(
      /::?(before|after|marker|placeholder|selection|backdrop|-webkit-[\w-]+|-moz-[\w-]+)\b/g,
      "",
    )
    .replace(/:(hover|focus|focus-visible|focus-within|active|visited)\b/g, "");
  try {
    hit = bare.split(/,(?![^(]*\))/).some((s) => {
      const t = s.trim() || "*";
      return root.matches(t) || document.body.querySelector(t) !== null;
    });
  } catch {
    hit = false;
  }
  matchCache.set(selector, hit);
  return hit;
}

function collectTokens(): Token[] {
  const declared = new Map<string, string>();
  const used = new Set<string>();
  const refs = (v: string) =>
    [...v.matchAll(/var\(\s*(--[\w-]+)/g)].map(([, name]) => name as string);
  for (const rule of allStyleRules()) {
    const onRoot = (() => {
      try {
        return root.matches(rule.selectorText);
      } catch {
        return false;
      }
    })();
    const live = onRoot || ruleMatchesPage(rule.selectorText);
    for (const prop of rule.style) {
      const value = rule.style.getPropertyValue(prop);
      if (onRoot && prop.startsWith("--")) declared.set(prop, value);
      else if (live) for (const r of refs(value)) used.add(r);
    }
  }
  // A token used through another token counts as used.
  let grew = true;
  while (grew) {
    grew = false;
    for (const name of [...used]) {
      for (const r of refs(declared.get(name) ?? "")) {
        if (!used.has(r)) {
          used.add(r);
          grew = true;
        }
      }
    }
  }
  const probe = document.createElement("div");
  probe.style.cssText = "position:absolute;visibility:hidden;height:0";
  document.body.append(probe);
  const cs = getComputedStyle(root);
  const tokens = [...declared.keys()].sort().map((name) => {
    const value = cs.getPropertyValue(name).trim();
    let px: number | undefined;
    if (/\d(px|rem|em)\b|calc\(/.test(value) && !CSS.supports("color", value)) {
      probe.style.width = `var(${name})`;
      const w = Number.parseFloat(getComputedStyle(probe).width);
      if (probe.style.width && Number.isFinite(w)) px = w;
    }
    return { name, value, px, used: used.has(name) };
  });
  probe.remove();
  return tokens;
}

// An element a type role styles: its line height is the role's, and where the browser trims text
// boxes, it is trimmed. Without text-box, a role's children inherit both, so only the outermost
// counts.
const trims = CSS.supports("text-box", "trim-both cap alphabetic");
function isRole(cs: CSSStyleDeclaration): boolean {
  const lh = Number.parseFloat(cs.getPropertyValue("--lh"));
  if (!Number.isFinite(lh) || Math.abs(Number.parseFloat(cs.lineHeight) - lh * gridPx()) > 0.01)
    return false;
  return !trims || cs.textBoxTrim !== "none";
}

function collectRoles(): { text: Role[]; code: Role[]; gaps: Map<number, number> } {
  const text = new Map<string, Role>();
  const code = new Map<string, Role>();
  const gaps = new Map<number, number>();
  const add = (
    map: Map<string, Role>,
    key: string,
    label: string,
    e: Element,
    cs: CSSStyleDeclaration,
    cap: number,
    lh: number,
  ) => {
    const role = map.get(key);
    if (role) {
      role.els.push(e);
      return;
    }
    map.set(key, {
      label,
      first: e,
      cap,
      lh,
      size: Number.parseFloat(cs.fontSize),
      weight: cs.fontWeight,
      family: firstFamily(cs.fontFamily),
      els: [e],
    });
  };
  for (const e of pageElements()) {
    if (!(e as HTMLElement).offsetParent && getComputedStyle(e).position !== "fixed") continue;
    const cs = getComputedStyle(e);
    const cap = Number.parseFloat(cs.getPropertyValue("--cap"));
    const parent = e.parentElement;
    if (isRole(cs) && (trims || !(parent && isRole(getComputedStyle(parent))))) {
      const lh = Number.parseFloat(cs.getPropertyValue("--lh"));
      add(text, `${cap}/${lh}/${cs.fontWeight}`, `${cap} / ${lh}`, e, cs, cap, lh);
      const gap = Math.round(Number.parseFloat(cs.getPropertyValue("--gap")) * 100) / 100;
      if (gap > 0) gaps.set(gap, (gaps.get(gap) ?? 0) + 1);
    } else if (e.matches(".ec-line, .api-sig, :not(pre) > code")) {
      const lh = Number.parseFloat(cs.lineHeight);
      const kind = e.matches("code") ? "inline" : "block";
      const size = Number.parseFloat(cs.fontSize);
      add(code, `${kind} ${size}/${cs.lineHeight}`, kind, e, cs, Number.NaN, lh / gridPx());
    }
  }
  const order = (a: Role, b: Role) => b.size - a.size || b.els.length - a.els.length;
  return { text: [...text.values()].sort(order), code: [...code.values()].sort(order), gaps };
}

function setHighlight(els: Element[]) {
  for (const e of document.querySelectorAll(`[${HIGHLIGHT}]`)) e.removeAttribute(HIGHLIGHT);
  for (const e of els) e.setAttribute(HIGHLIGHT, "");
}

function setBoxes(on: boolean) {
  for (const e of document.querySelectorAll(`[${BOX}]`)) e.removeAttribute(BOX);
  if (!on) return;
  for (const role of collectRoles().text) for (const e of role.els) e.setAttribute(BOX, "");
}

function setGrid(on: boolean) {
  root.toggleAttribute("data-grid", on);
  localStorage.setItem(GRID_KEY, on ? "1" : "");
}

export default defineToolbarApp({
  init(canvas, app) {
    const style = document.createElement("style");
    style.textContent = pageCss;
    document.head.append(style);

    setGrid(
      localStorage.getItem(GRID_KEY) === "1" || new URLSearchParams(location.search).has("grid"),
    );
    let boxes = localStorage.getItem(BOXES_KEY) === "1";
    window.addEventListener("keydown", (e) => {
      if (e.ctrlKey && e.key === "g") {
        e.preventDefault();
        setGrid(!root.hasAttribute("data-grid"));
        render();
      }
    });

    const win = document.createElement("astro-dev-toolbar-window");
    win.style.width = "min(760px, 100%)";
    win.style.maxHeight = "min(80vh, 760px)";
    canvas.append(win);
    const shadow = document.createElement("div");
    shadow.style.cssText = "display: flex; flex-direction: column; flex: 1; min-height: 0";
    win.append(shadow);
    const host = shadow.attachShadow({ mode: "open" });

    let filter = "";
    let usedOnly = true;
    let open = false;

    function render() {
      if (!open) return;
      const tokens = collectTokens().filter(
        (t) =>
          (!usedOnly || t.used) && (!filter || t.name.includes(filter) || t.value.includes(filter)),
      );
      const { text, code, gaps } = collectRoles();
      const theme = root.dataset.theme ?? "dark";
      const colors = tokens.filter((t) => t.px === undefined && CSS.supports("color", t.value));
      const lengths = tokens.filter((t) => t.px !== undefined);
      const fonts = tokens.filter(
        (t) => !colors.includes(t) && !lengths.includes(t) && /font/.test(t.name),
      );
      const other = tokens.filter(
        (t) => !colors.includes(t) && !lengths.includes(t) && !fonts.includes(t),
      );
      const loaded = [
        ...new Set(
          [...document.fonts]
            .filter((f) => f.status === "loaded")
            .map((f) => f.family.replaceAll('"', "")),
        ),
      ];
      const maxGap = Math.max(1, ...gaps.values());

      const roles = [...text, ...code];
      const roleRows = (list: Role[], isCode: boolean) =>
        list
          .map(
            (r) => `<tr data-role="${roles.indexOf(r)}">
              <td class="name">${esc(r.label)}</td>
              <td>${r.size.toFixed(2)}px</td>
              <td>${isCode ? units(r.lh * gridPx()) : `${(r.lh * gridPx()).toFixed(0)}px`}</td>
              <td>${esc(r.weight)}</td><td>${esc(r.family)}</td><td>${r.els.length}</td>
              <td class="sample">${esc(r.first.tagName.toLowerCase())} · ${esc((r.first.textContent ?? "").trim().slice(0, 40))}</td>
            </tr>`,
          )
          .join("");
      const tokenRows = (list: Token[], show: (t: Token) => string) =>
        list.length
          ? `<table><tbody>${list
              .map(
                (t) =>
                  `<tr data-token="${esc(t.name)}" title="Click to copy var(${esc(t.name)})"><td class="name">${esc(t.name)}</td><td>${show(t)}</td></tr>`,
              )
              .join("")}</tbody></table>`
          : `<p class="empty">None.</p>`;

      host.innerHTML = `<style>${panelCss}</style>
      <div class="panel">
        <header>
          <h1>Theme</h1>
          <span class="meta">${esc(theme)} · ${innerWidth}px wide · grid ${gridPx()}px</span>
        </header>
        <header>
          <label><input type="checkbox" id="grid" ${root.hasAttribute("data-grid") ? "checked" : ""}> Grid guide <span class="meta">(Ctrl+G)</span></label>
          <label><input type="checkbox" id="boxes" ${boxes ? "checked" : ""}> Text boxes</label>
          <label><input type="checkbox" id="used" ${usedOnly ? "checked" : ""}> Used on this page</label>
          <input type="search" id="filter" placeholder="Filter tokens" value="${esc(filter)}">
        </header>
        <div class="scroll">
          <section>
            <h2>Type roles · cap / line in grid units</h2>
            <table><thead><tr><th>Role</th><th>Size</th><th>Line</th><th>Weight</th><th>Family</th><th>Count</th><th>First</th></tr></thead>
            <tbody>${roleRows(text, false)}${roleRows(code, true)}</tbody></table>
          </section>
          <section>
            <h2>Gaps · baseline to next cap line</h2>
            <table><tbody>${[...gaps.entries()]
              .sort((a, b) => a[0] - b[0])
              .map(
                ([px, n]) =>
                  `<tr><td class="name">${units(px)}</td><td>${px}px</td><td><span class="bar" style="width:${Math.round((n / maxGap) * 160)}px"></span> ${n}</td></tr>`,
              )
              .join("")}</tbody></table>
          </section>
          <section><h2>Colors</h2>${tokenRows(colors, (t) => `<span class="swatch" style="background:${esc(t.value)}"></span> ${esc(t.value)}`)}</section>
          <section><h2>Lengths</h2>${tokenRows(lengths, (t) => `${t.px?.toFixed(2)}px · ${units(t.px ?? 0)} <span class="meta">${esc(t.value)}</span>`)}</section>
          <section><h2>Fonts</h2>${tokenRows(fonts, (t) => esc(t.value))}
            <p class="meta">Loaded: ${esc(loaded.join(", ") || "none")}</p></section>
          <section><h2>Other</h2>${tokenRows(other, (t) => esc(t.value))}</section>
        </div>
      </div>`;

      for (const [i, role] of roles.entries()) {
        const row = host.querySelector(`tr[data-role="${i}"]`);
        row?.addEventListener("mouseenter", () => setHighlight(role.els));
        row?.addEventListener("mouseleave", () => setHighlight([]));
        row?.addEventListener("click", () =>
          role.first.scrollIntoView({ block: "center", behavior: "smooth" }),
        );
      }
      for (const row of host.querySelectorAll<HTMLElement>("tr[data-token]")) {
        row.addEventListener("click", () =>
          navigator.clipboard.writeText(`var(${row.dataset.token})`),
        );
      }
      host.querySelector<HTMLInputElement>("#grid")?.addEventListener("change", (e) => {
        setGrid((e.currentTarget as HTMLInputElement).checked);
      });
      host.querySelector<HTMLInputElement>("#boxes")?.addEventListener("change", (e) => {
        boxes = (e.currentTarget as HTMLInputElement).checked;
        localStorage.setItem(BOXES_KEY, boxes ? "1" : "");
        setBoxes(boxes);
      });
      host.querySelector<HTMLInputElement>("#used")?.addEventListener("change", (e) => {
        usedOnly = (e.currentTarget as HTMLInputElement).checked;
        render();
      });
      const search = host.querySelector<HTMLInputElement>("#filter");
      search?.addEventListener("input", () => {
        filter = search.value.trim();
        render();
        const next = host.querySelector<HTMLInputElement>("#filter");
        next?.focus();
        next?.setSelectionRange(filter.length, filter.length);
      });
    }

    setBoxes(boxes);
    new MutationObserver(() => {
      setBoxes(boxes);
      render();
    }).observe(root, { attributes: true, attributeFilter: ["data-theme"] });
    addEventListener("resize", () => render());

    app.onToggled(({ state }) => {
      open = state;
      if (open) render();
      else setHighlight([]);
    });
  },
});
