import { getIconData, iconToHTML, iconToSVG } from "@iconify/utils";
import { icons } from "@iconify-json/lucide";

// Starlight's interface icons, drawn from Lucide (ISC), whose 2px round strokes on a 24px grid
// match Inter's stems at text sizes. Brand and file-type marks keep Starlight's own drawings.
const starlightToLucide = {
  "up-caret": "chevron-up",
  "down-caret": "chevron-down",
  "right-caret": "chevron-right",
  "left-caret": "chevron-left",
  "up-arrow": "arrow-up",
  "down-arrow": "arrow-down",
  "right-arrow": "arrow-right",
  "left-arrow": "arrow-left",
  bars: "menu",
  translate: "languages",
  pencil: "pencil",
  pen: "pen-line",
  document: "file-text",
  "add-document": "file-plus",
  setting: "settings",
  link: "link",
  "link-alt": "link",
  external: "external-link",
  download: "download",
  "cloud-download": "cloud-download",
  moon: "moon",
  sun: "sun",
  clock: "clock",
  laptop: "laptop",
  desktop: "monitor",
  "mobile-android": "smartphone",
  window: "app-window",
  database: "database",
  server: "server",
  "code-branch": "git-branch",
  "open-book": "book-open",
  notes: "notebook-text",
  information: "info",
  magnifier: "search",
  "forward-slash": "slash",
  close: "x",
  error: "octagon-alert",
  warning: "triangle-alert",
  "approve-check-circle": "circle-check",
  "approve-check": "check",
  "question-circle": "circle-help",
  question: "circle-help",
  // Starlight draws its tip asides with this name. A tip is advice, so it's a lightbulb.
  rocket: "lightbulb",
  star: "star",
  puzzle: "puzzle",
  "list-format": "list",
  analytics: "chart-line",
  random: "shuffle",
  padlock: "lock",
  comment: "message-square",
  "comment-alt": "message-square-text",
  heart: "heart",
  rss: "rss",
  email: "mail",
  phone: "phone",
} as const;

// Lucide icons offered under their own names, for pages that need one Starlight has no name for.
const extraLucide = ["cpu", "file-code"] as const;

function lucide(name: string) {
  const data = getIconData(icons, name);
  if (!data) throw new Error(`Lucide has no icon named ${name}`);
  return iconToSVG(data);
}

/** SVG children for Starlight's icon names and the extra Lucide names, for a 24 by 24 icon box. */
export const lucideIcons: Record<string, string> = Object.fromEntries([
  ...Object.entries(starlightToLucide).map(([starlight, name]) => [starlight, lucide(name).body]),
  ...extraLucide.map((name) => [name, lucide(name).body]),
]);

/**
 * A Lucide icon as a CSS url(), for use as a mask image. A stroke width other than Lucide's 2, in
 * the icon's 24 units, matches the icon to the stems of the text beside it.
 */
export function lucideMaskUrl(name: string, strokeWidth = 2): string {
  const { attributes } = lucide(name);
  const body = lucide(name).body.replaceAll('stroke-width="2"', `stroke-width="${strokeWidth}"`);
  const svg = iconToHTML(body, { ...attributes, width: "24", height: "24" });
  return `url("data:image/svg+xml,${encodeURIComponent(svg)}")`;
}
