import { readFileSync } from "node:fs";
import { satteri } from "@astrojs/markdown-satteri";
import starlight from "@astrojs/starlight";
import { defineConfig } from "astro/config";
import starlightLinksValidator from "starlight-links-validator";
import { basePaths } from "./src/base.ts";
import { card } from "./src/card.ts";
import { lucideStarlightIcons } from "./src/icons/integration.ts";
import { lucideMaskUrl } from "./src/icons/lucide.ts";
import { math } from "./src/math.ts";
import { sidebar } from "./src/sidebar.ts";
import { folder } from "./src/versions.ts";

// CI names the version it builds, `main` or a release such as 0.2.1, and the site is built into that
// version's folder (src/versions.ts). Without it, as in `bun run dev`, the site is at the root.
const version = process.env["ORR_DOCS_VERSION"];
const base = version ? `/${folder(version)}` : "";

// Shiki has no Slang grammar, so code uses the one from Slang's own editor extension.
const grammar = new URL(
  "./node_modules/slang-vscode-extension/syntaxes/slang.tmLanguage.json",
  import.meta.url,
);
const slang = JSON.parse(readFileSync(grammar, "utf8"));

const site = "https://orr.graphics";

export default defineConfig({
  // `### text {#id}` gives a heading its own id: the API pages' member anchors, such as `method.new`.
  // `$...$` and `$$...$$` are TeX, rendered as MathML.
  markdown: {
    processor: satteri({
      features: { headingAttributes: true, math: true },
      hastPlugins: base ? [math, basePaths(base)] : [math],
    }),
  },
  site,
  ...(base && { base }),
  // Astro puts the base in front of each old path, but not of where it goes.
  redirects: {
    "/start/build": `${base}/start/setup/`,
    "/start/your-crate": `${base}/start/your-app/`,
    "/guides/linking": `${base}/guides/sky-and-environment/`,
  },
  integrations: [
    lucideStarlightIcons(),
    // In `astro dev`, the toolbar's Theme app; ?grid in the URL or Ctrl+G draws the baseline grid.
    {
      name: "theme-debug",
      hooks: {
        "astro:config:setup": ({ addDevToolbarApp }) => {
          addDevToolbarApp({
            id: "theme-debug",
            name: "Theme",
            icon: "grid",
            entrypoint: new URL("./src/dev/theme-debug.ts", import.meta.url),
          });
        },
      },
    },
    starlight({
      plugins: [starlightLinksValidator()],
      title: "orr",
      logo: {
        light: "./src/assets/logo-light.svg",
        dark: "./src/assets/logo-dark.svg",
        replacesTitle: true,
      },
      expressiveCode: {
        themes: ["github-dark-default", "github-light-default"],
        shiki: { langs: [{ ...slang, name: "slang" }] },
        styleOverrides: {
          // GitHub sets code blocks on its muted background rather than the page's.
          codeBackground: "var(--sl-color-gray-6)",
          // Lines, padding and frame on the 4px grid (src/styles/type.css draws the hairline).
          codeFontSize: "0.875rem",
          codeLineHeight: "1.25rem",
          codePaddingBlock: "1rem",
          uiFontSize: "0.8125rem",
          uiLineHeight: "1.5rem",
          borderWidth: "0px",
          borderRadius: "var(--radius)",
          frames: {
            copyIcon: lucideMaskUrl("copy"),
            // Code sits flat on the page, outlined by its hairline alone.
            frameBoxShadowCssValue: "none",
            // A terminal is set on the same surface as other code.
            terminalBackground: "var(--sl-color-gray-6)",
            // "Copied" is a neutral note, not a success state: it takes a raised neutral surface.
            tooltipSuccessBackground: "var(--sl-color-gray-5)",
            tooltipSuccessForeground: "var(--sl-color-white)",
          },
        },
      },
      components: {
        Hero: "./src/components/Hero.astro",
        LanguageSelect: "./src/components/VersionSelect.astro",
        Search: "./src/components/Search.astro",
      },
      head: [
        // The picture sites show beside a link to a page, which they only take from a full URL.
        ...Object.entries({
          "og:image": `${site}${base}/card.png`,
          "og:image:width": `${card.width}`,
          "og:image:height": `${card.height}`,
          "og:image:alt": "The orr logo",
        }).map(([property, content]) => ({ tag: "meta" as const, attrs: { property, content } })),
        // The fonts, which `bun run fonts` copies into public/fonts.
        { tag: "link", attrs: { rel: "stylesheet", href: `${base}/fonts/fonts.css` } },
        ...["inter-latin-opsz-normal", "geist-mono-wght-normal"].map((font) => ({
          tag: "link" as const,
          attrs: {
            rel: "preload",
            href: `${base}/fonts/${font}.woff2`,
            as: "font",
            type: "font/woff2",
            crossorigin: true,
          },
        })),
        // The search dialog's icons, as masks for src/styles/search.css. Each stroke is a stem of
        // Inter at the weight of the text beside it, in the icon's 24 units: 2.11 at 400, 2.58 at 500.
        {
          tag: "style",
          content: `:root { --icon-search: ${lucideMaskUrl("search", 2.11)}; --icon-clear: ${lucideMaskUrl("x", 2.11)}; --icon-page: ${lucideMaskUrl("file-text", 2.58)}; }`,
        },
      ],
      customCss: [
        "./src/styles/site.css",
        "./src/styles/type.css",
        "./src/styles/api.css",
        "./src/styles/search.css",
      ],
      social: [
        { icon: "github", label: "GitHub", href: "https://github.com/pavlov-net/orr" },
        { icon: "discord", label: "Discord", href: "https://discord.orr.graphics" },
      ],
      sidebar,
    }),
  ],
});
