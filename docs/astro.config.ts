import starlight from "@astrojs/starlight";
import { defineConfig } from "astro/config";
import starlightLinksValidator from "starlight-links-validator";
import { sidebar } from "./src/sidebar.ts";

export default defineConfig({
  site: "https://orr.graphics",
  redirects: {
    "/start/build": "/start/setup/",
    "/start/your-crate": "/start/your-app/",
    "/guides/linking": "/guides/sky-and-environment/",
  },
  integrations: [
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
        // Shiki has no Slang grammar. Slang keeps HLSL's syntax, so HLSL's highlights it.
        shiki: { langAlias: { slang: "hlsl" } },
        // GitHub sets code blocks on its muted background rather than the page's.
        styleOverrides: { codeBackground: "var(--sl-color-gray-6)" },
      },
      components: { Hero: "./src/components/Hero.astro" },
      customCss: [
        "@fontsource-variable/inter/opsz.css",
        "@fontsource-variable/inter/opsz-italic.css",
        "./src/styles/site.css",
        "./src/styles/api.css",
      ],
      social: [{ icon: "github", label: "GitHub", href: "https://github.com/pavlov-net/orr" }],
      sidebar,
    }),
  ],
});
