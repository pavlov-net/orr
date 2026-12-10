import starlight from "@astrojs/starlight";
import { defineConfig } from "astro/config";
import starlightLinksValidator from "starlight-links-validator";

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
      customCss: ["./src/styles/api.css"],
      social: [{ icon: "github", label: "GitHub", href: "https://github.com/pavlov-net/orr" }],
      // Each group lists a folder of src/content/docs, so a new page needs no entry here.
      sidebar: [
        { label: "Getting started", items: [{ autogenerate: { directory: "start" } }] },
        { label: "Guides", items: [{ autogenerate: { directory: "guides" } }] },
        {
          label: "Contributing",
          collapsed: true,
          items: [{ autogenerate: { directory: "contributing" } }],
        },
        // src/rust-api.ts writes a page per crate, module and type under rust/.
        {
          label: "Rust API",
          collapsed: true,
          items: [{ autogenerate: { directory: "rust", collapsed: true } }],
        },
        // src/slang-api.ts writes a page per crate, module and type under slang/.
        {
          label: "Slang API",
          collapsed: true,
          items: [{ autogenerate: { directory: "slang", collapsed: true } }],
        },
      ],
    }),
  ],
});
