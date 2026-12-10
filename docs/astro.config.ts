import starlight from "@astrojs/starlight";
import { defineConfig } from "astro/config";
import starlightLinksValidator from "starlight-links-validator";

// GitHub Pages serves the repository's site under its name.
const base = "/orr";

export default defineConfig({
  site: "https://pavlov-net.github.io",
  base,
  // rustdoc writes no page listing the crates, so its folder opens the orr crate.
  // Astro doesn't put the base in front of a redirect's target.
  redirects: { "/rust": `${base}/rust/orr/` },
  integrations: [
    starlight({
      // The rustdoc under rust/ is added after the build, so its links can't be checked here.
      plugins: [starlightLinksValidator({ exclude: [`${base}/rust/**`] })],
      title: "orr",
      social: [{ icon: "github", label: "GitHub", href: "https://github.com/pavlov-net/orr" }],
      editLink: { baseUrl: "https://github.com/pavlov-net/orr/edit/main/docs/" },
      // Each group lists a folder of src/content/docs, so a new page needs no entry here.
      sidebar: [
        { label: "Getting started", items: [{ autogenerate: { directory: "start" } }] },
        { label: "Guides", items: [{ autogenerate: { directory: "guides" } }] },
        { label: "Contributing", items: [{ autogenerate: { directory: "contributing" } }] },
        // CI publishes the published crates' rustdoc under rust/.
        { label: "Rust API", link: "/rust/" },
      ],
    }),
  ],
});
