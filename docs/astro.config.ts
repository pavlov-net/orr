import starlight from "@astrojs/starlight";
import { defineConfig } from "astro/config";
import starlightLinksValidator from "starlight-links-validator";

export default defineConfig({
  site: "https://orr.graphics",
  // rustdoc writes no page listing the crates, so its folder opens the orr crate.
  redirects: {
    "/rust": "/rust/orr/",
    "/start/build": "/start/setup/",
    "/start/your-crate": "/start/your-app/",
    "/guides/linking": "/guides/sky-and-environment/",
  },
  integrations: [
    starlight({
      // The rustdoc under rust/ is added after the build, so its links can't be checked here.
      plugins: [starlightLinksValidator({ exclude: ["/rust/**"] })],
      title: "orr",
      social: [{ icon: "github", label: "GitHub", href: "https://github.com/pavlov-net/orr" }],
      editLink: { baseUrl: "https://github.com/pavlov-net/orr/edit/main/docs/" },
      // Each group lists a folder of src/content/docs, so a new page needs no entry here.
      sidebar: [
        { label: "Getting started", items: [{ autogenerate: { directory: "start" } }] },
        { label: "Guides", items: [{ autogenerate: { directory: "guides" } }] },
        // CI publishes the published crates' rustdoc under rust/.
        { label: "Rust API", link: "/rust/" },
      ],
    }),
  ],
});
