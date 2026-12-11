import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";
import type { AstroIntegration } from "astro";
import { lucideIcons } from "./lucide.ts";

// Starlight has no option for its icon set: every icon comes from one internal map of names to SVG
// children. The Markdown pipeline (asides, heading links) reads it in Node; components read the
// copy Vite bundles. This draws both from Lucide.

// Node's require shares the module instances Starlight's Markdown pipeline uses; the module runner
// that loads this config would give it copies of its own. Starlight's package exports don't include
// the icon modules, so they're found beside a file it does export.
const require = createRequire(import.meta.url);
const starlight = new URL(
  "..",
  pathToFileURL(require.resolve("@astrojs/starlight/style/markdown.css")),
);
const iconsModule = fileURLToPath(new URL("components-internals/Icons.js", starlight));
const markdownIconModule = fileURLToPath(new URL("integrations/markdown-icon.js", starlight));
const lucideModule = fileURLToPath(new URL("./lucide.ts", import.meta.url));
// Vite names modules by path with forward slashes, Windows included.
const vitePath = (path: string) => path.replaceAll("\\", "/");

export function lucideStarlightIcons(): AstroIntegration {
  return {
    name: "lucide-starlight-icons",
    hooks: {
      "astro:config:setup": ({ updateConfig }) => {
        const { BuiltInIcons, Icons } = require(iconsModule);
        const { headingLinkIconChildren, parseIconChildren } = require(markdownIconModule);
        Object.assign(BuiltInIcons, lucideIcons);
        Object.assign(Icons, lucideIcons);
        // Heading links parse their icon once, when the module loads.
        headingLinkIconChildren.splice(
          0,
          headingLinkIconChildren.length,
          ...parseIconChildren(lucideIcons["link-alt"]),
        );

        updateConfig({
          vite: {
            plugins: [
              {
                name: "lucide-starlight-icons",
                transform(code, id) {
                  if (vitePath(iconsModule) !== id.split("?")[0]) return;
                  return `${code}
import { lucideIcons as lucide$ } from ${JSON.stringify(vitePath(lucideModule))};
Object.assign(BuiltInIcons, lucide$);
Object.assign(Icons, lucide$);
`;
                },
              },
            ],
          },
        });
      },
    },
  };
}
