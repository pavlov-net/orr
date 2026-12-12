import { defineHastPlugin } from "satteri";

/** A path from the site's root, such as `/guides/scenes/`, but not a `//host/` URL. */
export const rooted = (url: string): boolean => /^\/(?!\/)/.test(url);

/** Puts `base` in front of the paths from the site's root in HTML's href and src attributes. */
export const rebaseHtml = (html: string, base: string): string =>
  html.replaceAll(/(\s(?:href|src)=["'])\/(?!\/)/g, `$1${base}/`);

/**
 * Pages link from the site's root, as `/guides/scenes/`, and Astro leaves Markdown's links as they
 * are. A build in a version's folder (src/versions.ts) puts the folder in front of each: in links,
 * in the raw HTML of the API pages, and in the hero's front matter links, which
 * starlight-links-validator checks from here, after this plugin (the hero adds the folder itself).
 */
export const basePaths = (base: string) =>
  defineHastPlugin({
    name: "orr-base",
    before(_root, ctx) {
      const hero = (ctx.data.astro?.frontmatter as { hero?: { actions?: { link: string }[] } })
        ?.hero;
      for (const action of hero?.actions ?? [])
        if (rooted(action.link)) action.link = base + action.link;
    },
    element: {
      filter: ["a"],
      visit(node, ctx) {
        const href = node.properties?.["href"];
        if (typeof href === "string" && rooted(href)) ctx.setProperty(node, "href", base + href);
      },
    },
    raw(node, ctx) {
      const value = rebaseHtml(node.value, base);
      if (value !== node.value) ctx.setField(node, "value", value);
    },
  });
