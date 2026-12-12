import { defineHastPlugin } from "satteri";

/** A path from the site's root, such as `/guides/scenes/`, but not a `//host/` URL. */
export const rooted = (url: string): boolean => /^\/(?!\/)/.test(url);

/** Puts `base` in front of the paths from the site's root in HTML's href and src attributes. */
export const rebaseHtml = (html: string, base: string): string =>
  html.replaceAll(/(\s(?:href|src)=["'])\/(?!\/)/g, `$1${base}/`);

/**
 * Puts `base` in front of the paths from the site's root in a page's Markdown source: inline links
 * and images, reference definitions such as `[x]: /rust/orr/`, and raw HTML.
 */
export const rebaseMarkdown = (body: string, base: string): string =>
  rebaseHtml(
    body
      .replaceAll(/\]\(\/(?!\/)/g, `](${base}/`)
      .replaceAll(/^( {0,3}\[[^\]\n]+\]:[ \t]*<?)\/(?!\/)/gm, `$1${base}/`),
    base,
  );

/**
 * Pages link from the site's root, as `/guides/scenes/`, and Astro leaves Markdown's links as they
 * are. A build in a version's folder (src/versions.ts) puts the folder in front of each: in links
 * and images, in the raw HTML of the API pages, and in the hero's front matter links, which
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
      filter: ["a", "img"],
      visit(node, ctx) {
        const name = node.tagName === "a" ? "href" : "src";
        const url = node.properties?.[name];
        if (typeof url === "string" && rooted(url)) ctx.setProperty(node, name, base + url);
      },
    },
    raw(node, ctx) {
      const value = rebaseHtml(node.value, base);
      if (value !== node.value) ctx.setField(node, "value", value);
    },
  });
