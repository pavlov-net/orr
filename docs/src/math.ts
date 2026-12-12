/**
 * Math in the docs: `$...$` inline and `$$...$$` on its own lines, in TeX, as doc comments write
 * it. Sätteri parses it into code elements marked `math-inline` or `math-display`; this plugin
 * renders each as MathML with Temml at build time, which browsers lay out natively in Noto Sans
 * Math (src/fonts.ts). TeX that doesn't parse fails the build.
 */
import { defineHastPlugin } from "satteri";
import temml from "temml";

const classes = (node: { properties?: Record<string, unknown> }): unknown[] => {
  const c = node.properties?.className;
  return Array.isArray(c) ? c : [];
};

export const math = defineHastPlugin({
  name: "orr-math",
  element: {
    filter: ["code"],
    visit(node, ctx) {
      const kind = classes(node);
      const display = kind.includes("math-display");
      if (!display && !kind.includes("math-inline")) return;
      const tex = ctx.textContent(node);
      const where = ctx.fileURL?.pathname ?? "a page";
      let mathml: string;
      try {
        mathml = temml.renderToString(tex, {
          displayMode: display,
          annotate: true,
          throwOnError: true,
        });
      } catch (e) {
        throw new Error(`${where}: math \`${tex}\`: ${(e as Error).message}`);
      }
      // A display formula's code sits in a pre of its own, which it replaces whole.
      ctx.replaceNode(display ? ctx.parent(node) : node, { type: "raw", value: mathml });
    },
  },
});
