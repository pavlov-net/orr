import type { APIRoute } from "astro";
import { base, bySection, home, markdownPath, type Page, pages } from "../llms.ts";

export const GET: APIRoute = async ({ site }) => {
  const all = await pages();
  const url = (path: string) => new URL(path, site).href;
  const { description } = home(all).data;
  const lines = [
    "# orr",
    "",
    ...(description ? [`> ${description}`, ""] : []),
    `Each page is also served as Markdown: replace the trailing slash of its path with \`.md\`, as in ${url(`${base}/guides/scenes.md`)}, or use ${url(`${base}/index.md`)} for the home page. Links inside the pages use site paths such as \`${base}/guides/scenes/\`, which convert the same way.`,
  ];
  for (const { section, pages } of bySection(all)) {
    // A reference lists its index and the pages one folder down, which link the rest.
    const top = (p: Page) => !p.id.slice(section.directory.length + 1).includes("/");
    const listed = section.reference ? pages.filter(top) : pages;
    lines.push("", `## ${section.label}`, "");
    for (const page of listed) {
      const { title, description } = page.data;
      lines.push(
        `- [${title}](${url(markdownPath(page))})${description ? `: ${description}` : ""}`,
      );
    }
  }
  return new Response(`${lines.join("\n")}\n`);
};
