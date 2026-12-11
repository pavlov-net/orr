import type { APIRoute, GetStaticPaths } from "astro";
import { markdown, type Page, pages } from "../llms.ts";

export const getStaticPaths = (async () =>
  (await pages()).map((page) => ({
    params: { slug: page.id },
    props: { page },
  }))) satisfies GetStaticPaths;

export const GET: APIRoute<{ page: Page }> = ({ props }) => new Response(markdown(props.page));
