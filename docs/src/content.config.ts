import { defineCollection } from "astro:content";
import { docsLoader } from "@astrojs/starlight/loaders";
import { docsSchema } from "@astrojs/starlight/schema";
import { z } from "astro/zod";

export const collections = {
  docs: defineCollection({
    loader: docsLoader(),
    schema: docsSchema({
      // A wide image shown full width above the hero. Starlight's own hero image is cropped to a
      // square beside the title.
      extend: ({ image }) =>
        z.object({ cover: z.object({ file: image(), alt: z.string() }).optional() }),
    }),
  }),
};
