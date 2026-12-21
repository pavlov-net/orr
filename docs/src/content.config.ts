import { defineCollection } from "astro:content";
import { docsLoader } from "@astrojs/starlight/loaders";
import { docsSchema } from "@astrojs/starlight/schema";
import { z } from "astro/zod";

export const collections = {
  docs: defineCollection({
    loader: docsLoader(),
    schema: docsSchema({
      // The responsive cover image also serves as the still for a looping video.
      extend: ({ image }) =>
        z.object({
          cover: z
            .object({ file: image(), alt: z.string(), video: z.string().optional() })
            .optional(),
        }),
    }),
  }),
};
