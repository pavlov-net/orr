import type { APIRoute } from "astro";
import sharp from "sharp";
import logo from "../assets/logo-dark.svg?raw";
import { card } from "../card.ts";

const logoWidth = 720;

/**
 * The picture sites show beside a link to any page: the logo on the dark theme's background. A PNG,
 * since X takes no SVG.
 */
export const GET: APIRoute = async () => {
  const drawn = await sharp(Buffer.from(logo), { density: 300 })
    .resize({ width: logoWidth })
    .toBuffer();
  const png = await sharp({ create: { ...card, channels: 3, background: "#0d1117" } })
    .composite([{ input: drawn }])
    .png()
    .toBuffer();
  return new Response(new Uint8Array(png), { headers: { "content-type": "image/png" } });
};
