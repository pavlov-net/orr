/**
 * Where each build of the site is published. orr.graphics serves each from a folder of its own:
 * main's from /main/, and a release's from the folder of the releases Cargo counts as compatible
 * with it: /v1/ for 1.x, /v0-2/ for 0.2.x and /v0-0-3/ for 0.0.3 alone. A later patch replaces its
 * folder's build. The names hold no dot because the site's styles tell an API member's link by the
 * dot in its anchor, as in `#method.new`. worker/index.ts serves the folders, and redirects the
 * site's other paths to the latest release.
 */

/** The folder of `main` or of a release's version, such as 0.2.1. */
export function folder(version: string): string {
  if (version === "main") return version;
  const match = /^(\d+)\.(\d+)\.(\d+)$/.exec(version);
  if (!match) throw new Error(`version ${version} is neither main nor a release such as 0.2.1`);
  const [, major, minor, patch] = match;
  if (major !== "0") return `v${major}`;
  return minor !== "0" ? `v0-${minor}` : `v0-0-${patch}`;
}

/** versions.json, at the top of the bucket, which the version menu and the worker read. */
export interface Versions {
  /** The release folders, newest first. */
  releases: string[];
}

/** The folder the site's other paths lead to: the newest release's, or main's before the first. */
export const latest = (versions: Versions): string => versions.releases[0] ?? "main";

/** How the version menu names a folder: main, 1, 0.2 or 0.0.3. */
export const label = (name: string): string =>
  name === "main" ? name : name.slice(1).replaceAll("-", ".");
