/** A sidebar group that lists one folder of src/content/docs. */
export interface Section {
  label: string;
  directory: string;
  collapsed: boolean;
  /** A generated API reference, of which llms.txt lists only the top pages. */
  reference: boolean;
}

export const sections: Section[] = [
  { label: "Getting started", directory: "start", collapsed: false, reference: false },
  { label: "Guides", directory: "guides", collapsed: false, reference: false },
  { label: "Contributing", directory: "contributing", collapsed: true, reference: false },
  // src/rust-api.ts writes rust/ and src/slang-api.ts writes slang/.
  { label: "Rust API", directory: "rust", collapsed: true, reference: true },
  { label: "Slang API", directory: "slang", collapsed: true, reference: true },
];

export const sidebar = sections.map(({ label, directory, collapsed }) => ({
  label,
  collapsed,
  items: [{ autogenerate: { directory, collapsed } }],
}));
