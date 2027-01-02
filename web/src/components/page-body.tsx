import type { ReactNode } from "react";

import type { SitePage } from "@/site/pages";

/** The frame of every page but the first: its name, what it is for, then its content. */
export function PageBody({ page, children }: { page: SitePage; children: ReactNode }) {
  return (
    <div className="mx-auto max-w-6xl px-4 py-12 sm:px-6 sm:py-16">
      <h1 className="text-display font-extrabold tracking-tight">{page.name}</h1>
      <p className="mt-5 max-w-[60ch] text-xl leading-relaxed text-quiet">{page.purpose}</p>
      <div className="mt-10 grid justify-items-start gap-12">{children}</div>
    </div>
  );
}
