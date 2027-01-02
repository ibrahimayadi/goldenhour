import Link from "next/link";

import { SiteMenu } from "./site-menu";

export function SiteHeader() {
  return (
    <header className="on-sign bg-sign text-sign-text">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-x-8 gap-y-2 px-4 py-4 sm:px-6">
        <Link href="/" className="text-2xl leading-none font-extrabold tracking-tight">
          GoldenHour
        </Link>
        <SiteMenu />
      </div>
    </header>
  );
}
