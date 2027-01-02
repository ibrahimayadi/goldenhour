import Link from "next/link";

import { sitePages } from "@/site/pages";

/** The pages as the arms of a signpost: each arm is a link, and points to where it goes. */
export function Signpost() {
  return (
    <nav aria-label="Start here" className="on-sign relative">
      <div
        aria-hidden="true"
        className="absolute top-2 -bottom-10 left-8 hidden w-3 bg-post lg:block"
      />
      <ul className="relative grid gap-3">
        {sitePages.map(({ href, name }) => (
          <li key={href} className="w-fit min-w-[17rem]">
            <Link href={href} className="flag-link group relative block">
              <span aria-hidden="true" className="flag-plate" />
              <span className="relative block py-4 pr-14 pl-6 text-2xl leading-tight font-semibold text-sign-text group-hover:text-route">
                {name}
              </span>
            </Link>
          </li>
        ))}
      </ul>
    </nav>
  );
}
