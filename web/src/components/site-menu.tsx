"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

import { sitePages } from "@/site/pages";

/** The links to the pages. The current one is underlined, and announced as the current page. */
export function SiteMenu() {
  const path = usePathname();
  return (
    <nav aria-label="Pages">
      <ul className="flex flex-wrap gap-x-5">
        {sitePages.map(({ href, name }) => (
          <li key={href}>
            <Link
              href={href}
              aria-current={path === href ? "page" : undefined}
              className="inline-block border-b-4 border-transparent py-1 text-base hover:border-sign-text aria-[current=page]:border-route"
            >
              {name}
            </Link>
          </li>
        ))}
      </ul>
    </nav>
  );
}
