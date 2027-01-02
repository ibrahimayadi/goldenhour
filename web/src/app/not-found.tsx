import type { Metadata } from "next";
import Link from "next/link";

export const metadata: Metadata = { title: "Page not found" };

export default function NotFound() {
  return (
    <div className="mx-auto max-w-6xl px-4 py-12 sm:px-6 sm:py-16">
      <h1 className="text-display font-extrabold tracking-tight">No such page</h1>
      <p className="mt-5 max-w-[60ch] text-xl leading-relaxed">
        The address may be mistyped, or the page may have moved. Pick a page in the menu, or{" "}
        <Link href="/" className="prose-link">
          go back to the start
        </Link>
        .
      </p>
    </div>
  );
}
