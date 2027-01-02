import "./globals.css";

import type { Metadata, Viewport } from "next";
import localFont from "next/font/local";
import type { ReactNode } from "react";

import { Notice } from "@/components/notice";
import { SiteFooter } from "@/components/site-footer";
import { SiteHeader } from "@/components/site-header";

// Made by the Braille Institute so that letters are not mistaken for one another. It is served by
// this site: no visitor's browser contacts a font service.
const atkinson = localFont({
  src: "../../node_modules/@fontsource-variable/atkinson-hyperlegible-next/files/atkinson-hyperlegible-next-latin-wght-normal.woff2",
  variable: "--font-atkinson",
  weight: "200 800",
  display: "swap",
});

export const metadata: Metadata = {
  title: { default: "GoldenHour", template: "%s | GoldenHour" },
  description:
    "A research prototype that estimates, at the first call, the probability that a road collision in Great Britain is fatal or serious.",
};

export const viewport: Viewport = { colorScheme: "light dark", themeColor: "#00563c" };

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en-GB" className={atkinson.variable}>
      <body className="flex min-h-dvh flex-col">
        <a
          href="#content"
          className="sr-only bg-paper p-3 focus:not-sr-only focus:absolute focus:z-10"
        >
          Skip to the content
        </a>
        <Notice />
        <SiteHeader />
        <main id="content" tabIndex={-1} className="grow outline-none">
          {children}
        </main>
        <SiteFooter />
      </body>
    </html>
  );
}
