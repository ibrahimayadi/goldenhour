import type { NextConfig } from "next";

// What a page of this site may load and contact: itself, and nothing else. Even a script that got
// into a page could send nothing to another address (`connect-src`). Next.js writes small scripts
// into its pages, hence 'unsafe-inline': the alternative would build every page anew for each
// visit (ADR-0036).
const contentSecurityPolicy = [
  "default-src 'self'",
  "script-src 'self' 'unsafe-inline'",
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' data:",
  "font-src 'self'",
  "connect-src 'self'",
  "object-src 'none'",
  "base-uri 'none'",
  "form-action 'self'",
  "frame-ancestors 'none'",
].join("; ");

const securityHeaders = [
  { key: "X-Content-Type-Options", value: "nosniff" },
  { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
  { key: "Permissions-Policy", value: "camera=(), geolocation=(), microphone=()" },
  { key: "Cross-Origin-Opener-Policy", value: "same-origin" },
];
// The development server needs more than the policy allows, such as `eval`.
if (process.env.NODE_ENV === "production") {
  securityHeaders.push({ key: "Content-Security-Policy", value: contentSecurityPolicy });
}

const nextConfig: NextConfig = {
  // The development server would add a file of its own instructions for AI tools to the repository.
  agentRules: false,
  experimental: { agentUpgrade: false },
  poweredByHeader: false,
  typedRoutes: true,
  headers: () => Promise.resolve([{ source: "/:path*", headers: securityHeaders }]),
};

export default nextConfig;
