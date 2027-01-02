import { describe, expect, test } from "vitest";

import { findApi } from "@/server/api-address";

const HOST = "goldenhour-api-git-feat-26-web-base-some-team.vercel.app";

/** The environment of a deployment, with the API's preview as Vercel lists it. */
function deployed(host: string | undefined, name = "goldenhour-api", environment = "preview") {
  return {
    VERCEL: "1",
    VERCEL_ENV: environment,
    VERCEL_RELATED_PROJECTS: JSON.stringify([
      { project: { id: "prj_invented", name }, production: {}, preview: { branch: host } },
    ]),
  };
}

describe("on Vercel", () => {
  test("a preview calls the API's preview of the same branch, which is locked", () => {
    expect(findApi(deployed(HOST))).toEqual({ origin: `https://${HOST}`, locked: true });
  });

  test.each([
    "goldenhour-api.vercel.app",
    "evil.example",
    "goldenhour-api-git-x.vercel.app.evil.example",
    "goldenhour-api-git-x.evil.example/.vercel.app",
    "evil.example/goldenhour-api-git-x.vercel.app",
    "user@goldenhour-api-git-x.vercel.app",
    "goldenhour-api-git-x.vercel.app:8443",
    "",
    undefined,
  ])("the address %j is not a preview of the API", (host) => {
    expect(findApi(deployed(host))).toBeNull();
  });

  test("another project is not the API", () => {
    expect(findApi(deployed(HOST, "another-project"))).toBeNull();
  });

  test("a production deployment has no API before the site is public", () => {
    expect(findApi(deployed(HOST, "goldenhour-api", "production"))).toBeNull();
  });

  test.each([undefined, "", "not JSON", "{}", "[{}]"])("the list %j names no API", (listed) => {
    const environment = { VERCEL: "1", VERCEL_ENV: "preview", VERCEL_RELATED_PROJECTS: listed };
    expect(findApi(environment)).toBeNull();
  });

  test("the address for this computer is ignored", () => {
    const environment = { ...deployed(undefined), GOLDENHOUR_API_ORIGIN: "http://127.0.0.1:8000" };
    expect(findApi(environment)).toBeNull();
  });
});

describe("on this computer", () => {
  test("the API is the one that `make api` runs", () => {
    expect(findApi({})).toEqual({ origin: "http://127.0.0.1:8000", locked: false });
  });

  test("another port can be chosen", () => {
    expect(findApi({ GOLDENHOUR_API_ORIGIN: "http://localhost:8100" })).toEqual({
      origin: "http://localhost:8100",
      locked: false,
    });
  });

  test.each(["https://evil.example", "http://127.0.0.1.evil.example:80", "http://127.0.0.1", "x"])(
    "%s is not on this computer",
    (origin) => {
      expect(findApi({ GOLDENHOUR_API_ORIGIN: origin })).toBeNull();
    },
  );
});
