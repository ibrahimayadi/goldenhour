import type { Route } from "next";

/** One page of the site. Its name is the same in the menu, on the signs and in its heading. */
export interface SitePage {
  href: Route;
  name: string;
  /** One sentence: what the page is for. */
  purpose: string;
}

export const triagePage: SitePage = {
  href: "/triage",
  name: "Triage simulator",
  purpose:
    "Describe a collision as a first caller would, and see the risk that the model estimates, its priority level and what weighed most in the answer.",
};

export const mapPage: SitePage = {
  href: "/map",
  name: "Severity map",
  purpose:
    "See where in Great Britain collisions were recorded as more severe than the model expected, and where there are too few of them to say.",
};

export const resultsPage: SitePage = {
  href: "/results",
  name: "Results",
  purpose:
    "Check how well the model did on collisions that it had never seen, next to a simple rule, with the results that are not in its favour.",
};

export const factorsPage: SitePage = {
  href: "/factors",
  name: "Severity factors",
  purpose:
    "Read which circumstances raise or lower the model's estimate. They explain the model. They do not say what causes severe collisions.",
};

export const methodPage: SitePage = {
  href: "/method",
  name: "Method",
  purpose:
    "Follow how the model was built and tested, what its data leave out, and what it must not be used for.",
};

export const sitePages: readonly SitePage[] = [
  triagePage,
  mapPage,
  resultsPage,
  factorsPage,
  methodPage,
];
