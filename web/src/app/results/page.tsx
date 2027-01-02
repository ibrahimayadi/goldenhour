import type { Metadata } from "next";

import { NotOpenYet } from "@/components/not-open-yet";
import { PageBody } from "@/components/page-body";
import { resultsPage } from "@/site/pages";

export const metadata: Metadata = { title: resultsPage.name, description: resultsPage.purpose };

export default function ResultsPage() {
  return (
    <PageBody page={resultsPage}>
      <NotOpenYet />
    </PageBody>
  );
}
