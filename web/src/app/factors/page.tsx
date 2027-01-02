import type { Metadata } from "next";

import { NotOpenYet } from "@/components/not-open-yet";
import { PageBody } from "@/components/page-body";
import { factorsPage } from "@/site/pages";

export const metadata: Metadata = { title: factorsPage.name, description: factorsPage.purpose };

export default function FactorsPage() {
  return (
    <PageBody page={factorsPage}>
      <NotOpenYet />
    </PageBody>
  );
}
