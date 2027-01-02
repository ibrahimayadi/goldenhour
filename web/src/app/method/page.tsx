import type { Metadata } from "next";

import { NotOpenYet } from "@/components/not-open-yet";
import { PageBody } from "@/components/page-body";
import { methodPage } from "@/site/pages";

export const metadata: Metadata = { title: methodPage.name, description: methodPage.purpose };

export default function MethodPage() {
  return (
    <PageBody page={methodPage}>
      <NotOpenYet />
    </PageBody>
  );
}
