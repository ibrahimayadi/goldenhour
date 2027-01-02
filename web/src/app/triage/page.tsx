import type { Metadata } from "next";

import { ModelStatus } from "@/components/model-status";
import { NotOpenYet } from "@/components/not-open-yet";
import { PageBody } from "@/components/page-body";
import { triagePage } from "@/site/pages";

export const metadata: Metadata = { title: triagePage.name, description: triagePage.purpose };

export default function TriagePage() {
  return (
    <PageBody page={triagePage}>
      <NotOpenYet />
      <ModelStatus />
    </PageBody>
  );
}
