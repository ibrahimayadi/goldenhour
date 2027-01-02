import type { Metadata } from "next";

import { NotOpenYet } from "@/components/not-open-yet";
import { PageBody } from "@/components/page-body";
import { mapPage } from "@/site/pages";

export const metadata: Metadata = { title: mapPage.name, description: mapPage.purpose };

export default function MapPage() {
  return (
    <PageBody page={mapPage}>
      <NotOpenYet />
    </PageBody>
  );
}
