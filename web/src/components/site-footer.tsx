const LICENCE = "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/";
const SOURCE_CODE = "https://github.com/ibrahimayadi/goldenhour";

export function SiteFooter() {
  return (
    <footer className="bg-verge">
      <div className="mx-auto grid max-w-6xl gap-4 px-4 py-10 text-base sm:px-6">
        <p className="max-w-[68ch]">
          Contains public sector information licensed under the{" "}
          <a className="prose-link" href={LICENCE}>
            Open Government Licence v3.0
          </a>
          . Source: Road Safety Data (STATS19), Department for Transport.
        </p>
        <p>
          <a className="prose-link" href={SOURCE_CODE}>
            Source code on GitHub
          </a>
        </p>
      </div>
    </footer>
  );
}
