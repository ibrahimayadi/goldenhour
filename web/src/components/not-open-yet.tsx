/** A temporary sign, for a page that the site already names but does not have yet. */
export function NotOpenYet() {
  return (
    <p className="w-fit max-w-[36rem] rounded-md border-4 border-works-text bg-works px-5 py-4 text-works-text outline-4 outline-works">
      <strong className="block text-heading">Not open yet</strong>
      This site is built one page at a time, and this one is not finished.
    </p>
  );
}
