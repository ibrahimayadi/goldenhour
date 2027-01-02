/** On every page, above everything else: what this site is not. */
export function Notice() {
  return (
    <aside aria-label="Important notice" className="bg-works text-works-text">
      <p className="mx-auto max-w-6xl px-4 py-2 text-base leading-snug sm:px-6">
        <strong>Research prototype, not for operational use.</strong> In an emergency, call 999.
      </p>
    </aside>
  );
}
