"use client";

/** Shown when a page fails. Nothing of the error itself is displayed. */
export default function PageError({ reset }: { reset: () => void }) {
  return (
    <div className="mx-auto max-w-6xl px-4 py-12 sm:px-6 sm:py-16">
      <h1 className="text-display font-extrabold tracking-tight">This page stopped working</h1>
      <p className="mt-5 max-w-[60ch] text-xl leading-relaxed">
        Load it again. If it stops again, another page of the menu may still work.
      </p>
      <button
        type="button"
        onClick={reset}
        className="mt-6 rounded-md bg-ink px-5 py-2 font-semibold text-paper hover:underline"
      >
        Load again
      </button>
    </div>
  );
}
