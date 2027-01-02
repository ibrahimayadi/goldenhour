"use client";

import { useEffect, useRef, useState } from "react";

import { type Answer, fetchModel } from "@/api/client";
import type { ModelCard } from "@/api/schemas";

/** Which model answers on this site, asked as soon as the page opens: that also wakes the API. */
export function ModelStatus() {
  const [attempt, setAttempt] = useState(1);
  const [answer, setAnswer] = useState<Answer<ModelCard> | null>(null);
  const status = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let current = true;
    void fetchModel().then((received) => {
      if (current) setAnswer(received);
    });
    return () => {
      current = false;
    };
  }, [attempt]);

  function tryAgain() {
    // The button goes away. Whoever uses a keyboard keeps their place on the page.
    status.current?.focus();
    setAnswer(null);
    setAttempt((count) => count + 1);
  }

  return (
    <section aria-labelledby="model" className="w-full max-w-[44rem]">
      <h2 id="model" className="text-heading font-bold">
        The model behind this page
      </h2>
      <div ref={status} role="status" tabIndex={-1} className="mt-3">
        {answer === null && <p>Starting the model. This can take a few seconds.</p>}
        {answer?.ok === false && (
          <p>{answer.problem?.detail ?? "The website did not answer. Check your connection."}</p>
        )}
        {answer?.ok && <ModelFacts card={answer.data} />}
      </div>
      {answer?.ok === false && (
        <button
          type="button"
          onClick={tryAgain}
          className="mt-4 rounded-md bg-ink px-5 py-2 font-semibold text-paper hover:underline"
        >
          Try again
        </button>
      )}
    </section>
  );
}

function ModelFacts({ card }: { card: ModelCard }) {
  const facts = [
    { name: "Version", value: card.version },
    { name: "Learned from collisions of", value: inWords(card.training_years) },
    { name: "Risks and priority levels set on", value: inWords(card.calibration_years) },
    { name: "Records", value: `${card.data.name}, ${card.data.publisher}` },
  ];
  return (
    <>
      <p>The model is ready.</p>
      <dl className="mt-4 grid gap-x-8 gap-y-1 sm:grid-cols-[auto_1fr]">
        {facts.map(({ name, value }) => (
          <div key={name} className="contents">
            <dt className="text-quiet">{name}</dt>
            <dd className="mb-2 font-semibold break-words sm:mb-0">{value}</dd>
          </div>
        ))}
      </dl>
    </>
  );
}

const list = new Intl.ListFormat("en-GB", { style: "long", type: "conjunction" });

function inWords(years: readonly number[]): string {
  return list.format(years.map(String));
}
