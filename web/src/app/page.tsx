import { Signpost } from "@/components/signpost";

const limits = [
  {
    title: "Nobody has used it on a live call",
    text: "It was tested on past records only, and never with dispatchers. It must not decide where an ambulance goes.",
  },
  {
    title: "It knows what a first caller could say",
    text: "Where and when it happened, the road, the weather, and who and what was involved. Not how badly people are hurt: that is what it estimates.",
  },
  {
    title: "It learned from police records",
    text: "Collisions that nobody reported to the police are missing from them, and so are some of the injuries.",
  },
];

export default function HomePage() {
  return (
    <>
      <section className="mx-auto grid max-w-6xl gap-12 px-4 py-12 sm:px-6 sm:py-20 lg:grid-cols-[1fr_auto] lg:gap-20">
        <div>
          <h1 className="text-display font-extrabold tracking-tight">
            How serious is this collision?
          </h1>
          <p className="mt-6 max-w-[46ch] text-xl leading-relaxed">
            When a road collision is reported, dispatchers must decide what to send before anyone
            knows how badly people are hurt. GoldenHour estimates, from that first call, the
            probability that the collision is fatal or serious.
          </p>
        </div>
        <Signpost />
      </section>
      <section aria-labelledby="limits" className="bg-verge">
        <div className="mx-auto max-w-6xl px-4 py-12 sm:px-6 sm:py-16">
          <h2 id="limits" className="text-3xl leading-tight font-bold">
            Before you trust an estimate
          </h2>
          <dl className="mt-8 grid gap-8 md:grid-cols-3 md:gap-10">
            {limits.map(({ title, text }) => (
              <div key={title}>
                <dt className="text-heading font-bold">{title}</dt>
                <dd className="mt-2">{text}</dd>
              </div>
            ))}
          </dl>
        </div>
      </section>
    </>
  );
}
