"use client";

export default function ErrorPage({ reset }: { error: Error & { digest?: string }; reset: () => void }) {
  return (
    <div className="mx-auto max-w-[720px] px-4 py-24 text-center sm:px-6" role="alert">
      <p className="eyebrow">Something went wrong</p>
      <h1 className="display mt-3 text-4xl">This page could not be displayed.</h1>
      <p className="mx-auto mt-4 max-w-md text-sm leading-relaxed" style={{ color: "var(--ink-2)" }}>Nothing you entered was stored. Please try again; if it keeps happening, reload the page.</p>
      <button className="btn mt-8" onClick={reset}>Try again</button>
    </div>
  );
}
