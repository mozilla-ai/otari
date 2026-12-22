// A band's total said as a phrase, "Took 6m 12s", with what it counts across.
export function Head({
  verb,
  total,
  counts,
  isMissing = false,
}: {
  verb: string
  total?: string
  counts: Array<string | null>
  /** The total says there is none ("No price"), so it does not read as a figure. */
  isMissing?: boolean
}) {
  const said = counts.filter((count) => count !== null)
  return (
    <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
      <h4 className="flex items-baseline gap-2 text-title">
        <span className="text-subtle">{verb}</span>
        {total ? (
          <>
            {" "}
            <span
              className={`text-mono-title ${isMissing ? "text-subtle" : ""}`}
            >
              {total}
            </span>
          </>
        ) : null}
      </h4>
      {said.length > 0 ? (
        <p className="text-body text-subtle">{said.join(" · ")}</p>
      ) : null}
    </div>
  )
}
