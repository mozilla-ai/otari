import { formatMoney, formatRate } from "@/shared/helpers/format"

import type { RateRow } from "./gateway"

const NUM = "py-1 pl-3 text-right text-mono-caption whitespace-nowrap"

// Both offerings' list rates per million tokens, and this request at each.
export function EventRates({ rows }: { rows: RateRow[] }) {
  const hasCache = rows.some((row) => row.cacheRead !== null)
  return (
    <>
      <table className="w-full border-collapse max-sm:hidden">
        <thead>
          <tr className="border-b border-border-subtle text-overline">
            <th scope="col" className="py-1 text-left font-normal">
              Per 1M
            </th>
            <th scope="col" className={`${NUM} font-normal`}>
              Input
            </th>
            {hasCache ? (
              <th scope="col" className={`${NUM} font-normal`}>
                Cached
              </th>
            ) : null}
            <th scope="col" className={`${NUM} font-normal`}>
              Output
            </th>
            <th scope="col" className={`${NUM} font-normal`}>
              This req.
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.provider} className="border-b border-border-subtle">
              <th scope="row" className="py-1 text-left text-body">
                {row.provider}
              </th>
              <td className={NUM}>{formatRate(row.input)}</td>
              {hasCache ? (
                <td className={NUM}>
                  {row.cacheRead !== null ? formatRate(row.cacheRead) : "–"}
                </td>
              ) : null}
              <td className={NUM}>{formatRate(row.output)}</td>
              <td className={`${NUM} ${row.isUncharged ? "text-subtle" : ""}`}>
                <ThisRequest row={row} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <ul className="flex flex-col gap-2 sm:hidden">
        {rows.map((row) => (
          <li key={row.provider} className="flex flex-col">
            <span className="flex justify-between gap-3">
              <span className="text-body">{row.provider}</span>
              <span
                className={`text-mono-caption ${row.isUncharged ? "text-subtle" : ""}`}
              >
                <ThisRequest row={row} />
              </span>
            </span>
            <span className="text-mono-caption text-subtle">
              {formatRate(row.input)} in
              {row.cacheRead !== null
                ? ` · ${formatRate(row.cacheRead)} cached`
                : ""}{" "}
              · {formatRate(row.output)} out per 1M tokens
            </span>
          </li>
        ))}
      </ul>
    </>
  )
}

function ThisRequest({ row }: { row: RateRow }) {
  if (row.thisRequest !== null) return <>{formatMoney(row.thisRequest)}</>
  return <>{row.isUncharged ? "no charge" : "no price"}</>
}
