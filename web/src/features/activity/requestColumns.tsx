import { FiLock } from "react-icons/fi"

import type { UsageEntry } from "@/client"
import type { DataTableColumn } from "@/design-system/data/DataTable"
import { Dot } from "@/design-system/indicators/Dot"
import { formatDateTime, formatRelative } from "@/shared/helpers/format"
import {
  buildTokenComposition,
  displayStatus,
  formatTokenCount,
  formatTokenLane,
  formatToolUsage,
  formatUSD,
  formatUSDLane,
  isCompactCount,
  isCompactUSD,
  listToolUsage,
} from "./activityModel"
import { InputTokens } from "./InputTokens"
import { LaneValue } from "./LaneValue"
import { StatusMark } from "./StatusMark"

// The request log's columns that read nothing but the row. Activity and the
// Overview's recent requests both build on them, since the preview is the same
// log a few rows long, and `globals.css` sizes their lanes once for both.

type RequestColumn = DataTableColumn<UsageEntry>

export const apiKeyLabel = (entry: UsageEntry): string =>
  entry.api_key_id === null
    ? "—"
    : entry.api_key_name || `${entry.api_key_id.slice(0, 8)}…`

// Shown on hover; the request's detail panel says the rest (the enclave, when
// it was verified, and where to check it).
export const TEE_MARKER_LABEL =
  "Ran in a trusted execution environment (TEE): encrypted for a hardware enclave Otari verified, so Otari could not read its content"

export const TIME_COLUMN: RequestColumn = {
  id: "time",
  header: "Time",
  // Relative time reads better in a scan than a full timestamp; the absolute
  // value stays available as a tooltip.
  cell: (entry) => (
    <span title={formatDateTime(entry.timestamp)} className="text-muted">
      {formatRelative(entry.timestamp)}
    </span>
  ),
}

export const MODEL_COLUMN: RequestColumn = {
  id: "model",
  header: "Model",
  isRowHeader: true,
  // The markers live here rather than in columns of their own, which would
  // push the failure-forward Status pill off a narrow viewport.
  cell: (entry) => {
    const tools = listToolUsage(entry)
    const attestation = entry.enclave_attestation
    if (!tools.length && !entry.deployment_paid && !attestation) {
      return (
        <span className="block truncate" title={entry.model}>
          {entry.model}
        </span>
      )
    }
    const calls = tools.reduce(
      (sum, tool) => sum + tool.billed + tool.errors,
      0,
    )
    const detail = tools.map(formatToolUsage).join(" · ")
    return (
      // The model keeps its width first and a narrow lane shortens the tools
      // marker, whose title still says it all. "hosted" is the whole of its
      // marker, so on a hosted row the model shortens instead.
      <span className="flex items-center gap-1.5">
        <span
          className={
            entry.deployment_paid || attestation
              ? "min-w-0 truncate"
              : "max-w-full shrink-0 truncate"
          }
          title={entry.model}
        >
          {entry.model}
        </span>
        {/* Markers, not badges: an accent dot and a label in mono uppercase,
            on the same terms as every other marker in the product. A generic
            span does not reliably expose aria-label, so each takes the img
            role; the label is the whole meaning. */}
        {entry.deployment_paid ? (
          <span
            role="img"
            className="inline-flex shrink-0 items-center gap-1.5 text-mono-overline text-muted"
            title="Served on a hosted provider"
            aria-label="Paid by: hosted provider"
          >
            <Dot className="bg-info" />
            <span>hosted</span>
          </span>
        ) : null}
        {attestation ? (
          <span
            role="img"
            className="inline-flex shrink-0 items-center gap-1.5 text-mono-overline text-muted"
            title={TEE_MARKER_LABEL}
            aria-label="TEE: attested enclave"
          >
            <FiLock aria-hidden className="size-3 shrink-0 text-success" />
            <span>TEE</span>
          </span>
        ) : null}
        {tools.length ? (
          <span
            role="img"
            className="inline-flex min-w-0 items-center gap-1.5 text-mono-overline text-muted"
            title={detail}
            aria-label={`Gateway tools: ${detail}`}
          >
            <Dot className="bg-accent" />
            <span className="truncate">
              {calls} {calls === 1 ? "tool" : "tools"}
            </span>
          </span>
        ) : null}
      </span>
    )
  },
}

export const API_KEY_COLUMN: RequestColumn = {
  id: "api_key",
  header: "API key",
  cell: (entry) => (
    // The title is the whole id when the label had to shorten it.
    <span
      className="block truncate text-muted"
      title={entry.api_key_name || entry.api_key_id || "—"}
    >
      {apiKeyLabel(entry)}
    </span>
  ),
}

export const INPUT_TOKENS_COLUMN: RequestColumn = {
  id: "input_tokens",
  header: "Input",
  align: "end",
  cell: (entry) => <InputTokens entry={entry} />,
}

export const OUTPUT_TOKENS_COLUMN: RequestColumn = {
  id: "output_tokens",
  header: "Output",
  align: "end",
  cell: (entry) => {
    const output =
      buildTokenComposition(entry)?.output ?? entry.completion_tokens
    return output !== null && isCompactCount(output) ? (
      <LaneValue
        display={formatTokenLane(output)}
        exact={formatTokenCount(output)}
      />
    ) : (
      formatTokenLane(output)
    )
  },
}

export const COST_COLUMN: RequestColumn = {
  id: "cost",
  header: "Cost",
  align: "end",
  cell: (entry) =>
    entry.cost !== null && isCompactUSD(entry.cost) ? (
      <LaneValue
        display={formatUSDLane(entry.cost)}
        exact={formatUSD(entry.cost)}
      />
    ) : (
      formatUSD(entry.cost)
    ),
}

export const STATUS_COLUMN: RequestColumn = {
  id: "status",
  header: "Status",
  cell: (entry) => <StatusMark status={displayStatus(entry)} />,
}
