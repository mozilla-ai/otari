import { type ReactNode, useState } from "react"
import { FiChevronRight } from "react-icons/fi"

import type { ManagedTool } from "@/client"
import { CopyableValue } from "@/design-system/actions/CopyField"
import { Dot } from "@/design-system/indicators/Dot"
import { SettingRow } from "@/design-system/layout/SettingRow"
import { SettingsGroup } from "@/design-system/layout/SettingsGroup"
import { DisclosureRow } from "@/design-system/navigation/DisclosureRow"
import { DocsLink } from "@/design-system/navigation/DocsLink"
import { settingInputId } from "@/features/tools/ToolSettingRows"
import {
  isServedByOrganization,
  isUnansweredHere,
  type WorkspaceToolState,
} from "@/features/tools/useWorkspaceToolState"

/**
 * The declaration a client sends, as a value to take.
 *
 * Sized to its content rather than filling the lane, since it is a value to
 * take rather than a field to type in; it sits at the lane's leading edge with
 * the controls above it. A frame rather than bare text, because it holds
 * something to be copied verbatim; the value inside it is real selectable text,
 * since the Clipboard API does not exist on the plain-HTTP origins this
 * dashboard is served from.
 */
function DeclarationChip({ tool }: { tool: ManagedTool }) {
  return (
    <span className="inline-flex h-8 items-center border border-control-border bg-surface-alt pl-2.5">
      <CopyableValue
        value={`"type": "${tool.id}"`}
        label={`tools[].type for ${tool.id}`}
        className="font-mono text-xs text-foreground"
      />
    </span>
  )
}

/**
 * What the tool is, whether this deployment can run it, and how to ask for it.
 *
 * At the head of the page because it is the question an operator arrives with:
 * the settings below say how a search runs, and this says whether one runs at
 * all. Collapsed, because the answer is the row and the reasoning is the panel.
 *
 * The panel is the same `SettingRow` grammar as the settings below it, indented
 * to say these rows belong to the tool row that opened them. Eyebrowed
 * paragraphs read as a second system on a page that is otherwise all rows.
 */
export function ToolStatusGroup(props: ToolStatusProps) {
  return (
    <SettingsGroup isBounded>
      <ToolStatusRow {...props} />
    </SettingsGroup>
  )
}

interface ToolStatusProps {
  tool: ManagedTool
  docsHref: string
  /** Shown in place of the tool's own description, which is written for the model. */
  help?: ReactNode
  /** The setting the "no backend" case sends the operator to, when there is one. */
  urlFieldKey?: string
  /** A link to where the tool is set up, when that is not a field on this page. */
  setUp?: ReactNode
  /** The trailing status, for a tool that does not wait on a backend URL. */
  unavailableSummary?: string
  /** What turns that tool on, in place of setting a URL. */
  unavailableHelp?: string
  /** Whether the selected workspace's requests may declare the tool. */
  inWorkspace?: WorkspaceToolState
}

/** The trailing status: the deployment's answer, then the selected workspace's. */
function statusOf(
  tool: ManagedTool,
  unavailableSummary: string,
  inWorkspace: WorkspaceToolState | undefined,
): { label: string; isOn: boolean } {
  if (
    !tool.available &&
    !isServedByOrganization(tool.id, inWorkspace) &&
    !isUnansweredHere(tool.id, inWorkspace)
  ) {
    return { label: unavailableSummary, isOn: false }
  }
  if (!inWorkspace) return { label: "Available", isOn: true }
  if (inWorkspace.enabled === null) {
    return {
      label: inWorkspace.isError ? "Could not read" : "…",
      isOn: false,
    }
  }
  return inWorkspace.enabled
    ? { label: "Available", isOn: true }
    : { label: `Off in ${inWorkspace.workspace}`, isOn: false }
}

/**
 * A tool's row before the tool list answers: its id and help, which the page
 * knows up front, and the status still being read. Laid out as
 * `DisclosureRow`'s button is, without one, since there is no panel to open.
 */
export function PendingToolStatusRow({
  toolId,
  help,
}: {
  toolId: string
  help?: ReactNode
}) {
  return (
    <div className="flex min-h-11 w-full items-center gap-x-6 otari-gutter py-3 max-sm:flex-wrap max-sm:gap-y-1">
      <span className="flex min-w-0 flex-1 flex-col gap-0.5">
        <span className="text-emphasis">
          <code className="text-mono-caption">{toolId}</code>
        </span>
        {help ? <span className="text-caption text-subtle">{help}</span> : null}
      </span>
      <span className="flex shrink-0 items-center gap-3 max-sm:contents">
        <span className="flex items-center max-sm:order-last max-sm:basis-full">
          <span className="flex items-center gap-2.5 text-mono-overline text-subtle">
            <Dot className="bg-text-subtle" />
            <span>…</span>
          </span>
        </span>
        <FiChevronRight
          aria-hidden="true"
          className="h-4 w-4 shrink-0 text-subtle"
        />
      </span>
    </div>
  )
}

/** The status row alone, for a group that carries more rows under it. */
export function ToolStatusRow({
  tool,
  docsHref,
  help,
  urlFieldKey,
  setUp,
  unavailableSummary = "Unavailable · no backend",
  unavailableHelp = "No backend URL is set, so every call is rejected with 400.",
  inWorkspace,
}: ToolStatusProps) {
  const [isOpen, setIsOpen] = useState(false)
  // The provider-named keywords interception adds. Absent when it is off, which
  // is the only thing on this page that changes the list.
  const alsoAccepted = tool.accepted_types.filter((type) => type !== tool.id)
  const status = statusOf(tool, unavailableSummary, inWorkspace)
  const isAvailable =
    tool.available ||
    isServedByOrganization(tool.id, inWorkspace) ||
    isUnansweredHere(tool.id, inWorkspace)
  const isOffHere = isAvailable && inWorkspace?.enabled === false

  return (
    <div>
      <DisclosureRow
        label={<code className="text-mono-caption">{tool.id}</code>}
        help={help ?? tool.description}
        isOpen={isOpen}
        onToggle={() => setIsOpen((open) => !open)}
        trailing={
          <span className="flex items-center gap-2.5 text-mono-overline text-subtle">
            <Dot className={status.isOn ? "bg-success" : "bg-text-subtle"} />
            {/* A workspace name can be long, and this lane does not shrink. */}
            <span className="max-w-48 truncate" title={status.label}>
              {status.label}
            </span>
          </span>
        }
      >
        <div className="flex flex-col divide-y divide-border-subtle border-t border-border-subtle">
          {isOffHere ? (
            <SettingRow
              isNested
              label={`Why off in ${inWorkspace?.workspace}`}
              help={
                inWorkspace?.reason ??
                "This workspace's requests may not declare it."
              }
              control={null}
            />
          ) : null}
          {/* Absent rather than empty when the tool is available: there is no
              reason to give. */}
          {isAvailable ? null : (
            <SettingRow
              isNested
              label="Why unavailable"
              help={unavailableHelp}
              control={
                urlFieldKey ? (
                  <button
                    type="button"
                    onClick={() => {
                      // The field's own `scroll-mt-16` keeps it clear of the
                      // top bar; focus moves separately so the smooth scroll is
                      // not cut short by the browser's own scroll-into-view.
                      const input = document.getElementById(
                        settingInputId(urlFieldKey),
                      )
                      input?.scrollIntoView({
                        behavior: "smooth",
                        block: "start",
                      })
                      input?.focus({ preventScroll: true })
                    }}
                    // The only control in this row's lane, so it carries the
                    // 44px floor itself; a bare `<button>` also keeps Tailwind's
                    // reset cursor without this.
                    className="inline-flex min-h-11 cursor-pointer items-center text-caption text-link transition-colors duration-150 ease-out hover:text-link-hover focus-visible:otari-focus-ring motion-reduce:transition-none"
                  >
                    Set backend URL ↓
                  </button>
                ) : (
                  (setUp ?? null)
                )
              }
            />
          )}
          <SettingRow
            isNested
            label="Declare in a request"
            help={
              <>
                Goes in <code className="font-mono">tools[].type</code>.{" "}
                {alsoAccepted.length > 0 ? (
                  <>
                    This deployment also routes{" "}
                    <code className="font-mono">{alsoAccepted.join(", ")}</code>{" "}
                    to it.{" "}
                  </>
                ) : null}
                <DocsLink href={docsHref}>Developer docs</DocsLink>
              </>
            }
            control={<DeclarationChip tool={tool} />}
          />
        </div>
      </DisclosureRow>
    </div>
  )
}
