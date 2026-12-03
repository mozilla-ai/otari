import { Link } from "@tanstack/react-router"
import { Fragment } from "react"
import type { ToolServiceName, ToolSettingField } from "@/client"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { Skeleton } from "@/design-system/feedback/Skeleton"
import { SettingRow } from "@/design-system/layout/SettingRow"
import { SettingsGroup } from "@/design-system/layout/SettingsGroup"
import { AdvancedRows } from "@/features/tools/AdvancedRows"
import { SandboxCredentialRow } from "@/features/tools/SandboxCredentialRow"
import {
  copyFor,
  oneField,
  type SettingCopy,
  ToolSettingRow,
} from "@/features/tools/ToolSettingRows"
import {
  PendingToolStatusRow,
  ToolStatusGroup,
  ToolStatusRow,
} from "@/features/tools/ToolStatusGroup"
import { useWorkspaceToolState } from "@/features/tools/useWorkspaceToolState"
import { WorkspaceCodeExecutionPolicyCard } from "@/features/tools/WorkspaceCodeExecutionPolicyCard"
import { WorkspaceWebSearchCard } from "@/features/tools/WorkspaceWebSearchCard"
import { useDeploymentOperator } from "@/shared/api/organizations"
import {
  useToolSettings,
  useTools,
  useUpdateToolSettings,
} from "@/shared/api/tools"
import { docsSourceHref } from "@/shared/helpers/docs"

/**
 * What each key is called in the dashboard, and the one line under it.
 *
 * The backend's own `description` is written for an API reference: it names the
 * env var's semantics in full, at two or three lines. A row's help line has to
 * fit under a label, so the page carries its own copy and falls back to the
 * backend's for a key it has not been told about yet.
 */
const FIELD_COPY: Record<string, SettingCopy> = {
  sandbox_url: {
    label: "Sandbox URL",
    help: "A sandbox you run that speaks the code-execution protocol. While unset, otari_code_execution requests are rejected with 400.",
    placeholder: "http://sandbox:8080",
    isMachineReadable: true,
  },
  sandbox_session_image: {
    label: "Session image",
    help: "The image a sandbox session runs. Blank lets the sandbox choose.",
    placeholder: "mzdotai/otari-sandbox-container:latest",
    isMachineReadable: true,
  },
  code_execution_executor: {
    label: "Who runs provider code tools",
    help: "For requests that declare a provider's own code tool (Anthropic code_execution, OpenAI code_interpreter).",
    placeholder: "",
    defaultLabel: "Default (auto)",
    optionLabels: {
      auto: "Auto: provider when native, else here",
      otari: "Always here, on this sandbox",
      provider: "Always the provider",
    },
  },
  guardrails_url: {
    label: "Backend URL",
    help: "Used when a request does not pass a guardrail URL of its own.",
    placeholder: "http://guardrails:8000",
    isMachineReadable: true,
  },
}

const TENANT_UNAVAILABLE = "Not available on this deployment."

const EXECUTOR_NEEDS_SANDBOX =
  "Takes effect once a sandbox is configured. Until then provider code tools are always forwarded."

// Fields a hosted provider does not read, so the page hides them for it.
const UNREAD_BY_HOSTED_SANDBOX: Record<string, Set<string>> = {
  e2b: new Set(["sandbox_url", "sandbox_session_image"]),
  // boxd reads sandbox_session_image as the snapshot a machine starts from.
  boxd: new Set(["sandbox_url"]),
}

interface ManagedToolSpec {
  toolId: string
  /**
   * Whether the service's backend URL is what this tool waits on. A tool gated
   * on anything else must not be sent to that field, which would not turn it on.
   */
  urlBacked?: boolean
  /** The unavailable status, when "no backend" is not the reason. */
  unavailableSummary?: string
  /** What turns the tool on, in the same case. */
  unavailableHelp?: string
  /** A heading in `docs/tools.md`, when the service's own is not the tool's. */
  docsAnchor?: string
  /** A line for people, in place of the description the model is given. */
  help?: string
  /**
   * The deployment page an operator sets the tool up on, linked from its
   * unavailable status.
   */
  setUpPage?: "/admin/web-search"
}

interface GroupSpec {
  title: string
  blurb: string
  /** A heading in `docs/tools.md`. */
  docsAnchor: string
  keys: string[]
  /** Where the service's per-call prices are set, linked from this group. */
  pricingPage?: "/admin/code-execution"
  /** Where a key the backend added but this page has not been told about goes. */
  catchAll?: boolean
  /** Keys collapsed under an Advanced row at the end of the group. */
  advanced?: string[]
  /** Hidden from a reader who does not operate the deployment. */
  isOperatorOnly?: boolean
}

interface ServiceSpec {
  key: ToolServiceName
  label: string
  intro: string
  docsAnchor: string
  /** Gateway-run tools whose status and per-call prices belong to this service. */
  managedTools?: ManagedToolSpec[]
  groups: GroupSpec[]
  /** Keys the backend reports that this page deliberately leaves to the API. */
  omit?: string[]
}

const SERVICES: ServiceSpec[] = [
  {
    key: "web_search",
    label: "Web search",
    intro: "Live web search and page reading while models work on a request.",
    docsAnchor: "web-search",
    managedTools: [
      {
        toolId: "otari_web_search",
        unavailableSummary: "Unavailable · no search tool",
        unavailableHelp:
          "No search tool serves the model, so every call is rejected with 400.",
        setUpPage: "/admin/web-search",
        help: "Lets the model search the web for current information.",
      },
      {
        toolId: "otari_web_fetch",
        // Fetch has no backend of its own, so the default "no backend" reason
        // would send an operator to a URL field that cannot turn it on. It is
        // off unless the deployment says otherwise, and the switch is
        // startup-only: not in SETTABLE_KEYS, so no screen here can flip it.
        unavailableSummary: "Unavailable · not enabled",
        unavailableHelp:
          "Fetch is off on this gateway. Set OTARI_WEB_FETCH_ENABLED=true (or web_fetch_enabled in config.yml) and restart.",
        docsAnchor: "web-fetch",
        help: "Lets the model read a web page by its URL.",
      },
    ],
    // Its tools, defaults and rates are set on Deployment > Web search; this
    // page shows what a workspace sees and decides.
    groups: [],
  },
  {
    key: "sandbox",
    label: "Code execution",
    intro:
      "A sandbox where models write and run Python while working on a request.",
    docsAnchor: "code-execution",
    managedTools: [
      {
        toolId: "otari_code_execution",
        urlBacked: true,
        unavailableSummary: "Unavailable · no sandbox",
        unavailableHelp:
          "No sandbox is configured, or a hosted provider has no key, so every call is rejected with 400.",
        help: "Lets the model run Python to do math, analyze data, and make charts or files.",
      },
    ],
    groups: [
      {
        title: "Sandbox",
        blurb: "Where generated code runs, for every workspace.",
        docsAnchor: "code-execution",
        keys: ["sandbox_url"],
        advanced: ["sandbox_session_image", "code_execution_executor"],
        pricingPage: "/admin/code-execution",
        catchAll: true,
        isOperatorOnly: true,
      },
    ],
    omit: ["sandbox_purpose_hint"],
  },
  {
    key: "guardrails",
    label: "Guardrails",
    intro:
      "The input-guardrails service this deployment checks requests against.",
    docsAnchor: "who-runs-a-tool",
    groups: [
      {
        title: "Backend",
        blurb:
          "Used when a request does not pass a guardrail URL of its own. Guardrails are a check, so they are never priced.",
        docsAnchor: "who-runs-a-tool",
        keys: ["guardrails_url"],
        catchAll: true,
      },
    ],
  },
]

const toolsDocs = (anchor?: string) => docsSourceHref("tools.md", anchor)

const HOSTED_SANDBOX_NAMES = { e2b: "E2B", boxd: "boxd" } as const

/** Which sandbox runs the code. Chosen at startup, so it is stated, not edited. */
function SandboxProviderRow({
  provider,
  needsKey = false,
}: {
  provider: "protocol" | keyof typeof HOSTED_SANDBOX_NAMES
  /** A hosted provider with no key is selected, but every lease is refused. */
  needsKey?: boolean
}) {
  const name =
    provider === "protocol" ? "Self-hosted" : HOSTED_SANDBOX_NAMES[provider]
  return (
    <SettingRow
      label="Provider"
      configKey="sandbox_provider"
      help={
        provider === "protocol"
          ? "A sandbox you run. To use E2B instead, set sandbox_provider: e2b and restart."
          : needsKey
            ? `${name} is selected but has no key, so every code execution is refused until one is set below.`
            : `${name} runs the code. Set with sandbox_provider at startup.`
      }
      control={
        <span className="text-caption text-foreground">
          {needsKey ? `${name} · needs a key` : name}
        </span>
      }
    />
  )
}

/** Where the service's tools are priced: the deployment's page, not this one. */
function PricingLinkRow({ to }: { to: "/admin/code-execution" }) {
  return (
    <SettingRow
      label="Price per call"
      help="Set for the whole deployment, beside its other tool rates."
      control={
        <Link to={to} className="font-medium text-link hover:text-link-hover">
          Code execution pricing
        </Link>
      }
    />
  )
}

/**
 * A setting row before the settings answer: the real row with its words and
 * control held, one line each, so the answer lands in the same space.
 */
function LoadingSettingRow() {
  return (
    <SettingRow
      label={
        <span className="flex h-5 items-center">
          <Skeleton className="h-3.5 w-32" />
        </span>
      }
      help={
        <span className="flex h-[1.1875rem] items-center">
          <Skeleton className="h-3 w-64 max-w-full" />
        </span>
      }
      // The row's own field height, which a phone raises to 44px.
      control={<Skeleton className="h-(--field-height) w-full" />}
    />
  )
}

/**
 * One service's settings, as a view of Tools: web search, code execution, or
 * the deployment's guardrail services. The tab above names the service, so the
 * view draws no title of its own.
 *
 * Every control on the page saves itself: text on blur or Enter, selects on
 * change, each row reporting its own outcome where it happened. There is no
 * Save button and no page-level toast, because a page of independent settings
 * has nothing for one button to be about.
 */
export function ToolsGuardrailsPage({ only }: { only: ToolServiceName }) {
  // The Tools group is member-visible for the workspace and organization cards
  // below. Of the deployment-wide reads above them, the tool settings answer a
  // tenant without the service endpoints in them (otari-ai#1969), and the tool
  // list is a catalog read any session may make, so both are asked
  // unconditionally. Anything operator-only is a link to the deployment's own
  // pages, shown on the same answer the sidebar uses.
  const { isOperator } = useDeploymentOperator()
  const query = useToolSettings()
  const tools = useTools()
  // The rows say what the selected workspace's requests get, which its own
  // switch and policy narrow.
  const inWorkspace = useWorkspaceToolState()
  const update = useUpdateToolSettings()

  const data = query.data
  const disabled = !data
  const isPending = query.isPending && !data
  const sandboxProvider = data?.sandbox_provider ?? undefined
  const hostedSandbox =
    sandboxProvider !== undefined && sandboxProvider !== "protocol"
  const byKey = new Map(
    (data?.fields ?? [])
      .filter(
        (field) =>
          !hostedSandbox ||
          !UNREAD_BY_HOSTED_SANDBOX[sandboxProvider]?.has(field.key),
      )
      .map((field) => [field.key, field]),
  )
  const shown = SERVICES.filter((service) => service.key === only)

  return (
    <div className="flex flex-col gap-10 pb-10">
      <ErrorBanner error={query.error} />

      {shown.map((service) => {
        const managed = (service.managedTools ?? []).flatMap((spec) => {
          const tool = (tools.data?.data ?? []).find(
            (candidate) => candidate.id === spec.toolId,
          )
          return tool ? [{ spec, tool }] : []
        })
        // Where the "no backend" case sends the operator. Found by type rather
        // than by position, so it survives a group's keys being reordered.
        const urlField = [...byKey.values()].find(
          (field) => field.service === service.key && field.type === "url",
        )
        const known = new Set([
          ...service.groups.flatMap((group) => [
            ...group.keys,
            ...(group.advanced ?? []),
          ]),
          ...(service.omit ?? []),
        ])
        // A key the backend reports for this service that no group lists still
        // renders, so a backend addition is visible without a frontend change.
        const unlisted = [...byKey.values()].filter(
          (field) => field.service === service.key && !known.has(field.key),
        )
        const fieldsFor = (keys: string[]) =>
          keys
            .map((key) => byKey.get(key))
            .filter((field): field is ToolSettingField => Boolean(field))
        const renderField = (field: ToolSettingField) => {
          const copy = copyFor(FIELD_COPY, field)
          // On boxd the same setting is a snapshot name, not an image reference.
          const providerCopy =
            field.key === "sandbox_session_image" && sandboxProvider === "boxd"
              ? {
                  ...copy,
                  help: "The boxd snapshot a sandbox starts from. Blank gives a fresh Ubuntu machine.",
                  placeholder: "my-snapshot",
                }
              : copy
          return (
            <ToolSettingRow
              key={field.key}
              field={field}
              copy={providerCopy}
              defaultLabel={providerCopy.defaultLabel}
              commit={(key, value) => update.mutateAsync(oneField(key, value))}
              disabled={disabled}
              readOnly={!isOperator}
              // The executor only decides anything once there is a sandbox to
              // bring code to; without one every provider declaration is
              // forwarded whatever this says.
              note={
                field.key === "code_execution_executor" &&
                !hostedSandbox &&
                !urlField?.value
                  ? EXECUTOR_NEEDS_SANDBOX
                  : undefined
              }
            />
          )
        }

        const statusRow = ({
          spec,
          tool,
          asRow = false,
        }: (typeof managed)[number] & { asRow?: boolean }) => {
          const Status = asRow ? ToolStatusRow : ToolStatusGroup
          return (
            <Status
              key={tool.id}
              tool={tool}
              inWorkspace={inWorkspace(tool.id)}
              docsHref={toolsDocs(spec.docsAnchor ?? service.docsAnchor)}
              help={spec.help}
              urlFieldKey={
                spec.urlBacked && isOperator ? urlField?.key : undefined
              }
              setUp={
                spec.setUpPage && isOperator ? (
                  <Link
                    to={spec.setUpPage}
                    className="inline-flex min-h-11 items-center text-caption text-link hover:text-link-hover"
                  >
                    Set up search tools →
                  </Link>
                ) : undefined
              }
              // A tenant cannot set up a backend, so they are told the tool
              // is off here rather than how to turn it on.
              unavailableSummary={
                isOperator ? spec.unavailableSummary : "Unavailable"
              }
              unavailableHelp={
                isOperator ? spec.unavailableHelp : TENANT_UNAVAILABLE
              }
            />
          )
        }

        // Each tool's row is held by its id and help, which are known before
        // the tool list answers, so the card does not grow when it does.
        const leading =
          tools.isPending && !tools.data
            ? (service.managedTools ?? []).map((spec) => (
                <PendingToolStatusRow
                  key={spec.toolId}
                  toolId={spec.toolId}
                  help={spec.help}
                />
              ))
            : managed.length > 0
              ? managed.map((entry) => statusRow({ ...entry, asRow: true }))
              : undefined

        return (
          <Fragment key={service.key}>
            {/* The tools and the switch most readers came for, as one card
                above the one-time setup. */}
            {service.key === "sandbox" ? (
              <WorkspaceCodeExecutionPolicyCard leading={leading} />
            ) : service.key === "web_search" ? (
              <WorkspaceWebSearchCard
                // Unknown until the tool list answers, and a failed read must
                // not lock the switch over tools that may well run.
                isAvailable={
                  managed.length === 0 ||
                  managed.some(({ tool }) => tool.available)
                }
                leading={leading}
              />
            ) : (
              managed.map((entry) => statusRow(entry))
            )}

            {service.groups.map((group) => {
              if (group.isOperatorOnly && !isOperator) return null
              const fields = [
                ...fieldsFor(group.keys),
                ...(group.catchAll ? unlisted : []),
              ]
              const advanced = fieldsFor(group.advanced ?? [])
              // Operator-only inside a group a member also sees: the page it
              // links to is the deployment's, which refuses anyone else.
              const pricingRow =
                group.pricingPage && isOperator ? (
                  <PricingLinkRow to={group.pricingPage} />
                ) : null
              const sandboxCredential = data?.sandbox_credential
              const providerRow =
                service.key === "sandbox" && sandboxProvider ? (
                  <>
                    <SandboxProviderRow
                      provider={sandboxProvider}
                      needsKey={hostedSandbox && !sandboxCredential?.source}
                    />
                    {sandboxCredential ? (
                      <SandboxCredentialRow credential={sandboxCredential} />
                    ) : null}
                  </>
                ) : null
              // Before the settings answer, one held row per field the group
              // lists, plus the sandbox's provider row: a hosted sandbox swaps
              // its URL row for a credential row, so the count holds either way.
              // Held for the operator only: a tenant is answered without the
              // service endpoints, so the rows held for them would vanish.
              if (isPending && !isOperator) return null
              const pendingRows = isPending
                ? [
                    ...(service.key === "sandbox" ? ["sandbox_provider"] : []),
                    ...group.keys,
                  ].map((key) => <LoadingSettingRow key={key} />)
                : null
              const hasAdvanced = isPending
                ? (group.advanced ?? []).length > 0
                : advanced.length > 0
              if (
                !isPending &&
                fields.length === 0 &&
                advanced.length === 0 &&
                !pricingRow &&
                !providerRow
              )
                return null
              return (
                <SettingsGroup
                  isBounded
                  key={group.title}
                  title={group.title}
                  description={group.blurb}
                  docsHref={toolsDocs(group.docsAnchor)}
                >
                  {pendingRows}
                  {providerRow}
                  {fields.map(renderField)}
                  {pricingRow}
                  {hasAdvanced ? (
                    // Inert while held: there is nothing behind it to open yet.
                    <div inert={isPending}>
                      <AdvancedRows>{advanced.map(renderField)}</AdvancedRows>
                    </div>
                  ) : null}
                </SettingsGroup>
              )
            })}

            {/* Operator-only: the tools are the deployment's own credentials,
                set with their rates and defaults on the deployment's page. */}
            {service.key === "web_search" && isOperator ? (
              <SettingsGroup isBounded>
                <SettingRow
                  label="Search and fetch tools"
                  help="Set for the whole deployment, with their rates and which tool the model uses."
                  control={
                    <Link
                      to="/admin/web-search"
                      className="font-medium text-link hover:text-link-hover"
                    >
                      Web search
                    </Link>
                  }
                />
              </SettingsGroup>
            ) : null}
            {service.key === "guardrails" ? (
              // The organization's own guardrails moved to a page of their own;
              // this rail keeps the deployment's service and says where they went.
              <p className="text-sm text-muted">
                The guardrails your organization runs on every request, and the
                ones Otari runs itself, are on the organization&rsquo;s{" "}
                <Link
                  to="/organization/guardrails"
                  className="font-medium text-link hover:text-link-hover"
                >
                  Guardrails
                </Link>{" "}
                page.
              </p>
            ) : null}
          </Fragment>
        )
      })}
    </div>
  )
}
