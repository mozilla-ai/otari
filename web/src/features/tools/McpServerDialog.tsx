import { useState } from "react"
import type {
  McpCredentialMode,
  McpServerFoldCandidate,
  WorkspaceMcpServer,
} from "@/client"
import { Button } from "@/design-system/actions/Button"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { FormDialog } from "@/design-system/feedback/FormDialog"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { Checkbox } from "@/design-system/forms/Checkbox"
import { Field } from "@/design-system/forms/Field"
import { RadioGroup, type RadioOption } from "@/design-system/forms/RadioGroup"
import { SecretField } from "@/design-system/forms/SecretField"
import { useDirtySnapshot } from "@/design-system/forms/useDirtySnapshot"
import { McpFoldChoices } from "@/features/tools/McpFoldChoices"
import { ALL_TOOLS, isLiteralToolName } from "@/features/tools/mcpAccess"
import {
  AVAILABILITY_OPTIONS,
  availabilityFields,
  availabilityOf,
  type McpAvailability,
} from "@/features/tools/mcpAvailability"
import {
  defaultFoldIds,
  foldableIds,
  MAX_FOLD_COPIES,
} from "@/features/tools/mcpFold"
import {
  ADD_TARGET_LABEL,
  addTargetOptions,
  type McpAddTarget,
  parseAllowedTools,
  SIGN_IN_MODE_LABEL,
  SIGN_IN_MODES,
  urlProblem,
} from "@/features/tools/mcpServerForm"
import { healthDetail } from "@/features/tools/mcpServerHealth"
import { ToolChecklist } from "@/features/tools/ToolChecklist"
import {
  type McpServerScope,
  ORGANIZATION_MCP_SCOPE,
} from "@/shared/api/mcpServerScope"
import { useReadMcpServerCopies } from "@/shared/api/organizationMcpServers"
import { useTestMcpServerConnection } from "@/shared/api/tools"

// The form that registers a server. Changing one afterwards happens on the
// server's own page (`McpServerDetailPage`), so this is an add and nothing else.

export interface McpServerDraft {
  name: string
  url: string
  purpose_hint: string | null
  allowed_tools: string[] | null
  enabled: boolean
  read_tools?: string[] | null
  everyone_tools: string[]
  /** Absent when the box was left blank. */
  authorization_token: string | undefined
  /** Whose credential a call carries: the workspace's token, or each user's own. */
  credential_mode: McpCredentialMode
  /** Absent to let Otari register itself with the server's authorization server. */
  oauth_client_id: string | undefined
  oauth_client_secret: string | undefined
  /** Added to every model request from the workspace's keys without being named. */
  attach_by_default: boolean
  /** On an organization's server: the workspaces' own copies it takes the place of. */
  fold_server_ids?: string[]
}

/** The copies found at the draft's URL, once an organization's server is submitted. */
interface FoldStep {
  draft: McpServerDraft
  /** Kept with the draft, so the step adds where it was reviewed for or not at all. */
  scope: McpServerScope
  candidates: McpServerFoldCandidate[]
  selected: string[]
}

type WhoCanUse = "everyone" | "nobody" | "custom"

// What the form says differs only in whose server it adds. An organization's
// default policy is where each workspace starts, and its access rules are each
// workspace's own.
const SCOPE_COPY: Record<
  McpServerScope["kind"],
  { description: string; nameHelp: string; whoCanUse: RadioOption[] }
> = {
  workspace: {
    description: "Connect a remote MCP server to this workspace.",
    nameHelp: "Unique in this workspace.",
    whoCanUse: [
      {
        value: "everyone",
        label: "Allow",
        description:
          "Everyone in the workspace can use it, unless an access rule says otherwise.",
      },
      {
        value: "nobody",
        label: "Deny",
        description:
          "Nobody can use it until you add access rules on the server's page.",
      },
    ],
  },
  organization: {
    description:
      "Connect a remote MCP server every workspace in your organization can use.",
    nameHelp: "Unique in your organization, its workspaces' servers included.",
    whoCanUse: [
      {
        value: "everyone",
        label: "Allow",
        description:
          "Everyone in each workspace can use it, unless the workspace's access rules say otherwise.",
      },
      {
        value: "nobody",
        label: "Deny",
        description:
          "Nobody can use it until a workspace's admins add access rules.",
      },
    ],
  },
}

function copyName(source: string, servers: WorkspaceMcpServer[]) {
  const taken = new Set(servers.map((server) => server.name))
  const base = Array.from(source.trim())
    .slice(0, 128 - 5)
    .join("")
  let name: string
  do {
    const suffix = Math.floor(Math.random() * 36 ** 4)
      .toString(36)
      .padStart(4, "0")
    name = `${base}-${suffix}`
  } while (taken.has(name))
  return name
}

export interface McpServerDialogProps {
  servers: WorkspaceMcpServer[]
  duplicate?: WorkspaceMcpServer
  isOpen: boolean
  onOpenChange: (open: boolean) => void
  /** Whose server this adds, and so where Test connection checks the draft, without storing it. */
  scope: McpServerScope
  /**
   * On a workspace's scope, whether the caller may add the server for the
   * whole organization instead: an organization owner or admin is asked, with
   * the organization preselected.
   */
  canAddForOrganization?: boolean
  /** The workspace's name, which the choice of target says. */
  workspaceName?: string
  isPending: boolean
  error: unknown
  /** The draft, and whose server it is to be. */
  onSubmit: (draft: McpServerDraft, scope: McpServerScope) => void
}

export function McpServerDialog({
  isOpen,
  onOpenChange,
  scope: givenScope,
  servers,
  duplicate: source,
  canAddForOrganization = false,
  workspaceName = "this workspace",
  isPending,
  error,
  onSubmit,
}: McpServerDialogProps) {
  // The caller remounts on each open. A refetch must not change the
  // permissions or controls of a duplicate already being edited.
  const [duplicate] = useState(source)
  const [name, setName] = useState(() =>
    duplicate ? copyName(duplicate.name, servers) : "",
  )
  const [url, setUrl] = useState(duplicate?.url ?? "")
  const [token, setToken] = useState("")
  const [hint, setHint] = useState(duplicate?.purpose_hint ?? "")
  const [denyAllTools, setDenyAllTools] = useState(
    duplicate?.allowed_tools?.length === 0,
  )
  // Only edits in the text field use comma-separated syntax. A stored or
  // picked tool name may itself contain a comma or be empty.
  const [allowedTools, setAllowedTools] = useState<string | string[]>(
    duplicate?.allowed_tools ?? "",
  )
  const [availability, setAvailability] = useState<McpAvailability>(
    duplicate ? availabilityOf(duplicate) : "on_request",
  )
  const policy = duplicate?.everyone_tools ?? [ALL_TOOLS]
  const customPolicy = policy.length > 0 && !policy.includes(ALL_TOOLS)
  const [whoCanUse, setWhoCanUse] = useState<WhoCanUse>(
    customPolicy ? "custom" : policy.length ? "everyone" : "nobody",
  )
  const [mode, setMode] = useState<McpCredentialMode>(
    duplicate?.credential_mode ?? "shared",
  )
  const [clientId, setClientId] = useState(duplicate?.oauth_client_id ?? "")
  const [clientSecret, setClientSecret] = useState("")
  const offersTarget = canAddForOrganization && givenScope.kind === "workspace"
  // The organization is preselected only where the choice is there from the
  // start: access granted while the draft is open leaves it where it was going.
  const [target, setTarget] = useState<McpAddTarget>(
    offersTarget ? (duplicate?.scope ?? "organization") : "workspace",
  )
  // Once the choice was offered, the draft keeps the destination picked, even
  // if organization access ends: it is then refused rather than added to the
  // workspace, until the admin picks the workspace themselves.
  const [wasOffered, setWasOffered] = useState(offersTarget)
  if (offersTarget && !wasOffered) setWasOffered(true)
  const scope =
    wasOffered && target === "organization"
      ? ORGANIZATION_MCP_SCOPE
      : givenScope
  const lostTarget =
    scope.kind === "organization" && !offersTarget && wasOffered
  // An organization's server is checked for the workspaces' own copies of it
  // before it is stored, and the copies found are offered to fold.
  const readCopies = useReadMcpServerCopies()
  const [isReading, setReading] = useState(false)
  const [readError, setReadError] = useState<unknown>()
  const [fold, setFold] = useState<FoldStep>()

  const isPerUser = mode === "per_user"
  const showOAuthClient = isPerUser || Boolean(duplicate?.oauth_client_id)
  const typedToken = !isPerUser && token.trim() !== ""
  // A user's own token travels to a per-user server, so it needs https as one with a token does.
  const urlReason = urlProblem(url, typedToken, isPerUser)
  const isInvalid =
    name.trim() === "" || url.trim() === "" || urlReason !== undefined
  // One predicate naming every field the operator can change, so "is there
  // anything to lose" cannot drift from what the form actually holds.
  const { isDirty } = useDirtySnapshot({
    name,
    url,
    token,
    hint,
    allowedTools,
    denyAllTools,
    availability,
    whoCanUse,
    mode,
    clientId,
    clientSecret,
    target,
  })

  const tokenField = typedToken ? token.trim() : undefined
  // A test answers for the URL, token and destination it was run with, and
  // stops answering once any changes. The allow-list is left out on purpose: the picker below
  // edits it, and the catalog a test listed does not depend on it.
  const connection = JSON.stringify([
    url.trim(),
    tokenField ?? null,
    scope.kind,
    scope.kind === "workspace" ? scope.workspaceId : null,
  ])
  const copy = SCOPE_COPY[scope.kind]
  const test = useTestMcpServerConnection()
  const [testedConnection, setTestedConnection] = useState<string>()
  const testIsCurrent = testedConnection === connection && !test.isPending
  const tested = testIsCurrent ? test.data : undefined
  const listed = tested?.status === "healthy" ? tested : undefined
  const selection =
    typeof allowedTools === "string"
      ? parseAllowedTools(allowedTools)
      : allowedTools
  const allowed = denyAllTools ? [] : selection?.length ? selection : null
  const runTest = () => {
    setTestedConnection(connection)
    test.mutate({
      scope,
      body: {
        url: url.trim(),
        authorization_token: tokenField,
        allowed_tools: allowed,
      },
    })
  }

  const store = (draft: McpServerDraft) => {
    setReadError(undefined)
    if (scope.kind === "workspace") {
      onSubmit(draft, scope)
      return
    }
    // The form is frozen until the read answers, so the draft read for is the one stored.
    setReading(true)
    readCopies({
      url: draft.url,
      credentialMode: draft.credential_mode,
      withToken: draft.authorization_token !== undefined,
    })
      .then((candidates) => {
        if (candidates.length === 0) onSubmit(draft, scope)
        else {
          setFold({
            draft,
            scope,
            candidates,
            selected: defaultFoldIds(candidates, draft.enabled),
          })
        }
      }, setReadError)
      .finally(() => setReading(false))
  }

  const submit = () => {
    if (isInvalid) return
    const oauthClientId = showOAuthClient ? clientId.trim() : ""
    store({
      name: name.trim(),
      url: url.trim(),
      purpose_hint: hint.trim() === "" ? null : hint.trim(),
      allowed_tools: allowed,
      read_tools: duplicate?.read_tools_from_server
        ? null
        : duplicate?.read_tools,
      ...availabilityFields(availability),
      everyone_tools:
        whoCanUse === "custom"
          ? policy
          : whoCanUse === "everyone"
            ? [ALL_TOOLS]
            : [],
      authorization_token: tokenField,
      credential_mode: mode,
      oauth_client_id: oauthClientId || undefined,
      oauth_client_secret:
        oauthClientId && clientSecret.trim() ? clientSecret.trim() : undefined,
    })
  }

  if (fold) {
    const count = fold.candidates.length
    const selected = foldableIds(
      fold.candidates,
      fold.selected,
      fold.draft.enabled,
    )
    // Organization access ended while the step was open: it is not added anywhere else instead.
    const lostOrganization =
      fold.scope.kind === "organization" &&
      givenScope.kind !== "organization" &&
      !canAddForOrganization
    return (
      <FormDialog
        isOpen={isOpen}
        onOpenChange={onOpenChange}
        size="lg"
        title="New MCP server"
        description={
          count === 1
            ? "A workspace has its own server at this URL. Fold it into the organization's?"
            : `${count} workspaces have their own server at this URL. Fold them into the organization's?`
        }
        submitLabel="Add MCP server"
        onSubmit={() =>
          onSubmit({ ...fold.draft, fold_server_ids: selected }, fold.scope)
        }
        isPending={isPending}
        isSubmitDisabled={lostOrganization || selected.length > MAX_FOLD_COPIES}
        isDirty
        error={error}
        footerStart={
          <Button isDisabled={isPending} onPress={() => setFold(undefined)}>
            Back
          </Button>
        }
      >
        {lostOrganization ? (
          <InfoBanner tone="warning">
            You can no longer add servers for the whole organization. Go back to
            add it to {workspaceName} instead.
          </InfoBanner>
        ) : null}
        <McpFoldChoices
          candidates={fold.candidates}
          selected={selected}
          targetEnabled={fold.draft.enabled}
          targetMode={fold.draft.credential_mode}
          isDisabled={isPending || lostOrganization}
          onChange={(selected) => setFold({ ...fold, selected })}
        />
      </FormDialog>
    )
  }

  return (
    <FormDialog
      isOpen={isOpen}
      onOpenChange={onOpenChange}
      size="lg"
      title="New MCP server"
      description={copy.description}
      submitLabel="Add MCP server"
      onSubmit={submit}
      isPending={isPending || isReading}
      isSubmitDisabled={isInvalid || lostTarget}
      isDirty={isDirty}
      error={readError ?? error}
      footerStart={
        // A per-user server is checked with a person's own connection, which
        // exists only once the server is stored.
        isPerUser ? null : (
          <Button
            onPress={runTest}
            isPending={test.isPending}
            isDisabled={
              isReading || url.trim() === "" || urlReason !== undefined
            }
          >
            Test connection
          </Button>
        )
      }
    >
      {lostTarget ? (
        <InfoBanner tone="warning">
          You can no longer add servers for the whole organization. Choose This
          workspace to add it to {workspaceName} instead.
        </InfoBanner>
      ) : null}
      {duplicate?.has_token || duplicate?.has_oauth_client_secret ? (
        <InfoBanner>
          Saved secrets cannot be copied. Re-enter the token or client secret if
          needed.
        </InfoBanner>
      ) : null}
      {wasOffered ? (
        <RadioGroup
          label={ADD_TARGET_LABEL}
          value={target}
          isDisabled={isReading}
          onChange={(next) => {
            setReadError(undefined)
            setTarget(next as McpAddTarget)
          }}
          options={addTargetOptions(workspaceName)}
        />
      ) : null}
      <Field
        label="Name"
        value={name}
        onChange={setName}
        isDisabled={isReading}
        placeholder="github"
        isRequired
        autoFocus
        selectOnAutoFocus={!!duplicate}
        description={copy.nameHelp}
      />
      <Field
        label="URL"
        value={url}
        onChange={setUrl}
        isDisabled={isReading}
        placeholder="https://mcp.example.com/github"
        isRequired
        // On the field rather than at the foot of the dialog, which is five
        // controls further down: the refusal is about this input, so it is
        // announced with this input.
        isInvalid={urlReason !== undefined}
        errorMessage={urlReason}
      />

      <RadioGroup
        label={SIGN_IN_MODE_LABEL}
        value={mode}
        isDisabled={isReading}
        onChange={(next) => setMode(next as McpCredentialMode)}
        options={SIGN_IN_MODES}
      />
      {isPerUser ? (
        <InfoBanner>
          After adding it, use Check on its page to list its tools. Checking
          opens a sign-in and connects nobody.
        </InfoBanner>
      ) : (
        <SecretField
          label="Authorization token"
          value={token}
          onChange={setToken}
          isDisabled={isReading}
          placeholder="Optional"
          description="Sent as a bearer token. To sign in for everyone instead, leave this blank and set the account up on the server's page after adding."
        />
      )}
      {showOAuthClient ? (
        <>
          <Field
            label="OAuth client ID"
            value={clientId}
            onChange={setClientId}
            isDisabled={isReading}
            placeholder="Optional"
            description="Only for a server that does not let Otari register itself. Blank registers automatically."
          />
          {/* Always on screen beside the ID, so a provider that wants both
              (GitHub) is not met with a field that appears only after typing. */}
          <SecretField
            label="Client secret"
            value={clientSecret}
            onChange={setClientSecret}
            placeholder="Optional"
            isDisabled={isReading || clientId.trim() === ""}
            description={
              clientId.trim() === ""
                ? "Goes with a client ID. Some providers, such as GitHub, need both."
                : "Encrypted, never shown again."
            }
          />
        </>
      ) : null}

      <Field
        label="Purpose hint"
        value={hint}
        onChange={setHint}
        isDisabled={isReading}
        placeholder="Use for repository and issue lookups"
        description="Helps the model choose this server's tools."
      />
      {duplicate?.allowed_tools?.length === 0 ? (
        <Checkbox
          isSelected={denyAllTools}
          onChange={setDenyAllTools}
          isDisabled={isReading}
        >
          Block all tools
        </Checkbox>
      ) : null}
      {listed || denyAllTools ? null : (
        <Field
          label="Allowed tools"
          value={
            typeof allowedTools === "string"
              ? allowedTools
              : allowedTools.join(", ")
          }
          onChange={setAllowedTools}
          isDisabled={isReading}
          placeholder="All tools"
          description="Comma separated. Leave blank for every tool."
        />
      )}
      <div role="status" className="flex flex-col gap-2">
        {testIsCurrent ? <ErrorBanner error={test.error} /> : null}
        {tested?.status === "failing" ? (
          <InfoBanner tone="warning">
            The test failed. {healthDetail(tested)}
          </InfoBanner>
        ) : null}
        {listed && !denyAllTools ? (
          <div className="flex flex-col gap-2">
            <p className="text-sm text-muted">
              Allowed tools. Pick none to allow every tool the server offers.
            </p>
            <ToolChecklist
              label="Allowed tools"
              tools={(listed.tools ?? []).filter(isLiteralToolName)}
              descriptions={listed.tool_descriptions ?? {}}
              isKnown
              selected={allowed ?? []}
              isDisabled={isReading}
              onChange={setAllowedTools}
              allowPatterns={false}
            />
          </div>
        ) : null}
      </div>

      <RadioGroup
        label="Availability"
        value={availability}
        isDisabled={isReading}
        onChange={(next) => setAvailability(next as McpAvailability)}
        options={AVAILABILITY_OPTIONS}
      />

      <RadioGroup
        label="Default policy"
        value={whoCanUse}
        isDisabled={isReading}
        onChange={(next) => setWhoCanUse(next as WhoCanUse)}
        options={
          customPolicy
            ? [
                ...copy.whoCanUse,
                {
                  value: "custom",
                  label: "Allow selected tools",
                  description: policy.join(", "),
                },
              ]
            : copy.whoCanUse
        }
      />
    </FormDialog>
  )
}
