import { Button } from "@heroui/react"
import { useState } from "react"
import type { IconType } from "react-icons"
import {
  FiArchive,
  FiEdit2,
  FiList,
  FiRotateCcw,
  FiStar,
  FiTrash2,
} from "react-icons/fi"

import type {
  CreateOrgProviderKeyRequest,
  OrganizationPricingOverride,
  OrgProviderKey,
  UpdateOrgProviderKeyRequest,
} from "@/client"
import { ConfirmRowAction } from "@/design-system/actions/ConfirmRowAction"
import { RowAction, RowActionRow } from "@/design-system/actions/RowAction"
import { DataTable, type DataTableColumn } from "@/design-system/data/DataTable"
import { PAGE_SIZE_OPTIONS } from "@/design-system/data/TablePagination"
import { ConfirmDialog } from "@/design-system/feedback/ConfirmDialog"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { FormDialog } from "@/design-system/feedback/FormDialog"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { Checkbox } from "@/design-system/forms/Checkbox"
import { Field } from "@/design-system/forms/Field"
import { SecretField } from "@/design-system/forms/SecretField"
import { useDirtySnapshot } from "@/design-system/forms/useDirtySnapshot"
import { Dot } from "@/design-system/indicators/Dot"
import { PageIntro } from "@/design-system/layout/PageIntro"
import { PageStack } from "@/design-system/layout/PageStack"
import { Section } from "@/design-system/layout/Section"
import { TableScrollFrame } from "@/design-system/layout/TableScrollFrame"
import { servingFilterOf } from "@/features/models/OfferedModelFilters"
import { kindFilterOf } from "@/features/models/offeredKinds"
import { PricingOverrideDialog } from "@/features/organization/PricingOverrideDialog"
import { canManage } from "@/features/organization/roles"
import {
  EMPTY_ENDPOINT_AUTH,
  type EndpointAuthDraft,
  EndpointAuthFields,
  endpointAuthAddressError,
  endpointAuthDraftFrom,
  endpointAuthExpiresAt,
  isEndpointAuthComplete,
} from "@/features/providers/EndpointAuthFields"
import { EndpointAuthMark } from "@/features/providers/EndpointAuthMark"
import {
  BYO_UNSUPPORTED_PROVIDERS,
  type CredentialFieldValues,
  credentialFieldsFor,
  credentialSpecFor,
  mergeCredentialFields,
  splitClientArgs,
  validateCredentialFields,
} from "@/features/providers/providerCredentialFields"
import {
  ClientArgsField,
  formatClientArgs,
  ProviderComboBox,
  ProviderCredentialFields,
  parseClientArgs,
} from "@/features/providers/providerFields"
import { ZeroDataRetentionField } from "@/features/providers/ZeroDataRetentionField"
import {
  useArchiveOrgProviderKey,
  useCreateOrgProviderKey,
  useDeleteOrgProviderKey,
  useOrganizationContext,
  useOrgProviderKeys,
  useProviderKeyEncryption,
  useRestoreOrgProviderKey,
  useSetOrgProviderKeyDefault,
  useUnsetOrgProviderKeyDefault,
  useUpdateOrgProviderKey,
} from "@/shared/api/organizations"
import { useOrganizationPricing } from "@/shared/api/pricing"
import { formatRelative } from "@/shared/helpers/format"
import { providerDisplayName } from "@/shared/helpers/providers"
import { useUrlState } from "@/shared/helpers/urlState"
import { useHeldDialogTarget } from "@/shared/hooks/useHeldDialogTarget"
import { useToast } from "@/shared/hooks/useToast"

import { ProviderModelsPanel } from "./ProviderModelsPanel"

// The star filled is the key that is the default, so the glyph shows the state
// its press toggles.
const FilledStar: IconType = (props) => (
  <FiStar {...props} fill="currentColor" />
)

// Every period one model can carry, which is what the editor reads. Generous
// rather than tuned: the read is narrowed to a single model, so this bounds the
// periods stored for it rather than the organization's whole table.
const OVERRIDE_PAGE_SIZE = 200

// The two URL-held pieces of page state: which key's models are open, and which
// model's rate is being edited. `override` is the name the Models detail page
// already links with, so it is a contract rather than a choice.
const URL_DEFAULTS = {
  provider: "",
  override: "",
  models_page: "0",
  models_size: String(PAGE_SIZE_OPTIONS[0]),
  models_type: "",
  models_serving: "",
  models_q: "",
}

// The organization's own upstream credentials: one BYO key per provider that
// every workspace under the tenant inherits.
//
// Not the Deployment group's Hosted providers, the keys the process serves
// every tenant on. The two pages look alike and are not the same thing.
//
// The per-workspace half of the same API (`/workspaces/{id}/provider-keys`:
// pin, disable, restrict to models) is deliberately not here. Those are one
// workspace's departure from what this page sets, so they belong beside that
// workspace: `WorkspaceProviderKeys`, on the Workspaces page, which has already
// asked "which workspace" before it shows any of it.

/** A key's editable fields, seeded from a row when one is being edited. */
interface KeyDraft {
  provider: string
  name: string
  /** Blank leaves it to the gateway, which makes it from the name. */
  slug: string
  apiKey: string
  apiBase: string
  /** The JSON escape hatch: whatever the provider's typed fields do not own. */
  clientArgs: string
  /** The typed `client_args` entries, keyed by SDK keyword argument. */
  credentials: CredentialFieldValues
  /** Typed secrets already stored, so blank means "keep it" rather than "clear it". */
  redacted: string[]
  /** The credential the address's own proxy wants, if it has one. */
  endpointAuth: EndpointAuthDraft
  zeroDataRetention: boolean
}

const EMPTY_DRAFT: KeyDraft = {
  provider: "",
  name: "",
  slug: "",
  apiKey: "",
  apiBase: "",
  clientArgs: "",
  credentials: {},
  redacted: [],
  endpointAuth: EMPTY_ENDPOINT_AUTH,
  zeroDataRetention: false,
}

function draftFrom(key: OrgProviderKey): KeyDraft {
  // The registry's fields come out of the stored JSON and into their own
  // controls; everything else stays in the textarea it was entered in.
  const { typed, rest, redacted } = splitClientArgs(
    credentialFieldsFor(key.provider),
    key.client_args,
  )
  return {
    provider: key.provider,
    name: key.name,
    slug: key.slug ?? "",
    // Never prefilled: the gateway stores the ciphertext and returns `last4`,
    // so there is nothing to prefill with. Blank on save means "leave it".
    apiKey: "",
    apiBase: key.api_base ?? "",
    clientArgs: formatClientArgs(rest),
    credentials: typed,
    redacted,
    endpointAuth: endpointAuthDraftFrom(key.endpoint_auth),
    zeroDataRetention: key.zero_data_retention,
  }
}

function KeyForm({
  isOpen,
  editing,
  onClose,
}: {
  isOpen: boolean
  /** The key being edited, or null when the form is creating one. */
  editing: OrgProviderKey | null
  onClose: () => void
}) {
  const create = useCreateOrgProviderKey()
  const update = useUpdateOrgProviderKey()
  const [draft, setDraft] = useState<KeyDraft>(() =>
    editing ? draftFrom(editing) : EMPTY_DRAFT,
  )

  const parsedClientArgs = parseClientArgs(draft.clientArgs)
  const clientArgsError = parsedClientArgs.ok ? null : parsedClientArgs.error
  const credentialFields = credentialFieldsFor(draft.provider)
  const credentialErrors = validateCredentialFields(
    credentialFields,
    draft.credentials,
    draft.redacted,
  )
  const spec = credentialSpecFor(draft.provider)
  const isPending = create.isPending || update.isPending
  // The whole draft against what the form was seeded with, so a guard cannot
  // miss a field the form grows later.
  const { isDirty } = useDirtySnapshot(draft)
  // A credential belongs to a base URL the organization chose. With no base
  // URL the fields are not shown, and a field that is not shown decides
  // nothing: neither whether the form saves nor what it sends.
  const endpointAuth =
    draft.apiBase.trim() === "" ? EMPTY_ENDPOINT_AUTH : draft.endpointAuth
  // The credential as it would be sent, not the draft field: clearing the base
  // URL takes the credential with it, and that is a change the save must carry.
  const { isDirty: endpointAuthChanged } = useDirtySnapshot(endpointAuth)

  // A move is a new address, as the gateway reads it: clearing the address
  // takes the credentials with it rather than carrying them anywhere. Named
  // once because every stored credential the key holds is held to it.
  const addressMoved =
    editing !== null &&
    draft.apiBase.trim() !== "" &&
    draft.apiBase.trim() !== (editing.api_base ?? "")

  // The gateway refuses a credential the key cannot carry to this address, so
  // the field that has to change is where it is said.
  const addressError = endpointAuthAddressError(draft.apiBase, endpointAuth)
  // A stored API key does not travel to an address nobody proved they hold.
  const apiKeyNeededAgain = addressMoved && Boolean(editing?.last4)

  const canSubmit =
    addressError === undefined &&
    parsedClientArgs.ok &&
    Object.keys(credentialErrors).length === 0 &&
    draft.name.trim() !== "" &&
    (editing !== null || draft.provider !== "") &&
    !(editing?.slug && draft.apiBase.trim() === "") &&
    // The gateway refuses to carry any stored credential to an address the
    // person saving never proved they hold, and it names each one that is
    // missing. A hidden `client_args` credential is deliberately not checked
    // here: whether a stored one survives turns on masking rules the gateway
    // owns, and a copy of those would drift from them, so its refusal is what
    // reports that case.
    !(addressMoved && Boolean(editing?.last4) && draft.apiKey === "") &&
    isEndpointAuthComplete(endpointAuth, {
      hasStoredSecret: Boolean(editing?.endpoint_auth?.last4),
      addressMoved,
    })

  const submit = () => {
    if (!parsedClientArgs.ok) return
    const apiBase = draft.apiBase.trim()
    // The typed fields and the textarea are two views of one `client_args`
    // object, so they are recombined before it goes out.
    const clientArgs = mergeCredentialFields(
      draft.credentials,
      parsedClientArgs.value,
      draft.redacted,
    )
    const slug = draft.slug.trim()
    const headerName = endpointAuth.headerName.trim()
    // Null rather than omitted, so clearing the header clears the credential.
    // The secret is sent only when retyped, as the API key is.
    const endpointAuthBody =
      headerName === ""
        ? null
        : {
            method: "static_header" as const,
            header_name: headerName,
            expires_at: endpointAuthExpiresAt(
              endpointAuth,
              editing?.endpoint_auth ?? null,
            ),
            ...(endpointAuth.secret !== ""
              ? { secret: endpointAuth.secret }
              : {}),
          }
    if (editing) {
      const body: UpdateOrgProviderKeyRequest = {
        name: draft.name.trim(),
        api_base: apiBase === "" ? null : apiBase,
        client_args: clientArgs,
        zero_data_retention: draft.zeroDataRetention,
      }
      // Omitted rather than sent as null when it was left blank: an explicit
      // null clears the stored credential, and "I did not retype the secret" is
      // not a request to delete it.
      if (draft.apiKey !== "") body.api_key = draft.apiKey
      // Sent only where the credential changed, for the same reason. The date
      // field holds minutes, so resending an untouched credential would rewrite
      // a stored rotation date that carried seconds.
      //
      // A stored credential this deployment cannot read is not in the draft, so
      // the draft never differs from it and nothing would be sent. Such a save
      // carries the credential whether or not the fields were touched, which is
      // what lets one be removed at all.
      if (endpointAuthChanged || editing.endpoint_auth_unreadable) {
        body.endpoint_auth = endpointAuthBody
      }
      update.mutate({ keyId: editing.id, body }, { onSuccess: onClose })
      return
    }
    const body: CreateOrgProviderKeyRequest = {
      provider: draft.provider,
      name: draft.name.trim(),
      api_key: draft.apiKey === "" ? null : draft.apiKey,
      api_base: apiBase === "" ? null : apiBase,
      slug: apiBase !== "" && slug !== "" ? slug : null,
      client_args: clientArgs,
      endpoint_auth: endpointAuthBody,
      zero_data_retention: draft.zeroDataRetention,
    }
    create.mutate(body, { onSuccess: onClose })
  }

  return (
    <FormDialog
      isOpen={isOpen}
      onOpenChange={(open) => {
        if (!open) onClose()
      }}
      title={editing ? "Edit provider key" : "New provider key"}
      // The key it is about, where the title used to carry it inline. A dialog
      // title is a noun phrase.
      description={editing ? editing.name : undefined}
      submitLabel={editing ? "Save" : "Add provider key"}
      onSubmit={submit}
      isPending={isPending}
      isSubmitDisabled={!canSubmit}
      isDirty={isDirty}
      error={create.error ?? update.error}
    >
      {editing ? (
        // The provider is part of the key's identity (it is half of the
        // uniqueness constraint and the whole of what dispatch matches on),
        // and the API's update body cannot change it.
        <div className="flex flex-col gap-1">
          <span className="text-body">Provider</span>
          <span className="text-sm text-muted">
            {editing.provider}. Create a second key to use another provider.
          </span>
        </div>
      ) : (
        <ProviderComboBox
          label="Provider"
          value={draft.provider}
          // The typed fields belong to the provider, so a change to it drops
          // values that no longer have a field to sit in.
          onChange={(provider) =>
            setDraft({ ...draft, provider, credentials: {}, redacted: [] })
          }
          excludeIds={BYO_UNSUPPORTED_PROVIDERS}
          description="Which upstream this credential is for. The gateway matches it against the provider half of a model name."
        />
      )}

      <Field
        label="Name"
        value={draft.name}
        onChange={(name) => setDraft({ ...draft, name })}
        isRequired
        placeholder="Production"
        description="What this key is called in the organization. Unique per provider, so a second OpenAI key needs a different name."
      />

      <SecretField
        // Named for what the provider actually calls its credential, where that
        // is not an opaque API key (Bedrock's is a bearer token).
        label={spec?.apiKeyLabel ?? "API key"}
        value={draft.apiKey}
        onChange={(apiKey) => setDraft({ ...draft, apiKey })}
        isRequired={apiKeyNeededAgain}
        placeholder={
          editing?.last4 && !apiKeyNeededAgain
            ? `Keep ••••${editing.last4}`
            : undefined
        }
        description={[
          apiKeyNeededAgain
            ? "Enter it again: it goes to the new address."
            : editing
              ? "Encrypted at rest and never shown again. Leave blank to keep the current key."
              : "Encrypted at rest and never shown again; only the last 4 characters come back.",
          spec?.apiKeyHelpText,
        ]
          .filter(Boolean)
          .join(" ")}
      />

      {/* The endpoint is chosen at creation: a key for the provider's own one
          cannot move to another, and one with its own prefix keeps a URL. */}
      {editing && !editing.slug && !editing.api_base ? null : (
        <Field
          label="API base URL"
          value={draft.apiBase}
          onChange={(apiBase) => setDraft({ ...draft, apiBase })}
          isRequired={Boolean(editing?.slug)}
          placeholder="https://api.example.com/v1"
          description={
            editing
              ? "A new URL needs every credential on this key entered again, because they will be sent there."
              : "Optional. Point this key at a compatible endpoint of your own instead of the provider's default."
          }
          isInvalid={addressError !== undefined}
          errorMessage={addressError}
        />
      )}

      {/* A key with its own endpoint is a different service, so requests name
          it by a prefix of its own rather than by the provider it speaks. Fixed
          once set, because clients already send it. */}
      {editing?.slug ? (
        <div className="flex flex-col gap-1">
          <span className="text-body">Request prefix</span>
          <code className="font-mono text-caption">{editing.slug}:</code>
        </div>
      ) : draft.apiBase.trim() !== "" ? (
        <Field
          label="Request prefix"
          value={draft.slug}
          onChange={(slug) => setDraft({ ...draft, slug })}
          placeholder="Made from the name"
          description="Requests reach this key's models as prefix:model. Left blank, one is made from the name and shown after saving. It cannot change later."
        />
      ) : null}

      {/* A proxy sits in front of an address the organization chose, so the
          credential for it is asked for only where there is one. */}
      {draft.apiBase.trim() === "" ? null : (
        <EndpointAuthFields
          value={endpointAuth}
          onChange={(endpointAuth) => setDraft({ ...draft, endpointAuth })}
          stored={editing?.endpoint_auth ?? null}
          storedIsUnreadable={editing?.endpoint_auth_unreadable ?? false}
          addressMoved={addressMoved}
        />
      )}

      <ZeroDataRetentionField
        isSelected={draft.zeroDataRetention}
        onChange={(zeroDataRetention) =>
          setDraft({ ...draft, zeroDataRetention })
        }
      />

      {/* What this provider needs beyond a key, asked for by name rather than
          left to the JSON below. */}
      <ProviderCredentialFields
        provider={draft.provider}
        values={draft.credentials}
        onChange={(credentials) => setDraft({ ...draft, credentials })}
        errors={credentialErrors}
        redacted={draft.redacted}
      />

      <ClientArgsField
        value={draft.clientArgs}
        onChange={(clientArgs) => setDraft({ ...draft, clientArgs })}
        error={clientArgsError}
      />
    </FormDialog>
  )
}

/** The period in force, else the next one. The API lists newest start first. */
function periodToEdit(
  rows: readonly OrganizationPricingOverride[],
  modelKey: string,
): OrganizationPricingOverride | undefined {
  const now = Date.now()
  const open = rows.filter(
    (row) =>
      row.model_key === modelKey &&
      (!row.effective_to || Date.parse(row.effective_to) > now),
  )
  // Of two in force, requests are billed at the one that started last.
  return (
    open.find((row) => Date.parse(row.effective_from) <= now) ?? open.at(-1)
  )
}

export function OrganizationProvidersPage() {
  const context = useOrganizationContext()
  // The server gates the list and writes on the organization role alone;
  // operating the deployment grants none.
  const canEdit = canManage(context.data)
  const keys = useOrgProviderKeys(canEdit)
  // Same gate the `/providers` page applies, for the same reason: without
  // `OTARI_SECRET_KEY` the gateway cannot encrypt a credential, so the write
  // would fail at submit time.
  const secretKeyConfigured = useProviderKeyEncryption()
  const archive = useArchiveOrgProviderKey()
  const restore = useRestoreOrgProviderKey()
  const toast = useToast()
  const remove = useDeleteOrgProviderKey()
  const setDefault = useSetOrgProviderKeyDefault()
  const unsetDefault = useUnsetOrgProviderKeyDefault()

  const [adding, setAdding] = useState(false)
  const [addOpenCount, setAddOpenCount] = useState(0)
  const [editingId, setEditingId] = useState<string>()
  const [showArchived, setShowArchived] = useState(false)
  const [pendingDelete, setPendingDelete] = useState<OrgProviderKey>()
  // Which key's models are open, and which model's rate is being edited. Both
  // in the URL: an expanded panel is worth sharing, and `?override=` is a
  // contract the Models detail page links into.
  const url = useUrlState(URL_DEFAULTS)
  const expandedKeyId = url.get("provider")
  // Snapped to an offered size, the way ActivityPage snaps its own: a
  // hand-edited or stale `models_size` must not reach the API as a limit it
  // never offers, or leave the rows-per-page select showing a value it does not.
  const modelsPage = Math.max(0, url.getNumber("models_page"))
  const modelsSize =
    PAGE_SIZE_OPTIONS.find((size) => size === url.getNumber("models_size")) ??
    PAGE_SIZE_OPTIONS[0]
  const ratingModelKey = url.get("override")
  // Narrowed to the model being edited, and read only while one is. Every
  // period of that model is what the editor needs, and the first page of the
  // whole table is not that: an organization with more overrides than fit in it
  // would open a create form over a rate that already exists, and the save
  // would earn the 409 the overlap check exists to prevent.
  const overrides = useOrganizationPricing(
    0,
    OVERRIDE_PAGE_SIZE,
    canEdit && ratingModelKey !== "",
    ratingModelKey,
  )
  // The model whose rates were read for this opening. The editor keeps the row
  // it mounts on, so a cached answer is not enough, and a later reread must not
  // unmount it.
  const [ratesReadFor, setRatesReadFor] = useState("")
  const isRatesAnswerNew =
    overrides.isSuccess && !overrides.isPlaceholderData && !overrides.isFetching
  if (
    ratesReadFor !== ratingModelKey &&
    (ratingModelKey === "" || isRatesAnswerNew)
  ) {
    setRatesReadFor(ratingModelKey)
  }

  // Bumped on each open, and the create form is keyed on it, so the draft (the
  // plaintext secret included) is fresh every time and untouched through the
  // exit: the dialog keeps its content while it animates out, so clearing on
  // the way out would blank the body in front of the operator. The mutation is
  // inside `KeyForm`, below the key, so a previous refusal's banner goes with
  // it. See dialogs.md, "A draft is fresh on every open and untouched through
  // the exit".
  const openAdd = () => {
    setEditingId(undefined)
    setAddOpenCount((n) => n + 1)
    setAdding(true)
  }

  const editingTarget = useHeldDialogTarget(
    keys.data?.find((key) => key.id === editingId),
  )
  const editing = editingTarget.held
  const archivedCount = (keys.data ?? []).filter((key) =>
    Boolean(key.archived_at),
  ).length
  const rows = (keys.data ?? []).filter(
    (key) => showArchived || !key.archived_at,
  )
  // The key whose models are open, if it is on the table: an archived key's
  // id can sit in the URL while archived rows are hidden.
  const expandedKey = rows.find((key) => key.id === expandedKeyId)
  // Archived keys are excluded: one that is out of use is not a problem to
  // report, and counting it would keep the banner up after the fix.
  const unreadableCount = (keys.data ?? []).filter(
    (key) => !key.usable && !key.archived_at,
  ).length

  const columns: DataTableColumn<OrgProviderKey>[] = [
    {
      id: "name",
      header: "Name",
      isRowHeader: true,
      cell: (row) => (
        // The marker states what is true, not what is missing: a key that is
        // the organization's default is marked, and one that is merely
        // available carries nothing. Archived takes the subtle dot, because it
        // is a row still present rather than a problem.
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span className="font-medium text-foreground">{row.name}</span>
          {row.is_org_default ? (
            <span className="flex items-center gap-2 text-mono-caption text-muted">
              <Dot className="bg-accent" />
              DEFAULT
            </span>
          ) : null}
          {row.zero_data_retention ? (
            <span className="flex items-center gap-2 text-mono-caption text-muted">
              <Dot className="bg-text-subtle" />
              ZERO DATA RETENTION
            </span>
          ) : null}
          {row.archived_at ? (
            <span className="flex items-center gap-2 text-mono-caption text-subtle">
              <Dot className="bg-text-subtle" />
              ARCHIVED
            </span>
          ) : null}
          {/* The exception to the rule above, because this one *is* a problem:
              the key cannot be served as it stands, so it serves nothing and
              its models are absent from the catalog. Nothing else on the page
              says so, and the row is otherwise indistinguishable from a working
              one. Not named for one cause: a credential that will not decrypt
              is the common one, and a row whose own fields make it unservable
              lands here too. */}
          {row.usable ? null : (
            <span className="flex items-center gap-2 text-mono-caption text-danger">
              <Dot className="bg-danger" />
              UNREADABLE
            </span>
          )}
        </div>
      ),
    },
    {
      id: "provider",
      header: "Provider",
      // The vendor's own spelling; the id stays what the form and the API use.
      cell: (row) => (
        <span className="flex items-center gap-2 text-muted">
          {providerDisplayName(row.provider)}
          {row.slug ? (
            <code className="font-mono text-caption">{row.slug}:</code>
          ) : null}
        </span>
      ),
    },
    {
      id: "serving",
      header: "Serving",
      // A key that offers nothing has never been narrowed and reaches whatever
      // its provider serves, so it has no count to show. One that offers models
      // and serves none refuses every request through it, which is the state
      // worth flagging before the first request finds it.
      cell: (row) =>
        row.offered_count === 0 ? (
          <span className="text-subtle">all models</span>
        ) : row.serving_count === 0 && !row.archived_at ? (
          <span className="flex items-center gap-2 text-danger">
            <Dot className="bg-danger" />
            {`0 of ${row.offered_count} serving`}
          </span>
        ) : (
          <span className="text-muted">
            {`${row.serving_count} of ${row.offered_count} serving`}
          </span>
        ),
    },
    {
      id: "api_key",
      header: "API key",
      cell: (row) => (
        <code className="text-muted">
          {row.last4 ? `••••${row.last4}` : "none set"}
        </code>
      ),
    },
    {
      id: "api_base",
      header: "API base",
      // The credential its proxy wants sits under the address it fronts, rather
      // than in a column of its own that most keys would leave blank.
      cell: (row) => (
        <div className="flex flex-col gap-0.5">
          <span className="text-muted">
            {row.api_base ?? "provider default"}
          </span>
          <EndpointAuthMark
            auth={row.endpoint_auth}
            isUnreadable={row.endpoint_auth_unreadable}
          />
        </div>
      ),
    },
    {
      id: "created",
      header: "Created",
      cell: (row) => (
        <span className="text-muted">{formatRelative(row.created_at)}</span>
      ),
    },
  ]

  // Appended rather than declared with the rest and rendered empty: a column of
  // blank cells reads as actions that failed to load.
  if (canEdit) {
    columns.push({
      id: "actions",
      header: "Actions",
      align: "end",
      cell: (row) => (
        <RowActionRow>
          {row.archived_at ? (
            <>
              <RowAction
                icon={FiRotateCcw}
                label="Restore"
                isDisabled={restore.isPending}
                onPress={() => restore.mutate(row.id)}
              />
              {/* Permanent, and the only place it is offered: the API
                    accepts a delete for an archived key alone. */}
              <RowAction
                icon={FiTrash2}
                label="Delete…"
                isDestructive
                onPress={() => setPendingDelete(row)}
              />
            </>
          ) : (
            <>
              <RowAction
                icon={FiList}
                label="Models"
                ariaLabel={`Models on ${row.name}`}
                onPress={() =>
                  url.patch({
                    provider: expandedKeyId === row.id ? "" : row.id,
                    // A different provider's panel starts at its own first page,
                    // on every model.
                    models_page: "0",
                    models_type: "",
                    models_serving: "",
                    models_q: "",
                  })
                }
              />
              {/* A key named by its own prefix is no provider's default. */}
              {row.slug ? null : (
                <RowAction
                  icon={row.is_org_default ? FilledStar : FiStar}
                  label={
                    row.is_org_default
                      ? "Default provider, click to remove"
                      : "Make default provider"
                  }
                  isDisabled={setDefault.isPending || unsetDefault.isPending}
                  onPress={() =>
                    (row.is_org_default ? unsetDefault : setDefault).mutate(
                      row.id,
                    )
                  }
                />
              )}
              <RowAction
                icon={FiEdit2}
                label="Edit…"
                onPress={() => {
                  setAdding(false)
                  setEditingId(row.id)
                }}
              />
              {/* Archive rather than delete: it is reversible, it is what
                    clears the default, and it is the step the API requires
                    before a key can be removed for good. */}
              <ConfirmRowAction
                icon={FiArchive}
                label="Archive"
                confirmLabel="Archive"
                isPending={archive.isPending}
                onConfirm={() =>
                  // The call's own promise, which still settles after the page
                  // is left, where a per-call `onSuccess` would not run.
                  archive
                    .mutateAsync(row.id)
                    .then(() => {
                      if (editingId === row.id) setEditingId(undefined)
                      // Archive clears the default and restore does not set it
                      // back, so a default key's Undo would not undo it.
                      if (row.is_org_default) return
                      toast.show({
                        title: "Key archived",
                        description: row.name,
                        actionLabel: "Undo",
                        onAction: () => restore.mutate(row.id),
                      })
                    })
                    .catch(() => {})
                }
              />
            </>
          )}
        </RowActionRow>
      ),
    })
  }

  return (
    <PageStack>
      <PageIntro
        title="Inference providers"
        action={
          canEdit ? (
            <Button
              // Visible while the dialog is open; disabled rather than hidden
              // without a server secret key, which is the rule for a control
              // that carries its own reason nearby.
              variant="primary"
              isDisabled={!secretKeyConfigured}
              onPress={openAdd}
            >
              Add provider key
            </Button>
          ) : null
        }
      />

      <ErrorBanner
        error={
          context.error ??
          keys.error ??
          overrides.error ??
          archive.error ??
          restore.error ??
          setDefault.error ??
          unsetDefault.error
        }
      />

      {/* Held back until the context has actually answered: `canEdit` is false
          while the role is still resolving, and a banner that flashes "you may
          not do this" on every load would be telling most people the opposite
          of the truth. */}
      {context.data && !canEdit ? (
        <InfoBanner>
          Only organization owners and admins can see this organization's
          provider keys.
        </InfoBanner>
      ) : null}

      {/* Gated on `canEdit` as well: a member who cannot add a key has nothing
          to do about a missing server setting, and the sentence would only tell
          them that a control they never see is disabled. */}
      {canEdit && !secretKeyConfigured ? (
        <InfoBanner tone="warning">
          <code>OTARI_SECRET_KEY</code> is not set, so provider keys can't be
          encrypted at rest and adding one from the dashboard is disabled. Set
          it on the server and restart.
        </InfoBanner>
      ) : null}

      {/* The other half of the same setting: the key is set, and it is not the
          one these credentials were encrypted under, so nothing here can be
          decrypted. Worth its own sentence because every other signal on the
          page reads normal, while the models these providers serve are missing
          from the catalog entirely. */}
      {canEdit && secretKeyConfigured && unreadableCount > 0 ? (
        <InfoBanner tone="warning">
          {unreadableCount === 1
            ? "One provider key cannot be served as it stands, so it serves nothing and its models are absent from the catalog."
            : `${unreadableCount} provider keys cannot be served as they stand, so they serve nothing and their models are absent from the catalog.`}{" "}
          The usual cause is <code>OTARI_SECRET_KEY</code> changing since they
          were stored. One key seals every stored credential, so re-enter both
          the API key and the endpoint credential on each that carries one. A
          key the row itself makes unservable, such as one whose address the
          credential it holds may not be sent to, is fixed by editing the key
          rather than by re-entering it.
        </InfoBanner>
      ) : null}

      <KeyForm
        key={addOpenCount}
        isOpen={adding && secretKeyConfigured}
        editing={null}
        onClose={() => setAdding(false)}
      />
      {editing ? (
        // Remounted per row: the draft is seeded from the key once, so editing a
        // second key would otherwise open with the first one's values.
        <KeyForm
          key={`${editing.id}:${editingTarget.generation}`}
          isOpen={editingTarget.isOpen}
          editing={editing}
          onClose={() => setEditingId(undefined)}
        />
      ) : null}

      {/* The page is a stack of bands that set their own spacing, so this one
          carries its own air rather than taking it from a column gap. */}
      {archivedCount > 0 ? (
        <div className="pb-3">
          <Checkbox isSelected={showArchived} onChange={setShowArchived}>
            Show archived ({archivedCount})
          </Checkbox>
        </div>
      ) : null}

      {/* Withheld from a member along with the read that fills it: the banner
          above is their whole answer, and an empty table would tell them the
          organization has no keys rather than that they cannot see them. Drawn
          as loading while the role is still resolving, so an admin's first
          paint is the table they are about to get rather than an empty state,
          and withheld again if the context read is what failed, since neither
          an empty table nor a spinner is a true answer there. */}
      {canEdit || context.isPending ? (
        <TableScrollFrame className="otari-provider-keys-table">
          <DataTable
            ariaLabel="Organization provider keys"
            mobileLayout="cards"
            columns={columns}
            rows={rows}
            getRowKey={(row) => row.id}
            isLoading={context.isPending || keys.isLoading}
            emptyContent="No provider keys yet. Add one to let every workspace in this organization call that provider."
          />
        </TableScrollFrame>
      ) : null}

      {/* Below the table rather than inside it as a detail row: the key table
          is wider than its frame on a narrow screen and scrolls sideways, and a
          row inside it scrolls along and is clipped. Out here the panel takes
          the page's width and its own table scrolls in its own frame. Keyed by
          the row so a jump to another key remounts the panel rather than
          carrying the previous key's state over. */}
      {expandedKey ? (
        <Section
          key={expandedKey.id}
          aria-label={`Models on ${expandedKey.name}`}
        >
          <ProviderModelsPanel
            providerKey={expandedKey}
            canEdit={canEdit}
            onEditRate={(model) =>
              url.patch({
                override: `${expandedKey.slug ?? expandedKey.provider}:${model.model}`,
              })
            }
            page={modelsPage}
            pageSize={modelsSize}
            onPageChange={(next) => url.patch({ models_page: String(next) })}
            onPageSizeChange={(size) =>
              url.patch({ models_size: String(size), models_page: "0" })
            }
            kind={kindFilterOf(url.get("models_type"))}
            onKindChange={(next) =>
              url.patch({ models_type: next, models_page: "0" })
            }
            serving={servingFilterOf(url.get("models_serving"))}
            onServingChange={(next) =>
              url.patch({ models_serving: next, models_page: "0" })
            }
            search={url.get("models_q")}
            onSearchChange={(next) =>
              url.patch({ models_q: next, models_page: "0" })
            }
          />
        </Section>
      ) : null}

      <ConfirmDialog
        isOpen={pendingDelete !== undefined}
        // Cleared on the way out: a refusal otherwise sits on the mutation and
        // greets the next row's confirm as if that row had failed.
        onOpenChange={(open) => {
          if (open) return
          setPendingDelete(undefined)
          remove.reset()
        }}
        heading="Delete provider key"
        body={
          pendingDelete
            ? `${pendingDelete.name} and its stored ${pendingDelete.provider} credential are removed for good. Archiving is the reversible step; this one cannot be undone.`
            : null
        }
        confirmLabel="Delete permanently"
        isPending={remove.isPending}
        error={remove.error}
        onConfirm={() => {
          if (!pendingDelete) return
          remove.mutate(pendingDelete.id, {
            onSuccess: () => setPendingDelete(undefined),
          })
        }}
      />

      {/* The organization's own rate for one model, opened from a model row or
          from the Models detail page's "Set your rate…" action. Mounted here
          rather than inside the panel because the panel lives in a table cell,
          and a dialog rendered from one closes with the row that opened it.

          Not mounted until *this model's* rates are in hand. The editor reads
          its start values once, when it mounts, and `?override=` is in the URL a
          render before the read answering it settles: mounted early it seeds
          itself from nothing and keeps that, showing an admin an empty form over
          a rate that exists and replacing it on save.

          `isSuccess` alone is not that condition. The read is narrowed per model
          and keeps the previous model's rows as placeholder data while the next
          one is in flight, so opening a second model is a success carrying the
          first model's answer, which holds no row for the second. A read that
          fails leaves it unmounted and says so in the banner above. */}
      {canEdit && ratesReadFor === ratingModelKey ? (
        <PricingOverrideDialog
          key={ratingModelKey}
          isOpen={ratingModelKey !== ""}
          onOpenChange={(open) => {
            if (!open) url.patch({ override: "" })
          }}
          editing={periodToEdit(overrides.data?.data ?? [], ratingModelKey)}
          initialModelKey={ratingModelKey}
          existing={overrides.data?.data ?? []}
          onSaved={() => url.patch({ override: "" })}
        />
      ) : null}
    </PageStack>
  )
}
