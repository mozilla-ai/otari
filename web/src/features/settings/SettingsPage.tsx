import {
  AlertDialog,
  Button,
  buttonVariants,
  Input,
  Label,
  TextField,
} from "@heroui/react"
import { useQueryClient } from "@tanstack/react-query"
import { Fragment, useEffect, useRef, useState } from "react"
import type { ConfigField, UpdateSettingsRequest } from "@/client"
import { CONCEALED_SECRET, CopyField } from "@/design-system/actions/CopyField"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { PageLoading } from "@/design-system/feedback/PageLoading"
import { Checkbox } from "@/design-system/forms/Checkbox"
import { INPUT_CLASS } from "@/design-system/forms/inputClass"
import { Toggle } from "@/design-system/forms/Toggle"
import { PageIntro } from "@/design-system/layout/PageIntro"
import { SettingsGroup } from "@/design-system/layout/SettingsGroup"
import { Toolbar } from "@/design-system/layout/Toolbar"
import { FilterSelect } from "@/design-system/navigation/FilterSelect"
import { CountryDatabaseCard } from "@/features/settings/CountryDatabaseCard"
import { MailDeliveryCard } from "@/features/settings/MailDeliveryCard"
import { MaintenanceModeCard } from "@/features/settings/MaintenanceModeCard"
import { RateLimitsCard } from "@/features/settings/RateLimitsCard"
import { UpdateCheckCard } from "@/features/settings/UpdateCheckCard"
import { useRotateMasterKey } from "@/shared/api/auth"
import {
  useHostedProviders,
  useReencryptHostedProviders,
} from "@/shared/api/hostedProviders"
import {
  countryDatabaseQuery,
  mailSettingsQuery,
  maintenanceModeQuery,
  useSettings,
  useUpdateSettings,
} from "@/shared/api/settings"
import { updateCheckQuery } from "@/shared/api/updateCheck"
import { useSurfaces } from "@/shared/hooks/useDeployment"

// A single settable field maps onto one key of UpdateSettingsRequest. The keys
// come from the backend's `settable` marking, so cast at this one boundary.
function settableUpdate(
  key: string,
  value: boolean | number | string | null,
): UpdateSettingsRequest {
  return { [key]: value } as UpdateSettingsRequest
}

// Whether `needle` appears as an ordered subsequence of `haystack` (fuzzy match).
function isSubsequence(needle: string, haystack: string): boolean {
  let i = 0
  for (const char of haystack) {
    if (char === needle[i]) i += 1
    if (i === needle.length) return true
  }
  return needle.length === 0
}

// A field matches the query when every whitespace-separated term is either a
// substring of the field's key/description/group or a fuzzy subsequence of its
// key (so "mctts" finds "model_cache_ttl_seconds"). An empty query matches all.
export function fieldMatches(field: ConfigField, query: string): boolean {
  return textMatches(
    `${field.key} ${field.description ?? ""} ${field.group}`,
    field.key,
    query,
  )
}

function textMatches(text: string, name: string, query: string): boolean {
  const q = query.trim().toLowerCase()
  if (q === "") return true
  const haystack = text.toLowerCase()
  const key = name.toLowerCase().replace(/[^a-z0-9]/g, "")
  return q
    .split(/\s+/)
    .every((term) => haystack.includes(term) || isSubsequence(term, key))
}

// The server's `SettingsGroup.RATE_LIMITING`. The rules card follows it.
const RATE_LIMITING_GROUP = "Rate limiting & CORS"

/** Whether a search finds the rate limit rules card, which no config field stands for. */
export function rateLimitRulesMatch(query: string): boolean {
  return textMatches(
    `rate_limits rate limit rules requests tokens per minute in flight ${RATE_LIMITING_GROUP}`,
    "rate_limits",
    query,
  )
}

/**
 * The index of the shown group the rules card follows, or -1 to put it first.
 *
 * It follows the rate limiting group, and when a filter hides that group it
 * keeps its place among the groups still shown. A deployment whose settings
 * name no such group gets the card after them all.
 */
export function rulesCardAfter(
  shown: { name: string }[],
  all: { name: string }[],
): number {
  const order = all.map((group) => group.name)
  const anchor = order.indexOf(RATE_LIMITING_GROUP)
  if (anchor === -1) return shown.length - 1
  return shown.reduce(
    (after, group, index) =>
      order.indexOf(group.name) <= anchor ? index : after,
    -1,
  )
}

// The text a control shows over a committed server value.
//
// A committed value that moves replaces the draft, so a field nobody is editing
// follows the server. An unsaved edit stands, so another operator's change (any
// save on this page writes the whole settings payload back) does not take a
// half-typed value out from under the cursor. Adjusting state during render is
// React's answer for a reset conditioned on a value, and the shape
// `design-system/forms/ComboBoxField.tsx` uses.
function useDraft(committed: string) {
  const [draft, setDraft] = useState(committed)
  const [lastSeenValue, setLastSeenValue] = useState(committed)
  if (committed !== lastSeenValue) {
    setLastSeenValue(committed)
    if (draft === lastSeenValue) setDraft(committed)
  }
  return [draft, setDraft] as const
}

// A numeric setting (int or float) with an explicit Save, so a mistyped value is
// not applied on every keystroke.
function NumberSetting({
  field,
  onSave,
  disabled,
}: {
  field: ConfigField
  onSave: (value: number) => void
  disabled?: boolean
}) {
  const committed = typeof field.value === "number" ? field.value : 0
  const [draft, setDraft] = useDraft(String(committed))
  const isFloat = field.type === "float"

  const parsed = Number(draft)
  const wellFormed =
    draft.trim() !== "" &&
    Number.isFinite(parsed) &&
    (isFloat || Number.isInteger(parsed))
  // Gate against the field's own lower bound so a gt=0 field disables Save at 0
  // rather than round-tripping to a 422. Falls back to >= 0 when no bound is
  // declared (every current numeric field declares one).
  const ge = field.minimum ?? undefined
  const gt = field.exclusive_minimum ?? undefined
  const withinBounds =
    gt !== undefined
      ? parsed > gt
      : ge !== undefined
        ? parsed >= ge
        : parsed >= 0
  const isValid = wellFormed && withinBounds
  const hasChanged = isValid && parsed !== committed

  return (
    <div className="flex items-center gap-2">
      <Input
        type="number"
        min="0"
        step={isFloat ? "any" : "1"}
        inputMode={isFloat ? "decimal" : "numeric"}
        aria-label={field.key}
        value={draft}
        disabled={disabled}
        onChange={(event) => setDraft(event.target.value)}
        className={`w-28 text-right tabular-nums ${INPUT_CLASS}`}
      />
      <Button
        size="sm"
        variant="primary"
        aria-label={`Save ${field.key}`}
        isDisabled={disabled || !hasChanged}
        onPress={() => onSave(parsed)}
      >
        Save
      </Button>
    </div>
  )
}

// A free-text setting (a nullable string, e.g. vision_describe_model). Empty
// input clears the value to null. Saves only on Save, like the numeric control.
function TextSetting({
  field,
  onSave,
  disabled,
}: {
  field: ConfigField
  onSave: (value: string | null) => void
  disabled?: boolean
}) {
  const committed = typeof field.value === "string" ? field.value : ""
  const [draft, setDraft] = useDraft(committed)

  // What a save would store, as text: a box holding only whitespace clears the
  // value. Comparing and showing this rather than the raw text is what keeps
  // Save armed for a real change only, and what leaves the box reading the
  // value it just sent.
  const saved = draft.trim() === "" ? "" : draft
  const hasChanged = saved !== committed

  return (
    <div className="flex items-center gap-2">
      <input
        type="text"
        aria-label={field.key}
        value={draft}
        disabled={disabled}
        placeholder="unset"
        onChange={(event) => setDraft(event.target.value)}
        className={`w-56 ${INPUT_CLASS}`}
      />
      <Button
        size="sm"
        variant="primary"
        aria-label={`Save ${field.key}`}
        isDisabled={disabled || !hasChanged}
        onPress={() => {
          setDraft(saved)
          onSave(saved === "" ? null : saved)
        }}
      >
        Save
      </Button>
    </div>
  )
}

// Format a read-only value for display, distinguishing an unset field from an
// empty list and giving booleans an on/off reading.
function formatValue(field: ConfigField): string {
  const { value } = field
  if (value === null || value === undefined) {
    return "unset"
  }
  if (typeof value === "boolean") {
    return value ? "on" : "off"
  }
  if (Array.isArray(value)) {
    return value.length ? value.join(", ") : "none"
  }
  return String(value)
}

// The right-hand control for one field: an interactive control when settable
// (hot-changeable), otherwise the value plus a "startup-only" marker.
function SettingControl({
  field,
  patch,
  disabled,
}: {
  field: ConfigField
  patch: (body: UpdateSettingsRequest) => void
  disabled: boolean
}) {
  if (!field.settable) {
    return (
      <div className="flex min-w-0 items-center gap-2">
        {/* `break-all` because the values that reach this branch are paths and
            URLs, which hold no space to wrap at: without it the string's
            min-content width is its full length, which is what pushed the row
            past the card and squeezed the description column to a word a line
            (otari#809). */}
        <span className="min-w-0 break-all text-sm tabular-nums text-foreground">
          {formatValue(field)}
        </span>
        {/* A label, not a chip. A bordered capsule next to a value, on a
            surface that has no boxes on it, puts the shape to work where the
            type should be. `text-overline` is exactly that role and already
            carries the size, weight, tracking, uppercase and muted color. */}
        <span className="shrink-0 text-overline">startup-only</span>
      </div>
    )
  }

  if (field.type === "bool") {
    return (
      <Toggle
        isSelected={field.value === true}
        onChange={(next) => patch(settableUpdate(field.key, next))}
        label={field.key}
        isDisabled={disabled}
      />
    )
  }

  if (field.options && field.options.length > 0) {
    return (
      <FilterSelect
        ariaLabel={field.key}
        value={String(field.value ?? "")}
        onChange={(next) => patch(settableUpdate(field.key, next))}
        options={field.options.map((option) => ({
          value: option,
          label: option,
        }))}
      />
    )
  }

  if (field.type === "int" || field.type === "float") {
    return (
      <NumberSetting
        field={field}
        onSave={(value) => patch(settableUpdate(field.key, value))}
        disabled={disabled}
      />
    )
  }

  // A settable string without a fixed option set: a free-text (nullable) value.
  return (
    <TextSetting
      field={field}
      onSave={(value) => patch(settableUpdate(field.key, value))}
      disabled={disabled}
    />
  )
}

function ConfigRow({
  field,
  patch,
  disabled,
}: {
  field: ConfigField
  patch: (body: UpdateSettingsRequest) => void
  disabled: boolean
}) {
  return (
    // `flex-wrap` so the control drops to its own full-width line rather than
    // squeezing the description when the two cannot share one: the row is
    // full-bleed on the desk and 390px wide on a phone, and the second is where
    // a `w-56` control and a sentence stopped fitting side by side.
    <div className="flex flex-wrap items-start justify-between gap-6 py-4">
      <div className="min-w-0">
        {/* `break-words`: at a larger text size the longest keys are wider
            than a phone, and a snake_case name has no space to wrap at. */}
        <code className="font-mono text-body break-words">{field.key}</code>
        {field.description ? (
          // `max-w-prose` for the reason the page header carries one: these
          // rows became full-bleed with the rest of the page, and the longest
          // description here measured 1211px, about 175 characters to the line,
          // roughly twice a readable measure. The row still spans the page; the
          // sentence inside it does not have to.
          <p className="mt-1 max-w-prose text-caption">{field.description}</p>
        ) : null}
      </div>
      {/* `min-w-0`, not `shrink-0`: a column that refuses to shrink keeps its
          flex base size, so a long unbreakable value here carried the row past
          the card's right edge whatever the value's own span allowed. */}
      <div className="min-w-0 pt-0.5">
        <SettingControl field={field} patch={patch} disabled={disabled} />
      </div>
    </div>
  )
}

function MasterKeyRotationDialog({
  masterKey,
  error,
  isPending,
  onRegenerate,
  onClose,
}: {
  masterKey?: string
  error: Error | null
  isPending: boolean
  onRegenerate: (password: string) => void
  onClose: () => void
}) {
  const keyRef = useRef<HTMLInputElement | HTMLTextAreaElement | null>(null)
  const [password, setPassword] = useState("")

  useEffect(() => {
    if (masterKey === undefined) return
    // Focus without a selection: the key is concealed until it is asked for,
    // and selecting the stand-in would invite a Ctrl/Cmd-C that copies bullets.
    keyRef.current?.focus()
  }, [masterKey])

  return (
    <AlertDialog.Backdrop>
      <AlertDialog.Container placement="center" size="lg">
        <AlertDialog.Dialog>
          <AlertDialog.Header>
            <AlertDialog.Heading>
              {masterKey !== undefined
                ? "Master key regenerated"
                : "Regenerate master key?"}
            </AlertDialog.Heading>
          </AlertDialog.Header>
          <AlertDialog.Body className="flex flex-col gap-4">
            {masterKey !== undefined ? (
              <>
                <InfoBanner tone="warning">
                  Copy this key now. It is shown once and cannot be retrieved
                  again after you close this dialog.
                </InfoBanner>
                <p className="text-sm text-muted">
                  The previous master key has stopped working. This browser tab
                  now uses the new key.
                </p>
                <CopyField
                  label="New master key"
                  value={masterKey}
                  concealed={CONCEALED_SECRET}
                  fieldRef={keyRef}
                />
              </>
            ) : (
              <>
                <InfoBanner tone="warning">
                  This immediately invalidates the current dashboard master key.
                  Other signed-in dashboard sessions will need the new key to
                  continue.
                </InfoBanner>
                <p className="text-sm text-muted">
                  The replacement key will be shown once. Save it before closing
                  the next screen.
                </p>
                <TextField
                  value={password}
                  onChange={setPassword}
                  type="password"
                  isRequired
                  className="flex flex-col gap-1"
                >
                  <Label className="text-body">Your current password</Label>
                  <Input autoComplete="current-password" />
                </TextField>
                <p className="text-caption">
                  Regenerating hands this browser the deployment master key, so
                  the gateway asks for the same proof the bootstrap handover
                  does. An account with no password cannot rotate from here;
                  rotate with the master key instead.
                </p>
                <ErrorBanner error={error} />
              </>
            )}
          </AlertDialog.Body>
          <AlertDialog.Footer>
            {masterKey !== undefined ? (
              <Button variant="primary" onPress={onClose}>
                I&rsquo;ve saved this key
              </Button>
            ) : (
              <>
                <Button
                  variant="ghost"
                  isDisabled={isPending}
                  onPress={onClose}
                >
                  Cancel
                </Button>
                <Button
                  variant="danger"
                  isPending={isPending}
                  isDisabled={password === ""}
                  onPress={() => onRegenerate(password)}
                >
                  Regenerate key
                </Button>
              </>
            )}
          </AlertDialog.Footer>
        </AlertDialog.Dialog>
      </AlertDialog.Container>
    </AlertDialog.Backdrop>
  )
}

function MasterKeyRow({ source }: { source: "configured" | "generated" }) {
  const rotateMasterKey = useRotateMasterKey()
  const [dialogOpen, setDialogOpen] = useState(false)
  const [newKey, setNewKey] = useState<string | undefined>()
  const isGenerated = source === "generated"

  // Rotation revokes every dashboard session server-side and re-mints this
  // tab's session cookie on the response, so no client-side credential swap
  // is needed; the dialog only has to reveal the new key once. It hands this
  // session the deployment credential, so the gateway asks for the caller's
  // password, which the dialog collects before the request goes out.
  const rotate = (password: string) =>
    rotateMasterKey.mutate(password, {
      onSuccess: (result) => {
        setNewKey(result.master_key)
      },
    })

  const closeDialog = () => {
    setDialogOpen(false)
    setNewKey(undefined)
    rotateMasterKey.reset()
  }

  const onOpenChange = (isOpen: boolean) => {
    if (isOpen) {
      rotateMasterKey.reset()
      setDialogOpen(true)
    } else if (newKey === undefined) {
      closeDialog()
    }
  }

  return (
    <div className="flex flex-col gap-4 py-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <code className="text-sm font-medium text-foreground">
            master_key
          </code>
          <p className="mt-1 max-w-3xl text-caption">
            {isGenerated
              ? "This gateway uses its first-run generated dashboard key. Regeneration invalidates the current key immediately."
              : "This gateway uses a key managed through OTARI_MASTER_KEY or config.yml. Rotate it in configuration, then restart the gateway."}
          </p>
        </div>
        <AlertDialog isOpen={dialogOpen} onOpenChange={onOpenChange}>
          {isGenerated ? (
            <AlertDialog.Trigger
              className={buttonVariants({ size: "sm", variant: "danger" })}
            >
              Regenerate
            </AlertDialog.Trigger>
          ) : (
            <Button size="sm" variant="danger" isDisabled>
              Managed in configuration
            </Button>
          )}
          {dialogOpen ? (
            <MasterKeyRotationDialog
              masterKey={newKey}
              error={rotateMasterKey.error}
              isPending={rotateMasterKey.isPending}
              onRegenerate={rotate}
              onClose={closeDialog}
            />
          ) : null}
        </AlertDialog>
      </div>
    </div>
  )
}

function SecretKeyRow() {
  const hostedProviders = useHostedProviders()
  const reencrypt = useReencryptHostedProviders()
  // A configured hosted provider holds no ciphertext, so only stored ones count.
  const storedHosted = (hostedProviders.data?.data ?? []).filter(
    (provider) => provider.source === "database",
  )
  const unreadableCount = storedHosted.filter(
    (provider) => !provider.decryptable,
  ).length
  const hasStoredKeys = storedHosted.length > 0
  const isPending = reencrypt.isPending
  const result = isPending ? undefined : reencrypt.data

  return (
    <div className="flex flex-col gap-4 py-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <code className="text-sm font-medium text-foreground">
            OTARI_SECRET_KEY
          </code>
          <p className="mt-1 max-w-3xl text-caption">
            Generate a new key with <code>uv run otari gen-secret-key</code>,
            then restart with{" "}
            <code>OTARI_SECRET_KEY=&lt;new-key&gt;,&lt;old-key&gt;</code>.
            Re-encrypt the stored provider keys, then restart with{" "}
            <code>OTARI_SECRET_KEY=&lt;new-key&gt;</code> once none are
            unreadable.
          </p>
        </div>
        <div className="shrink-0">
          <Button
            size="sm"
            variant="ghost"
            isDisabled={!hasStoredKeys || isPending}
            onPress={() => reencrypt.mutate()}
          >
            {isPending ? "Re-encrypting…" : "Re-encrypt provider keys"}
          </Button>
        </div>
      </div>
      <ErrorBanner error={hostedProviders.error ?? reencrypt.error} />
      {unreadableCount > 0 ? (
        <InfoBanner tone="warning">
          {unreadableCount} stored provider key
          {unreadableCount === 1 ? "" : "s"} cannot be decrypted with the
          current <code>OTARI_SECRET_KEY</code>. Restore the old secret key and
          re-encrypt, or edit each affected provider and replace its key.
        </InfoBanner>
      ) : null}
      {result ? (
        <p className="text-sm text-muted" role="status" aria-live="polite">
          Re-encrypted {result.reencrypted} provider key
          {result.reencrypted === 1 ? "" : "s"}.
          {result.unreadable > 0
            ? ` ${result.unreadable} still need replacement.`
            : " All decryptable stored keys now use the primary secret key."}
        </p>
      ) : !hostedProviders.isLoading && !hasStoredKeys ? (
        <p className="text-sm text-muted">
          No stored provider keys need re-encryption.
        </p>
      ) : null}
    </div>
  )
}

function SecurityKeysSection({
  masterKeySource,
}: {
  masterKeySource: "configured" | "generated"
}) {
  return (
    <SettingsGroup title="Credential security" count={2}>
      <MasterKeyRow source={masterKeySource} />
      <SecretKeyRow />
    </SettingsGroup>
  )
}

// Group fields by their group label, preserving first-seen order. Uses a map (not
// a consecutive-run merge) so a group name is never emitted twice even if the
// fields for it are not contiguous, which would otherwise collide React keys.
function groupFields(
  fields: ConfigField[],
): { name: string; fields: ConfigField[] }[] {
  const byName = fields.reduce((groups, field) => {
    const group = groups.get(field.group)
    if (group) group.fields.push(field)
    else groups.set(field.group, { name: field.group, fields: [field] })
    return groups
  }, new Map<string, { name: string; fields: ConfigField[] }>())
  return [...byName.values()]
}

export function SettingsPage() {
  const settings = useSettings()
  const updateSettings = useUpdateSettings()

  const data = settings.data
  const isPending = updateSettings.isPending
  // The cards below the config groups wait for the groups to answer, since no
  // placeholder can reserve a list whose length only the server knows. Their
  // reads start here, beside the settings read, so waiting costs no round trip;
  // a prefetch, so the page does not re-render on their polls. A retry means
  // the settings read is in trouble, and the cards stop waiting for it.
  const isSettingsPending =
    settings.isPending && !data && settings.failureCount === 0
  const queryClient = useQueryClient()
  const checksForUpdates = useSurfaces()("update_check")
  useEffect(() => {
    void queryClient.prefetchQuery(mailSettingsQuery)
    void queryClient.prefetchQuery(maintenanceModeQuery)
    void queryClient.prefetchQuery(countryDatabaseQuery)
    if (checksForUpdates) void queryClient.prefetchQuery(updateCheckQuery)
  }, [queryClient, checksForUpdates])

  const [search, setSearch] = useState("")
  const [settableOnly, setSettableOnly] = useState(false)
  const searchRef = useRef<HTMLInputElement>(null)

  // "/" focuses the search box (a common shortcut for filter-heavy pages),
  // unless the user is already typing in a field.
  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      const target = event.target as HTMLElement | null
      const typing =
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT")
      if (event.key === "/" && !typing) {
        event.preventDefault()
        searchRef.current?.focus()
      }
    }
    window.addEventListener("keydown", onKeyDown)
    return () => window.removeEventListener("keydown", onKeyDown)
  }, [])

  const patch = (body: UpdateSettingsRequest) => updateSettings.mutate(body)

  const allFields = data?.config ?? []
  const filtered = allFields.filter(
    (field) =>
      (settableOnly ? field.settable : true) && fieldMatches(field, search),
  )
  const groups = groupFields(filtered)
  // Shown under "Settable only" too: the rules are editable even though the
  // rows in the group beside them are startup-only. Not before the settings
  // answer, or the card would render first and then move under its group.
  const showRules = data !== undefined && rateLimitRulesMatch(search)
  const rulesAfter = rulesCardAfter(groups, groupFields(allFields))

  return (
    <div className="flex flex-col">
      <PageIntro title="Settings" />

      <ErrorBanner error={settings.error ?? updateSettings.error} />

      <Toolbar className="pb-3">
        <input
          ref={searchRef}
          type="search"
          aria-label="Search settings"
          // The shortcut is a keyboard's, so the hint asks for a fine pointer
          // rather than for the field helper's "not coarse": with no pointer
          // to go on, a hint about a key nobody may have is left out.
          placeholder={
            window.matchMedia?.("(pointer: fine)").matches
              ? "Search settings (press / to focus)…"
              : "Search settings…"
          }
          aria-keyshortcuts="/"
          value={search}
          onChange={(event) => setSearch(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Escape") setSearch("")
          }}
          className={`min-w-0 flex-1 ${INPUT_CLASS}`}
        />
        <Checkbox isSelected={settableOnly} onChange={setSettableOnly}>
          Settable only
        </Checkbox>
      </Toolbar>

      {data ? (
        <p className="pb-2 text-xs text-subtle">
          Showing {filtered.length} of {allFields.length} settings
        </p>
      ) : null}

      {data && filtered.length === 0 && !showRules ? (
        <p className="text-sm text-muted">No settings match your search.</p>
      ) : null}

      {isSettingsPending ? <PageLoading /> : null}

      {showRules && rulesAfter === -1 ? <RateLimitsCard /> : null}

      {groups.map((group, index) => (
        <Fragment key={group.name}>
          <SettingsGroup title={group.name} count={group.fields.length}>
            {group.fields.map((field) => (
              <ConfigRow
                key={field.key}
                field={field}
                patch={patch}
                disabled={!data || isPending}
              />
            ))}
          </SettingsGroup>
          {showRules && index === rulesAfter ? <RateLimitsCard /> : null}
        </Fragment>
      ))}

      {data ? (
        <SecurityKeysSection masterKeySource={data.master_key_source} />
      ) : null}

      {isSettingsPending ? null : (
        <>
          <MailDeliveryCard />
          <MaintenanceModeCard />
          <CountryDatabaseCard />
          <UpdateCheckCard />
        </>
      )}

      {data ? (
        <p className="pt-6 text-xs text-subtle">
          Version {data.version}
          {data.require_pricing ? " · require_pricing on" : ""}
        </p>
      ) : null}
    </div>
  )
}
