import { useState } from "react"

import type { HostedProvider, TestHostedProviderRequest } from "@/client"
import { FormDialog } from "@/design-system/feedback/FormDialog"
import { Field } from "@/design-system/forms/Field"
import { SecretField } from "@/design-system/forms/SecretField"
import { useDirtySnapshot } from "@/design-system/forms/useDirtySnapshot"
import {
  ConnectionTestButton,
  ConnectionTestResult,
} from "@/features/providers/ConnectionTest"
import {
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
  ProviderCredentialFields,
  parseClientArgs,
} from "@/features/providers/providerFields"
import { ZeroDataRetentionField } from "@/features/providers/ZeroDataRetentionField"
import {
  useTestHostedProvider,
  useUpdateHostedProvider,
} from "@/shared/api/hostedProviders"
import { DataLocationField } from "./DataLocationField"
import { movesToAnotherOrigin, originOf } from "./endpointOrigin"
import { PolicyUrlFields } from "./PolicyUrlFields"
import { policyUrlError, policyUrlValue } from "./policyUrls"
import { ServesUnlistedModelsField } from "./ServesUnlistedModelsField"
import { SupportedCountriesField } from "./SupportedCountriesField"
import { formatCountries, parseCountries } from "./supportedCountries"

// The editor for one hosted provider. Its name and implementation are immutable
// (the update body cannot change them), so they are named in the description.
// The key box
// starts empty and stays optional, which is the whole shape of a write-only
// credential. A stored typed secret arrives masked, so blank there means "keep
// it" and the mask is echoed back for the server to restore.
//
// A save carries only what the operator changed since the dialog opened.
//
// The organization restriction is not edited here: the body omits it, which the
// API reads as "keep it".

interface EditDraft {
  apiKey: string
  apiBase: string
  credentials: CredentialFieldValues
  clientArgs: string
  /** Typed secrets already stored, so blank means "keep it", not "clear it". */
  redacted: string[]
  servesUnlistedModels: boolean
  supportedCountries: string
  dataLocation: string
  zeroDataRetention: boolean
  termsUrl: string
  privacyUrl: string
}

function draftFrom(provider: HostedProvider): EditDraft {
  const { typed, rest, redacted } = splitClientArgs(
    credentialFieldsFor(provider.provider),
    provider.client_args,
  )
  return {
    apiKey: "",
    apiBase: provider.api_base ?? "",
    credentials: typed,
    clientArgs: formatClientArgs(rest),
    redacted,
    servesUnlistedModels: provider.serves_unlisted_models,
    supportedCountries: formatCountries(provider.supported_countries),
    dataLocation: provider.data_location ?? "",
    zeroDataRetention: provider.zero_data_retention,
    termsUrl: provider.terms_url ?? "",
    privacyUrl: provider.privacy_url ?? "",
  }
}

/** The `client_args` a draft stands for, or null for none or unparsable text. */
function clientArgsOf(draft: EditDraft) {
  const parsed = parseClientArgs(draft.clientArgs)
  return parsed.ok
    ? mergeCredentialFields(draft.credentials, parsed.value, draft.redacted)
    : null
}

export function EditHostedProviderForm({
  provider,
  isOpen,
  onClose,
}: {
  provider: HostedProvider
  isOpen: boolean
  onClose: () => void
}) {
  const update = useUpdateHostedProvider()
  const test = useTestHostedProvider()
  const [draft, setDraft] = useState<EditDraft>(() => draftFrom(provider))
  // What the dialog opened on, so a refresh that lands while it is open is not
  // read as the operator's edit and written back over.
  const [opened] = useState(() => draftFrom(provider))

  const spec = credentialSpecFor(provider.provider)
  const identity =
    provider.name === provider.provider
      ? provider.name
      : `${provider.name} (${provider.provider})`
  const parsedClientArgs = parseClientArgs(draft.clientArgs)
  const clientArgs = clientArgsOf(draft)
  const openedClientArgs = clientArgsOf(opened)
  const countries = parseCountries(draft.supportedCountries)
  const apiBaseChanged = draft.apiBase.trim() !== opened.apiBase.trim()
  // Compared as text, so a list the field cannot show (an empty one, set
  // through the API) is not sent back as "every country" by a save that never
  // touched it.
  const countriesChanged =
    draft.supportedCountries.trim() !== opened.supportedCountries
  const credentialErrors = validateCredentialFields(
    credentialFieldsFor(provider.provider),
    draft.credentials,
    draft.redacted,
  )
  const { isDirty } = useDirtySnapshot(draft)
  // A provider stored without a key has none to send anywhere.
  const needsKey =
    provider.has_api_key &&
    draft.apiKey === "" &&
    apiBaseChanged &&
    movesToAnotherOrigin(provider.api_base ?? "", draft.apiBase)
  const clientArgsChanged =
    JSON.stringify(clientArgs) !== JSON.stringify(openedClientArgs)
  // Saved now, a typed credential would go to an address this dialog never
  // showed.
  const hasMoved =
    (draft.apiKey !== "" || clientArgsChanged) &&
    !apiBaseChanged &&
    originOf(opened.apiBase) !== originOf(provider.api_base ?? "")
  const canSubmit =
    parsedClientArgs.ok &&
    countries.ok &&
    policyUrlError(draft.termsUrl) === undefined &&
    policyUrlError(draft.privacyUrl) === undefined &&
    Object.keys(credentialErrors).length === 0 &&
    !needsKey &&
    !hasMoved

  const buildTest = (): TestHostedProviderRequest | null => {
    if (!canSubmit || !parsedClientArgs.ok) return null
    // A field left out falls back to what is stored. For a new address that
    // drops the secret options without a word, where a save refuses them.
    const sendsClientArgs =
      clientArgsChanged || (apiBaseChanged && provider.client_args !== null)
    // A typed key goes only to the address shown, whatever is stored by now.
    const sendsApiBase =
      apiBaseChanged ||
      (draft.apiKey !== "" &&
        draft.apiBase.trim() === (provider.api_base ?? "").trim())
    return {
      provider: provider.provider,
      name: provider.name,
      ...(draft.apiKey === "" ? {} : { api_key: draft.apiKey }),
      ...(sendsApiBase ? { api_base: draft.apiBase.trim() || null } : {}),
      ...(sendsClientArgs ? { client_args: clientArgs } : {}),
    }
  }

  const submit = () => {
    if (!canSubmit || !parsedClientArgs.ok || !countries.ok) return
    // A stored secret the form was never shown rides back as the mask, which
    // the server reads as "keep what is stored".
    update.mutate(
      {
        provider: provider.name,
        body: {
          ...(draft.apiKey === "" ? {} : { api_key: draft.apiKey }),
          ...(apiBaseChanged ? { api_base: draft.apiBase.trim() } : {}),
          ...(clientArgsChanged ? { client_args: clientArgs } : {}),
          ...(draft.servesUnlistedModels === opened.servesUnlistedModels
            ? {}
            : { serves_unlisted_models: draft.servesUnlistedModels }),
          ...(draft.zeroDataRetention === opened.zeroDataRetention
            ? {}
            : { zero_data_retention: draft.zeroDataRetention }),
          ...(countriesChanged ? { supported_countries: countries.value } : {}),
          // Cleared is null, undeclared.
          ...(draft.dataLocation === opened.dataLocation
            ? {}
            : { data_location: draft.dataLocation || null }),
          // Blank clears the link.
          ...(policyUrlValue(draft.termsUrl) === policyUrlValue(opened.termsUrl)
            ? {}
            : { terms_url: policyUrlValue(draft.termsUrl) }),
          ...(policyUrlValue(draft.privacyUrl) ===
          policyUrlValue(opened.privacyUrl)
            ? {}
            : { privacy_url: policyUrlValue(draft.privacyUrl) }),
        },
      },
      { onSuccess: onClose },
    )
  }

  return (
    <FormDialog
      isOpen={isOpen}
      onOpenChange={(open) => {
        if (!open) onClose()
      }}
      title="Edit hosted provider"
      description={`${identity}. ${
        provider.api_key_last4
          ? `The stored key ends in ${provider.api_key_last4}.`
          : "No key is stored for this provider."
      }`}
      submitLabel="Save"
      onSubmit={submit}
      isPending={update.isPending}
      isSubmitDisabled={!canSubmit}
      isDirty={isDirty}
      error={update.error}
      footerStart={<ConnectionTestButton test={test} getPayload={buildTest} />}
    >
      <SecretField
        label={spec?.apiKeyLabel ?? "API key"}
        value={draft.apiKey}
        onChange={(apiKey) => setDraft({ ...draft, apiKey })}
        placeholder="Leave blank to keep the stored key"
        description="Typing a new key here replaces the stored one. There is no way to read the old one back."
        isRequired={needsKey}
        isInvalid={needsKey}
        errorMessage={
          needsKey
            ? "This endpoint is on another host, scheme or port, so enter the key again."
            : undefined
        }
      />
      <Field
        label="API base URL"
        value={draft.apiBase}
        onChange={(apiBase) => setDraft({ ...draft, apiBase })}
        placeholder="Leave blank for the provider's default endpoint"
        description="Pointing this at another host needs the key retyped above."
        isInvalid={hasMoved}
        errorMessage={
          hasMoved
            ? "Somebody changed this address while you were editing. Close this and open it again before you save a key or client options."
            : undefined
        }
      />
      <ServesUnlistedModelsField
        isSelected={draft.servesUnlistedModels}
        onChange={(servesUnlistedModels) =>
          setDraft({ ...draft, servesUnlistedModels })
        }
      />
      <ZeroDataRetentionField
        isSelected={draft.zeroDataRetention}
        onChange={(zeroDataRetention) =>
          setDraft({ ...draft, zeroDataRetention })
        }
      />
      <DataLocationField
        value={draft.dataLocation}
        onChange={(dataLocation) => setDraft({ ...draft, dataLocation })}
      />
      <SupportedCountriesField
        value={draft.supportedCountries}
        parsed={countries}
        onChange={(supportedCountries) =>
          setDraft((current) => ({ ...current, supportedCountries }))
        }
      />
      <PolicyUrlFields
        termsUrl={draft.termsUrl}
        privacyUrl={draft.privacyUrl}
        onTermsUrlChange={(termsUrl) => setDraft({ ...draft, termsUrl })}
        onPrivacyUrlChange={(privacyUrl) => setDraft({ ...draft, privacyUrl })}
      />
      <ProviderCredentialFields
        provider={provider.provider}
        values={draft.credentials}
        onChange={(credentials) => setDraft({ ...draft, credentials })}
        errors={credentialErrors}
        redacted={draft.redacted}
      />
      <ClientArgsField
        isEncryptedAtRest
        value={draft.clientArgs}
        onChange={(clientArgs) => setDraft({ ...draft, clientArgs })}
        error={parsedClientArgs.ok ? null : parsedClientArgs.error}
      />
      <ConnectionTestResult test={test} />
    </FormDialog>
  )
}
