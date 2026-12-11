import { useState } from "react"
import { Button } from "@/design-system/actions/Button"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { SecretField } from "@/design-system/forms/SecretField"
import { allowsFieldAutoFocus } from "@/design-system/helpers/autoFocus"
import {
  BYO_UNSUPPORTED_PROVIDERS,
  type CredentialFieldValues,
  credentialFieldsFor,
  mergeCredentialFields,
  validateCredentialFields,
} from "@/features/providers/providerCredentialFields"
import {
  ProviderComboBox,
  ProviderCredentialFields,
} from "@/features/providers/providerFields"
import { useProviderCatalog, useProviderDetail } from "@/shared/api/providers"
import { ImportOpenRouterChoice } from "./ModelsStep"
import { QuietAction } from "./QuietAction"
import { StepHead } from "./StepHead"

const DEFAULT_PROVIDER = "openai"

export interface OwnKey {
  provider: string
  apiKey: string
  /** The provider's typed credential fields, ready for `client_args`. */
  clientArgs: Record<string, unknown> | null
}

/**
 * The operator's own provider key, for a gateway that calls the provider
 * directly. The key is stored encrypted on this gateway and never read back.
 * The way past it is Activity, which says how to add a provider later.
 */
export function OwnKeyStep({
  isPending,
  error,
  onAdd,
  onLater,
  onImportOpenRouter,
}: {
  isPending: boolean
  error: unknown
  onAdd: (key: OwnKey) => void
  onLater: () => void
  /** Leaves for Import from OpenRouter; absent where this gateway does not offer it. */
  onImportOpenRouter?: () => void
}) {
  const [provider, setProvider] = useState(DEFAULT_PROVIDER)
  const [apiKey, setApiKey] = useState("")
  const [credentials, setCredentials] = useState<CredentialFieldValues>({})
  const catalog = useProviderCatalog()
  const detail = useProviderDetail(provider)
  const selected = detail.data?.id === provider ? detail.data : undefined
  const needsKey = selected?.requires_api_key ?? true
  const errors = validateCredentialFields(
    credentialFieldsFor(provider),
    credentials,
  )
  const canAdd =
    provider !== "" &&
    (!needsKey || apiKey.trim() !== "") &&
    Object.keys(errors).length === 0

  return (
    <>
      <StepHead
        title="Add your provider key"
        sentence="Your gateway calls the provider with it directly."
        takesFocus={false}
      />
      <form
        autoComplete="off"
        className="flex w-full flex-col items-center gap-6 pt-6 md:gap-8 md:pt-8"
        onSubmit={(event) => {
          event.preventDefault()
          if (!canAdd || isPending) return
          onAdd({
            provider,
            apiKey: apiKey.trim(),
            clientArgs: mergeCredentialFields(credentials, null),
          })
        }}
      >
        <div className="border-border-strong bg-surface flex w-full flex-col gap-4 border px-4 py-5 md:w-[27.5rem] md:p-6">
          <ProviderComboBox
            // Seeds its text from the options once, so it starts over when
            // the catalog arrives and shows the provider already chosen.
            key={catalog.isSuccess ? "catalog" : "loading"}
            label="Provider"
            value={provider}
            onChange={(next) => {
              setProvider(next)
              setCredentials({})
            }}
            excludeIds={BYO_UNSUPPORTED_PROVIDERS}
            autoFocus={allowsFieldAutoFocus()}
          />
          <SecretField
            label="API key"
            value={apiKey}
            onChange={setApiKey}
            description="Stored on this gateway only."
          />
          <ProviderCredentialFields
            provider={provider}
            values={credentials}
            onChange={setCredentials}
            errors={errors}
          />
        </div>
        <ErrorBanner error={error} />
        <Button
          type="submit"
          variant="primary"
          size="lg"
          isPending={isPending}
          isDisabled={!canAdd}
          className="w-full md:w-80"
        >
          Add provider
        </Button>
        {onImportOpenRouter ? (
          <ImportOpenRouterChoice onPress={onImportOpenRouter} />
        ) : null}
        <div className="flex flex-col items-center gap-0.5 pt-1">
          <QuietAction onPress={onLater}>I'll do this later</QuietAction>
          <p className="text-caption text-subtle max-w-[25rem] text-center text-balance">
            Your gateway answers no requests until it has a provider. Activity
            shows how to add one.
          </p>
        </div>
      </form>
    </>
  )
}
