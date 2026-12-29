import { Link } from "@tanstack/react-router"
import { useState } from "react"

import type { AgentRecommender } from "@/client"
import { Button } from "@/design-system/actions/Button"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { FormDialog } from "@/design-system/feedback/FormDialog"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { ComboBoxField } from "@/design-system/forms/ComboBoxField"
import { Field } from "@/design-system/forms/Field"
import { RadioGroup } from "@/design-system/forms/RadioGroup"
import { SecretField } from "@/design-system/forms/SecretField"
import { Select } from "@/design-system/forms/Select"
import { useDirtySnapshot } from "@/design-system/forms/useDirtySnapshot"
import {
  useAddAgentRecommender,
  useUpdateAgentRecommender,
} from "@/shared/api/agentRecommenders"
import { useDecisionModels } from "@/shared/api/decisionModels"

import {
  checkDraft,
  createBody,
  DECISION_PROVIDERS,
  type DraftErrors,
  draftFrom,
  EMPTY_DRAFT,
  isSelfHosted,
  keyPlaceholder,
  patchBody,
  providerLabel,
  type RecommenderDraft,
  type RecommenderMode,
} from "./recommenderDraft"

// Add or edit a router, the decision model that picks a subagent's model:
// either backed by a hosted provider's credentials and live pricing, or with
// custom credentials stored directly on the router.
//
// The stored key is never shown: on edit the key box names its last four
// characters and keeps it when left blank, as long as the provider and the
// address stay the same.

const SOURCE_OPTIONS: readonly {
  value: RecommenderMode
  label: string
  description: string
}[] = [
  {
    value: "hosted",
    label: "Hosted provider",
    description:
      "Reuse credentials and live pricing from an enabled hosted provider.",
  },
  {
    value: "custom",
    label: "Custom credentials",
    description: "Store a dedicated API key and token rates on this router.",
  },
]

export function AgentRecommenderForm({
  recommender,
  isOpen,
  onClose,
}: {
  /** The router to edit; absent adds a new one. */
  recommender?: AgentRecommender
  isOpen: boolean
  onClose: () => void
}) {
  const add = useAddAgentRecommender()
  const update = useUpdateAgentRecommender()
  const write = recommender ? update : add
  const decisionModels = useDecisionModels(isOpen)
  const [draft, setDraft] = useState<RecommenderDraft>(() =>
    recommender ? draftFrom(recommender) : EMPTY_DRAFT,
  )
  const [query, setQuery] = useState("")
  const [errors, setErrors] = useState<DraftErrors>({})
  const { isDirty } = useDirtySnapshot(draft)

  const edit = (change: Partial<RecommenderDraft>) => {
    setDraft((current) => ({ ...current, ...change }))
    setErrors({})
    if (write.isError) write.reset()
  }

  const hostedModels = (decisionModels.data?.data ?? []).filter(
    (item) => item.source === "hosted",
  )
  const normalizedQuery = query.trim().toLowerCase()
  const matchingHosted = hostedModels
    .filter((item) => {
      if (!normalizedQuery) return true
      return (
        item.selector.toLowerCase().includes(normalizedQuery) ||
        item.implementation.toLowerCase().includes(normalizedQuery) ||
        providerLabel(item.implementation)
          .toLowerCase()
          .includes(normalizedQuery)
      )
    })
    .map((item) => ({
      value: item.selector,
      label: item.selector,
      hint: providerLabel(item.implementation),
    }))
  const selectedSelector =
    draft.hostedProviderName && draft.model
      ? `${draft.hostedProviderName}:${draft.model}`
      : ""
  const hostedError = errors.hostedProviderName ?? errors.model
  const selfHosted = isSelfHosted(draft.provider)

  const submit = () => {
    const found = checkDraft(draft, recommender)
    setErrors(found)
    if (Object.keys(found).length > 0) return
    if (recommender) {
      update.mutate(
        { id: recommender.id, body: patchBody(draft, recommender) },
        { onSuccess: onClose },
      )
    } else {
      add.mutate(createBody(draft), { onSuccess: onClose })
    }
  }

  return (
    <FormDialog
      isOpen={isOpen}
      onOpenChange={(open) => {
        if (!open) onClose()
      }}
      title={recommender ? "Edit router" : "New router"}
      description={
        recommender
          ? undefined
          : "The first router added is switched on. Switch on a later one in the table."
      }
      submitLabel={recommender ? "Save" : "Add router"}
      onSubmit={submit}
      isPending={write.isPending}
      isDirty={isDirty}
      error={write.error}
    >
      <RadioGroup
        label="Credentials"
        value={draft.mode}
        onChange={(value) =>
          edit({
            mode: value === "hosted" ? "hosted" : "custom",
            apiKey: "",
          })
        }
        options={[...SOURCE_OPTIONS]}
      />

      {draft.mode === "hosted" ? (
        <>
          {decisionModels.isError ? (
            <div className="flex flex-col items-start gap-2">
              <ErrorBanner error={decisionModels.error} />
              <Button
                variant="ghost"
                size="sm"
                onPress={() => void decisionModels.refetch()}
              >
                Retry
              </Button>
            </div>
          ) : decisionModels.isSuccess && hostedModels.length === 0 ? (
            <InfoBanner tone="info">
              No hosted decision models are enabled yet. Add a TypeSafe,
              OpenRouter, Gemini, or llama.cpp provider under{" "}
              <Link
                to="/admin/hosted-providers"
                className="text-link hover:underline"
              >
                Hosted providers
              </Link>
              .
            </InfoBanner>
          ) : null}
          <ComboBoxField
            label="Hosted decision model"
            value={selectedSelector}
            onChange={(selector) => {
              const picked = hostedModels.find(
                (item) => item.selector === selector,
              )
              if (picked) {
                edit({
                  hostedProviderName: picked.provider,
                  provider: picked.implementation,
                  model: picked.model,
                })
                return
              }
              const colon = selector.indexOf(":")
              if (colon > 0) {
                edit({
                  hostedProviderName: selector.slice(0, colon),
                  model: selector.slice(colon + 1),
                })
              } else {
                edit({ hostedProviderName: "", model: selector })
              }
            }}
            options={matchingHosted}
            onQueryChange={setQuery}
            isSourceEmpty={hostedModels.length === 0}
            emptyMessage="Add a decision-capable provider under Hosted providers."
            noMatchesMessage="No hosted decision model matches."
            description="Credentials and token pricing are pulled live from the selected hosted provider."
            isInvalid={hostedError !== undefined}
            errorMessage={hostedError}
          />
        </>
      ) : (
        <>
          <Select
            label="Provider"
            value={draft.provider}
            onChange={(provider) => edit({ provider, apiKey: "" })}
            options={DECISION_PROVIDERS}
            shouldReserveMessage={false}
          />
          <Field
            label="Model"
            value={draft.model}
            onChange={(model) => edit({ model })}
            placeholder="jev-latest"
            description="The decision model, as the provider names it."
            isInvalid={errors.model !== undefined}
            errorMessage={errors.model}
          />
          <Field
            label="API base"
            value={draft.apiBase}
            onChange={(apiBase) => edit({ apiBase, apiKey: "" })}
            placeholder={selfHosted ? "http://decisions.internal:8080" : ""}
            description={
              selfHosted
                ? "The server's address."
                : "Optional. Leave blank to use the provider's own address."
            }
            isInvalid={errors.apiBase !== undefined}
            errorMessage={errors.apiBase}
          />
          <SecretField
            label="API key"
            value={draft.apiKey}
            onChange={(apiKey) => edit({ apiKey })}
            placeholder={keyPlaceholder(draft, recommender)}
            description={
              selfHosted
                ? "Optional for a server that takes no key."
                : "Stored encrypted and never shown again."
            }
            isInvalid={errors.apiKey !== undefined}
            errorMessage={errors.apiKey}
          />
          <Field
            label="Input, per 1M tokens (USD)"
            value={draft.inputPrice}
            onChange={(inputPrice) => edit({ inputPrice })}
            placeholder="0"
            inputMode="decimal"
            description="Charged for the tokens the decision model reads."
            isInvalid={errors.inputPrice !== undefined}
            errorMessage={errors.inputPrice}
          />
          <Field
            label="Output, per 1M tokens (USD)"
            value={draft.outputPrice}
            onChange={(outputPrice) => edit({ outputPrice })}
            placeholder="0"
            inputMode="decimal"
            description="Charged for the tokens the decision model writes. Leave both prices at 0 for a free router."
            isInvalid={errors.outputPrice !== undefined}
            errorMessage={errors.outputPrice}
          />
        </>
      )}
    </FormDialog>
  )
}
