import { Spinner } from "@heroui/react"
import { Link } from "@tanstack/react-router"
import type { RefObject } from "react"
import { FiCheck, FiX } from "react-icons/fi"
import type { ImportPlan, ImportResult } from "@/client"
import { CopyField } from "@/design-system/actions/CopyField"
import { DialogSection } from "@/design-system/feedback/Dialog"
import { Disclosure } from "@/design-system/navigation/Disclosure"
import {
  type ApplyStep,
  connectedOpenRouter,
  resultSummary,
  stepLine,
  stepsRepeatSummary,
} from "./applySteps"
import { CodeDiffTabs } from "./CodeDiffTabs"
import { openRouterModelId } from "./codeDiff"
import { FinishMoving, hasFinishMoving } from "./FinishMoving"
import { INLINE_LINK } from "./importFace"
import { NOUN, plural, priceEditorSearch } from "./planFormat"
import { type KeySaves, ReplacementKeys } from "./ReplacementKeys"
import type { ExpectedRoute, TestCallKey } from "./TestCallPanel"

/** The apply's steps: each spins while the request runs, then says what it did. */
function ApplyProgress({
  steps,
  result,
}: {
  steps: readonly ApplyStep[]
  result: ImportResult | undefined
}) {
  return (
    <ul
      aria-label="Import progress"
      tabIndex={-1}
      data-focus-first={result ? undefined : true}
      className="flex flex-col gap-1 outline-none"
    >
      {steps.map((step) => {
        const line = stepLine(step, result)
        return (
          <li
            key={step.kind}
            className={`flex items-center gap-2 text-body ${
              line.state === "done"
                ? "text-foreground"
                : line.state === "failed"
                  ? "text-danger"
                  : "text-muted"
            }`}
          >
            {line.state === "done" ? (
              <FiCheck aria-hidden className="size-4 shrink-0 text-success" />
            ) : line.state === "failed" ? (
              <FiX aria-hidden className="size-4 shrink-0" />
            ) : (
              <Spinner size="sm" aria-hidden="true" />
            )}
            <span>{line.text}</span>
          </li>
        )
      })}
    </ul>
  )
}

type NoTestReason = "no_key" | "no_model" | "unpriced"

/** Why no test call went out, when none could, and what to do about it. */
export function NoTestCall({
  reason,
  model,
}: {
  reason: NoTestReason
  model: string
}) {
  return (
    <div role="status" className="flex min-w-0 flex-col gap-0.5">
      {reason === "no_key" ? (
        <p className="text-body">
          No test call: this import created no active key to send one with.
        </p>
      ) : reason === "unpriced" ? (
        <>
          <p className="text-emphasis">Price a model to test.</p>
          <p className="text-body">
            {`${model} has no price, and this deployment only serves priced models. `}
            <Link
              to="/organization/provider-keys"
              search={priceEditorSearch(model)}
              className={INLINE_LINK}
            >
              Set model prices
            </Link>
          </p>
        </>
      ) : (
        <>
          <p className="text-emphasis">Connect a provider to test.</p>
          <p className="text-body">
            {"These keys reach no model yet. "}
            <Link to="/organization/provider-keys" className={INLINE_LINK}>
              Add a provider key
            </Link>
          </p>
        </>
      )}
    </div>
  )
}

/** Whether anything the apply tried failed, which the frame marks as a warning. */
export function isPartial(result: ImportResult): boolean {
  return (
    result.fallback.outcome === "failed" ||
    result.results.some((entry) => entry.outcome === "failed")
  )
}

/** The frame's description once the apply answered: `3 keys created`. */
export function doneTitle(result: ImportResult): string {
  const count = result.created_keys.length
  return count === 0
    ? "Import finished"
    : `${plural(count, ...NOUN.key)} created`
}

/** How the test call goes out, and why it can't when it can't. */
interface TestPlan {
  testKey: TestCallKey | undefined
  model: string
  expected: ExpectedRoute
  /** The OpenRouter key requests can go through (`""` when unlabeled), or absent. */
  openRouterKey: string | undefined
  noTestReason: NoTestReason | undefined
  /** The created key the app switches to, which the test call uses when it can. */
  appKeyName: string
  primaryItemId: string
}

export function testPlan(plan: ImportPlan, result: ImportResult): TestPlan {
  const createdKeys = result.created_keys
  const createdTestKey = createdKeys.find(
    (key) => key.item_id === result.test.key_item_id,
  )
  // No key created here: the server names an earlier import's key, whose
  // route the call proves through the session.
  const existingTestItem =
    createdTestKey === undefined && result.test.existing_key
      ? plan.items.find((item) => item.id === result.test.key_item_id)
      : undefined
  const testKey: TestCallKey | undefined = createdTestKey
    ? { kind: "created", key: createdTestKey }
    : existingTestItem
      ? {
          kind: "existing",
          name: existingTestItem.title,
          workspaceId: plan.workspace_id,
        }
      : undefined
  const model = result.test.model ?? ""
  const hasOpenRouterRoute =
    connectedOpenRouter(result) || plan.fallback.already_configured
  const noTestReason: NoTestReason | undefined =
    testKey === undefined
      ? "no_key"
      : model === ""
        ? "no_model"
        : !result.test.priced && result.test.pricing_required
          ? "unpriced"
          : undefined
  const appKey = createdTestKey ?? createdKeys.at(0)
  return {
    testKey,
    model,
    expected: {
      provider: result.test.provider ?? "",
      isOnlyRoute: result.test.only_route ?? false,
    },
    openRouterKey: hasOpenRouterRoute
      ? (result.fallback.label ?? "")
      : undefined,
    noTestReason,
    appKeyName: appKey?.name ?? "",
    primaryItemId: createdTestKey?.item_id ?? "",
  }
}

/**
 * The two values an app changes, then the code, collapsed: for most people the
 * base URL and the new key are the whole change.
 */
function CodeExamples({
  baseUrl,
  passedModel,
  untestedModel,
  keyName,
}: {
  baseUrl: string
  passedModel: string
  untestedModel: string
  keyName: string
}) {
  const appModel = openRouterModelId(passedModel)
  return (
    <div className="flex flex-col gap-3 pb-2">
      <p className="text-body">
        {"Change two values in your app. "}
        {passedModel === "" ? (
          "Keep your model names."
        ) : appModel === passedModel ? (
          <>
            {"Model names stay the same: "}
            <code className="text-mono-caption">{passedModel}</code>
            {" worked as is."}
          </>
        ) : (
          <>
            {"The test call reached the model as "}
            <code className="text-mono-caption">{passedModel}</code>
            {", so that name changes too."}
          </>
        )}
      </p>
      <CopyField label="Base URL" value={baseUrl} />
      {keyName ? (
        <p className="text-caption">
          {"API key: the new secret for "}
          <span className="text-emphasis">{keyName}</span>
          {". Keep your old key until the app works on Otari."}
        </p>
      ) : null}
      <CodeDiffTabs
        baseUrl={baseUrl}
        model={passedModel}
        untestedModel={untestedModel}
      />
    </div>
  )
}

/**
 * Done: the secrets to save first, since that is the one thing that can't
 * wait, then what the apply did as one line (its steps inside), then the code
 * change and what is left to finish, both collapsed. While the apply runs only
 * its steps show. With no key to save, the line leads and the steps show.
 */
export function DoneBody({
  plan,
  steps,
  result,
  saves,
  baseUrl,
  testing,
  passedModel,
  saveHeadingRef,
}: {
  plan: ImportPlan
  steps: readonly ApplyStep[]
  /** Absent while the apply runs. */
  result: ImportResult | undefined
  saves: KeySaves
  baseUrl: string
  /** Absent with `result`. */
  testing: TestPlan | undefined
  /** The model a passed test call sent, or `""`. */
  passedModel: string
  saveHeadingRef: RefObject<HTMLHeadingElement | null>
}) {
  if (!result || !testing) {
    return (
      <DialogSection>
        <ApplyProgress steps={steps} result={undefined} />
      </DialogSection>
    )
  }
  const createdKeys = result.created_keys
  // The frame's mark already says whether it all went through.
  const summary = resultSummary(result)
  return (
    <>
      {createdKeys.length > 0 ? (
        <>
          <DialogSection>
            <ReplacementKeys
              keys={createdKeys}
              baseUrl={baseUrl}
              primaryItemId={testing.primaryItemId}
              saves={saves}
              headingRef={saveHeadingRef}
            />
          </DialogSection>
          <DialogSection className="py-1">
            <Disclosure
              heading={<span className="text-left">{summary}</span>}
              isFlush
            >
              <ApplyProgress steps={steps} result={result} />
            </Disclosure>
          </DialogSection>
          <DialogSection className="py-1">
            <Disclosure heading="Code examples" isFlush>
              <CodeExamples
                baseUrl={baseUrl}
                passedModel={passedModel}
                untestedModel={passedModel === "" ? testing.model : ""}
                keyName={testing.appKeyName}
              />
            </Disclosure>
          </DialogSection>
        </>
      ) : (
        <DialogSection>
          <h3 tabIndex={-1} className="text-title outline-none">
            {summary}
          </h3>
          {stepsRepeatSummary(steps, result) ? null : (
            <ApplyProgress steps={steps} result={result} />
          )}
        </DialogSection>
      )}
      {hasFinishMoving(plan, result) ? (
        <DialogSection className="py-1">
          <Disclosure
            heading="Finish moving"
            isFlush
            isDefaultExpanded={isPartial(result)}
          >
            <div className="pb-2">
              <FinishMoving
                plan={plan}
                result={result}
                hasWorkingRoute={passedModel !== ""}
                openRouterKey={testing.openRouterKey}
              />
            </div>
          </Disclosure>
        </DialogSection>
      ) : null}
    </>
  )
}
