import { Button } from "@/design-system/actions/Button"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { QuietAction } from "./QuietAction"
import { StepHead } from "./StepHead"

const REASONS: readonly { title: string; body: string }[] = [
  { title: "Hosted by Mozilla AI", body: "Open-weight models, run for you." },
  { title: "Zero data retention", body: "On every one of the 200." },
  {
    title: "Web search and code execution",
    body: "Tools your models can call.",
  },
  { title: "One key on this gateway", body: "No provider accounts to set up." },
]

/** The way into Import from OpenRouter, for an operator moving from there. */
export const IMPORT_OPENROUTER_LABEL = "Import from OpenRouter"

/**
 * Import from OpenRouter as one of the setup choices: outlined, so it reads as
 * a real way forward for someone coming from there without competing with the
 * screen's primary.
 */
export function ImportOpenRouterChoice({ onPress }: { onPress: () => void }) {
  return (
    <div className="flex w-full flex-col items-center gap-1.5">
      <Button size="lg" onPress={onPress} className="w-full md:w-80">
        {IMPORT_OPENROUTER_LABEL}
      </Button>
      <p className="text-caption text-subtle text-center text-pretty">
        Preview your keys and limits before you switch.
      </p>
    </div>
  )
}

const VENDORS =
  "Alibaba · Mistral AI · DeepSeek · NVIDIA · Meta · Z.ai · Moonshot AI · Tencent · +29 more"

/**
 * Where the models come from: otari.ai's, through one connection, or the
 * operator's own provider key. Connecting is the offer; the key is the quiet
 * way past it. Nothing is sent to otari.ai until Connect is pressed.
 */
export function ModelsStep({
  isStarting,
  error,
  ended,
  onConnect,
  onOwnKeys,
  onImportOpenRouter,
}: {
  isStarting: boolean
  error: unknown
  /** How the last attempt ended, when it did not connect. */
  ended: string | undefined
  onConnect: () => void
  onOwnKeys: () => void
  /** Leaves for Import from OpenRouter; absent where this gateway does not offer it. */
  onImportOpenRouter?: () => void
}) {
  return (
    <>
      <StepHead
        title="200 open-weight models. One key."
        sentence="Connect this gateway to otari.ai to call them."
      />
      <div className="flex w-full flex-col items-center gap-6 pt-8">
        <section
          aria-label="What connecting gives this gateway"
          className="border-border-strong bg-surface w-full border md:w-[40rem]"
        >
          <ol className="flex flex-col px-4 pt-1 md:px-6">
            {REASONS.map((reason, index) => (
              <li
                key={reason.title}
                className="border-border flex items-baseline gap-3 border-b py-2.5"
              >
                <span
                  aria-hidden
                  className="text-mono-micro text-accent w-4 shrink-0"
                >
                  {String(index + 1).padStart(2, "0")}
                </span>
                <span className="text-caption text-pretty">
                  <span className="text-emphasis">{reason.title}</span>{" "}
                  <span className="text-subtle">{reason.body}</span>
                </span>
              </li>
            ))}
          </ol>
          <p className="text-mono-caption text-subtle px-4 pt-3 pb-3.5 md:px-6">
            {VENDORS}
          </p>
          <div className="bg-primary-subtle flex flex-col gap-0.5 px-4 pt-3.5 pb-4 md:px-6">
            <p className="text-caption text-emphasis text-primary-subtle-foreground text-pretty">
              New accounts start with $2 of credit.
            </p>
            <p className="text-caption text-pretty">
              Charged per request from your otari.ai wallet. What you send there
              leaves this gateway.
            </p>
          </div>
        </section>
        {ended ? (
          <p role="status" className="text-caption text-pretty">
            {ended}
          </p>
        ) : null}
        <ErrorBanner error={error} />
        <Button
          variant="primary"
          size="lg"
          isPending={isStarting}
          onPress={onConnect}
          className="w-full md:w-80"
        >
          {ended ? "Try again" : "Connect otari.ai"}
        </Button>
        {onImportOpenRouter ? (
          <ImportOpenRouterChoice onPress={onImportOpenRouter} />
        ) : null}
        <QuietAction onPress={onOwnKeys}>
          No, I'll bring my own keys
        </QuietAction>
      </div>
    </>
  )
}
