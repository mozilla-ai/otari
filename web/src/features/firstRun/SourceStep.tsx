import type { ReactNode } from "react"
import { FiCode, FiTerminal } from "react-icons/fi"
import { Button } from "@/design-system/actions/Button"
import { QuietAction } from "./QuietAction"
import { StepHead } from "./StepHead"

export type RequestSource = "agent" | "code"

function SourceTarget({
  icon,
  title,
  examples,
  onPress,
}: {
  icon: ReactNode
  title: string
  examples: string
  onPress: () => void
}) {
  return (
    <Button
      variant="ghost"
      onPress={onPress}
      className="border-border-strong bg-surface hover:bg-surface-alt flex h-auto w-full min-w-0 flex-row items-start justify-start gap-4 border p-4 text-left whitespace-normal sm:w-auto sm:flex-1 sm:flex-col sm:gap-5 sm:p-6"
    >
      <span className="text-subtle shrink-0 pt-0.5 sm:pt-0" aria-hidden>
        {icon}
      </span>
      <span className="flex min-w-0 flex-col gap-1">
        <span className="text-title">{title}</span>
        <span className="text-caption text-subtle">{examples}</span>
      </span>
    </Button>
  )
}

/**
 * One decision: what Otari is for. A coding agent run on open-weight models,
 * or API keys to call models from a product. Both end at the same first
 * request; choosing moves on.
 */
export function SourceStep({
  onChoose,
  onLater,
  isLeaving,
}: {
  onChoose: (source: RequestSource) => void
  onLater: () => void
  isLeaving: boolean
}) {
  return (
    <>
      <StepHead title="What will you use Otari for?" />
      <div className="flex w-full flex-col items-center gap-4 pt-8">
        <div className="flex w-full flex-col gap-4 sm:flex-row md:w-[40rem]">
          <SourceTarget
            icon={<FiTerminal size={18} />}
            title="Use Otari in my coding agent"
            examples="Run your coding agent on open-weight models."
            onPress={() => onChoose("agent")}
          />
          <SourceTarget
            icon={<FiCode size={18} />}
            title="Use Otari in my product"
            examples="Get an API key and call models from your code, or anywhere else."
            onPress={() => onChoose("code")}
          />
        </div>
        <div className="pt-4">
          <QuietAction onPress={onLater} isPending={isLeaving}>
            I'll do this later
          </QuietAction>
        </div>
      </div>
    </>
  )
}
