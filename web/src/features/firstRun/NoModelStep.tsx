import { Button } from "@/design-system/actions/Button"
import { QuietAction } from "./QuietAction"
import { StepHead } from "./StepHead"

/**
 * What a first request needs and the gateway has not got: a model to name. A
 * command with a placeholder where the model goes would fail, so this says so
 * and asks again on a press, in case the list was still on its way.
 */
export function NoModelStep({
  workspaceName,
  isChecking,
  isLeaving,
  onCheck,
  onLater,
}: {
  workspaceName: string | undefined
  isChecking: boolean
  isLeaving: boolean
  onCheck: () => void
  onLater: () => void
}) {
  return (
    <>
      <StepHead
        title="No model to call yet"
        sentence={`This gateway lists no model for ${workspaceName ?? "this workspace"}. Once a provider serves one, it shows up here.`}
      />
      <div className="flex w-full flex-col items-center gap-4 pt-8">
        <Button
          variant="primary"
          size="lg"
          isPending={isChecking}
          onPress={onCheck}
          className="w-full md:w-80"
        >
          Check again
        </Button>
        <QuietAction onPress={onLater} isPending={isLeaving}>
          I'll do this later
        </QuietAction>
      </div>
    </>
  )
}
