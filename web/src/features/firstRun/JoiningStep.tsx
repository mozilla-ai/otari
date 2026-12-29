import { Button } from "@/design-system/actions/Button"
import { StepHead } from "./StepHead"

/**
 * The first screen for someone an admin added to a workspace: whose it is. The
 * workspace and its name are someone else's, so nothing here edits them.
 */
export function JoiningStep({
  workspaceName,
  onContinue,
}: {
  workspaceName: string
  onContinue: () => void
}) {
  return (
    <>
      <StepHead
        title={`You're joining ${workspaceName}`}
        sentence="An admin of this gateway added you as a member."
      />
      <div className="flex w-full flex-col items-center pt-6 md:pt-8">
        <Button
          variant="primary"
          size="lg"
          onPress={onContinue}
          className="w-full md:w-80"
        >
          Continue
        </Button>
      </div>
    </>
  )
}
