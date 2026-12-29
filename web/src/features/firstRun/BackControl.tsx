import { FiArrowLeft } from "react-icons/fi"
import { Button } from "@/design-system/actions/Button"

/**
 * The way back one step: pinned to the page's top-left corner, beside the
 * mark and outside the centred column, so it sits in the same place on every
 * step that has one. It moves within the flow and keeps everything chosen;
 * "I'll do this later" is the way out of it.
 */
export function BackControl({ onPress }: { onPress: () => void }) {
  return (
    <div className="otari-setup-actions absolute top-3 left-2 md:top-8 md:left-6">
      <Button
        variant="ghost"
        onPress={onPress}
        className="text-caption text-subtle hover:text-foreground min-h-11 gap-1.5 px-2"
      >
        <FiArrowLeft size={14} aria-hidden />
        Back
      </Button>
    </div>
  )
}
