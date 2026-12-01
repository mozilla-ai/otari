import { Button } from "@/design-system/actions/Button"

/** The way out that should not compete with the way forward: a caption-sized button. */
export function QuietAction({
  children,
  onPress,
  isPending,
}: {
  children: string
  onPress: () => void
  isPending?: boolean
}) {
  // The first-run sheet's quieted way out: a ghost there drops its edge.
  return (
    <div className="otari-setup-actions">
      <Button
        variant="ghost"
        isPending={isPending}
        onPress={onPress}
        className="text-caption text-subtle hover:text-foreground min-h-11"
      >
        {children}
      </Button>
    </div>
  )
}
