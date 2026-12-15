import type { Meta, StoryObj } from "@storybook/react-vite"
import { useEffect, useRef } from "react"

import { Button } from "@/design-system/actions/Button"
import { Toaster } from "./Toaster"
import { type ToastInput, useToastQueue } from "./useToastQueue"

const EVENT: ToastInput = {
  title: "Event created",
  description: "Sunday · December 3 at 9:00 AM",
  actionLabel: "Undo",
  onAction: () => {},
}

/**
 * The stack a queue's toasts appear in, fixed to the bottom of the viewport.
 *
 * Newest in front; each older one peeks 14px above the last and narrows a
 * step, up to three. Hover the stack, or tab into it, to fan it out and hold
 * every countdown; Escape dismisses the toast that has focus.
 */
const meta = {
  title: "Design system/Feedback/Toaster",
  component: Toaster,
  args: { toasts: [], onDismiss: () => {} },
  parameters: { layout: "fullscreen" },
} satisfies Meta<typeof Toaster>

export default meta

type Story = StoryObj<typeof meta>

function Playground({ seed }: { seed: ToastInput[] }) {
  const queue = useToastQueue()
  const seeded = useRef(false)
  useEffect(() => {
    if (seeded.current) return
    seeded.current = true
    for (const toast of seed) queue.show(toast)
  })
  return (
    <div className="flex min-h-dvh flex-wrap content-start gap-3 p-6">
      <Button variant="primary" onPress={() => queue.show(EVENT)}>
        Raise with action
      </Button>
      <Button
        variant="ghost"
        onPress={() =>
          queue.show({ title: "Key revoked", description: "gw-AbC3…7xKp" })
        }
      >
        Raise without action
      </Button>
      <Button
        variant="ghost"
        onPress={() =>
          queue.show({ title: "Provider connected", durationMs: 0 })
        }
      >
        Raise persistent
      </Button>
      <Toaster toasts={queue.toasts} onDismiss={queue.dismiss} />
    </div>
  )
}

/** Three stacked, the front one counting down. Raise more to see the queue. */
export const Stacked: Story = {
  render: () => (
    <Playground
      seed={[
        { title: "Workspace renamed", durationMs: 0 },
        { title: "Budget updated", description: "$250 a month", durationMs: 0 },
        { ...EVENT, durationMs: 60_000 },
      ]}
    />
  ),
}

/** Empty until a button raises one, at the default five seconds. */
export const Interactive: Story = {
  render: () => <Playground seed={[]} />,
}
