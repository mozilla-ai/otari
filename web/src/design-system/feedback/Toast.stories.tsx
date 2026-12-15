import type { Meta, StoryObj } from "@storybook/react-vite"

import { Toast } from "./Toast"

/**
 * One toast, out of its stack: what just happened, a line of detail, and at
 * most one control, drawn as the full-height right edge behind a rule.
 *
 * The close floats off the top-right corner and a stroke traces its edge over
 * `durationMs`. Hover or focus anywhere on the toast holds both the stroke and
 * the countdown. A page raises these through `Toaster`, not by rendering one.
 */
const meta = {
  title: "Design system/Feedback/Toast",
  component: Toast,
  args: {
    title: "Event created",
    description: "Sunday · December 3 at 9:00 AM",
    onDismiss: () => {},
    // Long enough to look at; the countdown is still moving.
    durationMs: 60_000,
  },
  decorators: [
    (Story) => (
      <div className="w-[24rem] max-w-[calc(100vw-2rem)] pt-10">
        <Story />
      </div>
    ),
  ],
} satisfies Meta<typeof Toast>

export default meta

type Story = StoryObj<typeof meta>

/** Title and detail, with the countdown on the close's edge. */
export const Default: Story = {}

/** The action fills the right edge, full height, behind one rule. */
export const WithAction: Story = {
  args: { actionLabel: "Undo", onAction: () => {} },
}

/** The title alone, which is the shape of most confirmations. */
export const TitleOnly: Story = {
  args: { title: "Key revoked", description: undefined },
}

/** `durationMs={0}` stays until dismissed, and the close draws no countdown. */
export const Persistent: Story = {
  args: { durationMs: 0, actionLabel: "Undo", onAction: () => {} },
}

/** Held by its caller, as a hovered stack holds every toast in it. */
export const Paused: Story = {
  args: { isPaused: true, durationMs: 8000 },
}

/**
 * Both themes at once, whatever the toolbar says: the same square surface and
 * control-edge hairline on each, with no shadow on either.
 */
export const BothThemes: Story = {
  decorators: [
    (Story) => (
      <div className="flex flex-col">
        <div data-theme="light" className="bg-background p-6">
          <div className="w-[24rem] max-w-[calc(100vw-3rem)] pt-10">
            <Story />
          </div>
        </div>
        <div data-theme="dark" className="dark bg-background p-6">
          <div className="w-[24rem] max-w-[calc(100vw-3rem)] pt-10">
            <Story />
          </div>
        </div>
      </div>
    ),
  ],
  args: { actionLabel: "Undo", onAction: () => {} },
}
