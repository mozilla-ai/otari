import type { Meta, StoryObj } from "@storybook/react-vite"

import { MiddleTruncate } from "./MiddleTruncate"

const meta = {
  title: "Design system/Content/MiddleTruncate",
  component: MiddleTruncate,
  decorators: [
    (Story) => (
      <div className="w-56 border border-border p-2">
        <Story />
      </div>
    ),
  ],
} satisfies Meta<typeof MiddleTruncate>

export default meta

type Story = StoryObj<typeof meta>

/** A file name keeps its extension and the end of its stem. */
export const File: Story = {
  args: { text: "very-long-report-name-final-v3.pdf", kind: "file" },
}

/** A model id keeps its date or version. */
export const ModelId: Story = {
  args: { text: "anthropic:claude-3-5-sonnet-20241022" },
}

/** Text that fits reads as plain text. */
export const Fits: Story = {
  args: { text: "gpt-4o-mini", kind: "id" },
}
