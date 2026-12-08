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

/** A `title` of its own replaces the full text as the hover; `null` sets none. */
export const TitleOverride: Story = {
  args: {
    text: "anthropic:claude-3-5-sonnet-20241022",
    title: "Claude 3.5 Sonnet, October 2024",
  },
}

/** From a lane that fits to one barely wider than the ellipsis. */
export const NarrowWidths: Story = {
  decorators: [],
  args: { text: "anthropic:claude-3-5-sonnet-20241022" },
  render: (args) => (
    <div className="flex flex-col gap-2 font-mono text-mono-caption">
      {[40, 80, 120, 200, 400].map((width) => (
        <div
          key={width}
          data-width={width}
          style={{ width }}
          className="border border-border p-0.5"
        >
          <MiddleTruncate {...args} />
        </div>
      ))}
      {[40, 80, 120, 200, 400].map((width) => (
        <div
          key={`file-${width}`}
          data-width={`file-${width}`}
          style={{ width }}
          className="border border-border p-0.5"
        >
          <MiddleTruncate
            text="customer-interview-transcripts-batch-2026-11-28.docx"
            kind="file"
          />
        </div>
      ))}
    </div>
  ),
}
