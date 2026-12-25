import type { Meta, StoryObj } from "@storybook/react-vite"
import { Collection } from "./Collection"
import { Section } from "./Section"

/**
 * A list of records that is not a table. Its lines run wall to wall and each
 * row pads itself with `otari-gutter`.
 */
const meta = {
  title: "Design system/Layout/Collection",
  component: Collection,
  args: { children: null },
  parameters: { layout: "fullscreen" },
} satisfies Meta<typeof Collection>

export default meta

type Story = StoryObj<typeof meta>

const rows = ["Research", "Support", "Billing"].map((name) => (
  <li key={name} className="otari-gutter py-3 text-body">
    {name}
  </li>
))

export const Default: Story = {
  render: () => (
    <Collection as="ul" label="Workspaces">
      {rows}
    </Collection>
  ),
}

/** Inside a section the list still reaches the walls. */
export const InsideASection: Story = {
  render: () => (
    <Section>
      <h2 className="text-title">Workspaces</h2>
      <Collection as="ul" label="Workspaces">
        {rows}
      </Collection>
    </Section>
  ),
}
