import type { Meta, StoryObj } from "@storybook/react-vite"
import { DataTable } from "../data/DataTable"
import { Section } from "./Section"

/**
 * One group of a page. It draws the line above itself and spaces what is
 * inside, so a page never writes a border.
 */
const meta = {
  title: "Design system/Layout/Section",
  component: Section,
  args: { children: null },
  parameters: { layout: "fullscreen" },
} satisfies Meta<typeof Section>

export default meta

type Story = StoryObj<typeof meta>

export const Default: Story = {
  render: () => (
    <Section>
      <h2 className="text-title">Your name</h2>
      <p className="text-body">How you are listed on this deployment.</p>
    </Section>
  ),
}

/** Each section draws the line above it, so two of them share one. */
export const Stacked: Story = {
  render: () => (
    <div className="otari-stack">
      {["Your name", "Avatar", "Delete account"].map((title) => (
        <Section key={title}>
          <h2 className="text-title">{title}</h2>
        </Section>
      ))}
    </div>
  ),
}

/** A collection closes itself, and the next section takes that line as its own. */
export const EndingInACollection: Story = {
  render: () => (
    <div className="otari-stack">
      <Section>
        <h2 className="text-title">Budgets</h2>
        <DataTable
          ariaLabel="Budgets"
          columns={[
            {
              id: "name",
              header: "Name",
              isRowHeader: true,
              cell: (r) => r.name,
            },
            {
              id: "limit",
              header: "Limit",
              align: "end",
              cell: (r) => r.limit,
            },
          ]}
          rows={[
            { name: "Research", limit: "$50.00" },
            { name: "Support", limit: "$20.00" },
          ]}
          getRowKey={(r: { name: string; limit: string }) => r.name}
        />
      </Section>
      <Section>
        <h2 className="text-title">Spend ceilings</h2>
      </Section>
    </div>
  ),
}
