import type { Meta, StoryObj } from "@storybook/react-vite"
import { Collection } from "./Collection"
import { PageIntro } from "./PageIntro"
import { PageStack } from "./PageStack"
import { Section } from "./Section"

/**
 * What every page is wrapped in. It keeps loose content apart and leaves no
 * space between a line and the part it belongs to.
 */
const meta = {
  title: "Design system/Layout/PageStack",
  component: PageStack,
  args: { children: null },
  parameters: { layout: "fullscreen" },
} satisfies Meta<typeof PageStack>

export default meta

type Story = StoryObj<typeof meta>

/** An introduction draws nothing. The first section under it draws its line. */
export const Default: Story = {
  render: () => (
    <PageStack>
      <PageIntro title="Account" />
      <Section>
        <h2 className="text-title">Your name</h2>
      </Section>
      <Section>
        <h2 className="text-title">Password</h2>
      </Section>
    </PageStack>
  ),
}

/** The list closes itself, so the section after it draws no second line. */
export const WithACollection: Story = {
  render: () => (
    <PageStack>
      <PageIntro title="Sessions" />
      <Collection as="ul" label="Sessions">
        {["This browser", "Another browser"].map((name) => (
          <li key={name} className="otari-gutter py-3 text-body">
            {name}
          </li>
        ))}
      </Collection>
      <Section>
        <h2 className="text-title">Sign out everywhere</h2>
      </Section>
    </PageStack>
  ),
}
