import type { Meta, StoryObj } from "@storybook/react-vite"
import { useState } from "react"

import { RadioGroup } from "./RadioGroup"

const RETENTION = [
  {
    value: "30d",
    label: "30 days",
    description: "The default. Enough to answer a billing question.",
  },
  {
    value: "1y",
    label: "1 year",
    description: "For a deployment that reports usage quarterly.",
  },
  {
    value: "forever",
    label: "Keep everything",
    description: "Rows are never pruned. The table grows without bound.",
  },
]

/**
 * One of a short set, with every option on screen at once.
 *
 * The line against `Select`: a radio group spends vertical space to make the
 * alternatives readable, so it is for a choice whose options need explaining or
 * where seeing all of them at once is the point. Past about five, or where the
 * labels are self-evident, `Select` is the smaller control.
 */
const meta = {
  title: "Design system/Forms/RadioGroup",
  component: RadioGroup,
  args: {
    label: "Usage retention",
    value: "30d",
    onChange: () => {},
    options: RETENTION,
  },
  parameters: { layout: "padded" },
} satisfies Meta<typeof RadioGroup>

export default meta

type Story = StoryObj<typeof meta>

/** The case this control is for: three options that each need a sentence. */
export const Default: Story = {
  render: () => {
    const [value, setValue] = useState("30d")
    return (
      <RadioGroup
        label="Usage retention"
        value={value}
        onChange={setValue}
        options={RETENTION}
        description="Applies to every workspace in this deployment."
        className="w-96"
      />
    )
  },
}

/** Without per-option descriptions, which is where `Select` is usually better. */
export const LabelsOnly: Story = {
  args: {
    label: "Scope",
    value: "workspace",
    options: [
      { value: "workspace", label: "This workspace" },
      { value: "organization", label: "Every workspace" },
    ],
    className: "w-96",
  },
}

/** `horizontal` only for two or three short labels; it wraps badly past that. */
export const Horizontal: Story = {
  args: {
    label: "Scope",
    value: "workspace",
    orientation: "horizontal",
    options: [
      { value: "workspace", label: "This workspace" },
      { value: "organization", label: "Every workspace" },
    ],
    className: "w-96",
  },
}

/** An option that exists but cannot be taken, shown rather than hidden. */
export const OptionDisabled: Story = {
  args: {
    label: "Scope",
    value: "workspace",
    options: [
      { value: "workspace", label: "This workspace" },
      {
        value: "organization",
        label: "Every workspace",
        description: "Needs an organization owner.",
        isDisabled: true,
      },
    ],
    className: "w-96",
  },
}

export const Invalid: Story = {
  args: {
    value: "",
    isInvalid: true,
    errorMessage: "Pick a retention window.",
    className: "w-96",
  },
}

/**
 * `isRequired` marks the group through HeroUI's own `[data-required]` rule, so
 * the mark lands on the group's label rather than on any one option.
 */
export const Required: Story = {
  args: { value: "", isRequired: true, className: "w-96" },
}

/**
 * `hideLabel` keeps the accessible name and takes the visible one away, for a
 * group whose surroundings already say what it chooses: the catalog's filter
 * rail heads each group itself, and would otherwise print every label twice.
 */
export const LabelHidden: Story = {
  args: {
    label: "Model age",
    hideLabel: true,
    value: "365",
    options: [
      { value: "0", label: "Any" },
      { value: "365", label: "Past year" },
    ],
    className: "w-96",
  },
}

/**
 * `detail` draws what a chosen option asks next under it, in the option's
 * own indent, rather than after the whole group where it would read as
 * belonging to the last option.
 */
export const OptionDetail: Story = {
  render: () => {
    const [value, setValue] = useState("export")
    return (
      <RadioGroup
        label="Where logs go"
        value={value}
        onChange={setValue}
        className="w-96"
        options={[
          {
            value: "export",
            label: "Export them",
            description: "Sent on to a collector you run.",
            detail:
              value === "export" ? (
                <label className="flex flex-col gap-1 text-caption">
                  Collector URL
                  <input className="border border-border px-2 py-1" />
                </label>
              ) : undefined,
          },
          {
            value: "keep",
            label: "Keep them here",
            description: "Stored with the deployment's own database.",
          },
        ]}
      />
    )
  },
}
