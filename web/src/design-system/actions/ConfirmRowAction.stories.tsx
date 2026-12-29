import type { Meta, StoryObj } from "@storybook/react-vite"
import { FiArchive, FiEdit2, FiTrash2 } from "react-icons/fi"

import { ConfirmRowAction } from "./ConfirmRowAction"
import { RowAction, RowActionRow } from "./RowAction"

/**
 * For an action that deletes nothing; a delete goes through `ConfirmDialog`.
 * The armed Cancel is load-bearing, as on `ConfirmButton`.
 */
const meta = {
  title: "Design system/Actions/ConfirmRowAction",
  component: ConfirmRowAction,
  args: {
    confirmLabel: "Archive permanently",
    onConfirm: () => {},
    icon: FiArchive,
    label: "Archive",
  },
  parameters: { layout: "padded" },
} satisfies Meta<typeof ConfirmRowAction>

export default meta

type Story = StoryObj<typeof meta>

/** Press it once to arm, and watch a second control appear beside it. */
export const Default: Story = {}

/**
 * The two labels say different things: the trigger names the object, the armed
 * confirm names the consequence. The same word twice tells an operator nothing
 * about what changed.
 */
export const InALane: Story = {
  render: () => (
    <RowActionRow>
      <RowAction icon={FiEdit2} label="Edit…" onPress={() => {}} />
      <ConfirmRowAction
        icon={FiArchive}
        label="Archive"
        confirmLabel="Archive permanently"
        onConfirm={() => {}}
      />
      <ConfirmRowAction
        icon={FiTrash2}
        label="Remove the limit"
        confirmLabel="Remove"
        isDestructive
        onConfirm={() => {}}
      />
    </RowActionRow>
  ),
}

/**
 * The text form, which is what a lane with no glyph to borrow still reaches
 * for. Both halves are words here, so the escalation is the second control
 * appearing rather than a glyph becoming a sentence.
 */
export const TheTextForm: Story = {
  render: () => (
    <RowActionRow>
      <RowAction onPress={() => {}}>Edit</RowAction>
      <ConfirmRowAction confirmLabel="Revoke permanently" onConfirm={() => {}}>
        Revoke
      </ConfirmRowAction>
    </RowActionRow>
  ),
}

/** `isPending` while the mutation is in flight, after the second press. */
export const Pending: Story = { args: { isPending: true } }
