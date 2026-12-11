import type { Meta, StoryObj } from "@storybook/react-vite"
import { useRef, useState } from "react"

import { Button as ActionButton } from "./Button"
import { CopyButton } from "./CopyButton"
import {
  CONCEALED_SECRET,
  CopyableValue,
  CopyField,
  concealedFingerprint,
} from "./CopyField"

/**
 * The three ways a value an operator has to paste elsewhere is handed over.
 *
 * One file, because choosing between them is one decision: `CopyField` for a
 * value being handed out (a fresh key, a curl snippet), `CopyableValue` for an
 * identifier inside a table row, `CopyButton` when the layout is already yours.
 *
 * All three degrade on a non-secure origin, which this dashboard is routinely
 * served from: the Clipboard API is undefined there, so the text is selected on
 * click and Ctrl/Cmd-C always works. "Copied!" is only claimed when it truly
 * copied, the tooltip says so, and a blocked copy says that instead.
 */
// Required props on the meta, so a story that supplies its own `render` still
// satisfies the component's contract without restating them.
const meta = {
  title: "Design system/Actions/Copy",
  component: CopyField,
  args: {
    label: "Your new API key",
    value: "otari_sk_9f3c1a7b4e2d8065af13c9b27d4e5f60",
  },
} satisfies Meta<typeof CopyField>

export default meta

type Story = StoryObj<typeof meta>

/**
 * The label is a real `<label>` for the field, not a caption beside it: these
 * values are handed over in pairs and threes, so "which field is this" has to be
 * answerable by a screen reader.
 */
export const Field: Story = {
  args: {
    label: "Your new API key",
    value: "otari_sk_9f3c1a7b4e2d8065af13c9b27d4e5f60",
  },
  render: (args) => (
    <div className="w-[36rem]">
      <CopyField {...args} />
    </div>
  ),
}

/** `multiline` swaps the input for a textarea, for a snippet rather than a token. */
export const MultilineField: Story = {
  args: {
    label: "Try it with curl",
    isMultiline: true,
    value: `curl https://gateway.example.com/api/v1/chat/completions \\
  -H "Authorization: Bearer otari_sk_…" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"openai:gpt-4o-mini","messages":[{"role":"user","content":"hi"}]}'`,
  },
  render: (args) => (
    <div className="w-[36rem]">
      <CopyField {...args} />
    </div>
  ),
}

/** How the Keys page's one-time reveal actually stacks them. */
export const FieldGroup: Story = {
  render: () => (
    <div className="flex w-[36rem] flex-col gap-4">
      <CopyField label="Key id" value="key_01JQZ8X2M4" />
      <CopyField
        label="Secret"
        value="otari_sk_9f3c1a7b4e2d8065af13c9b27d4e5f60"
      />
    </div>
  ),
}

/**
 * An identifier inside a row, takeable either way: highlighted with the mouse
 * like ordinary text, or copied in one press. The pointer handlers exist so a
 * text drag survives a react-aria table row's own press handling.
 */
export const InlineValue: Story = {
  render: () => (
    <div className="flex w-[32rem] flex-col divide-y divide-border rounded-lg border border-border bg-surface">
      {[
        "req_01JQZ8X2M4B7VYK3",
        "req_01JQZ8X2M4B7VYK4",
        "req_01JQZ8X2M4B7VYK5",
      ].map((id) => (
        <div key={id} className="flex items-center justify-between px-4 py-2">
          <CopyableValue
            value={id}
            label="request id"
            className="font-mono text-caption"
          />
          <span className="text-caption">200</span>
        </div>
      ))}
    </div>
  ),
}

/**
 * `children` renders a display form that differs from what a copy yields: the
 * full model key is copied, the truncated one is shown.
 */
export const InlineValueTruncated: Story = {
  render: () => (
    <CopyableValue
      value="openai:gpt-4o-mini-2024-07-18"
      label="model"
      className="font-mono text-caption"
    >
      openai:gpt-4o-mini…
    </CopyableValue>
  ),
}

/**
 * `isTruncated` ellipsizes a value too long for the room it is given and keeps
 * the copy control in view, so a header can hold an id of any length.
 */
export const InlineValueEllipsized: Story = {
  render: () => (
    <div className="flex w-48 min-w-0 rounded-lg border border-border bg-surface px-3 py-2">
      <CopyableValue
        value="s-7c1f0e2a9b4d4e6f8a3b5c7d9e1f2a4b"
        label="trace ID"
        className="font-mono text-caption"
        isTruncated
      />
    </div>
  ),
}

/** The button alone, when the surrounding layout is already yours. */
export const Button: Story = {
  render: () => (
    <span className="inline-flex items-center gap-2">
      <span className="font-mono text-caption">
        https://gateway.example.com/v1
      </span>
      <CopyButton value="https://gateway.example.com/v1" label="base URL" />
    </span>
  ),
}

/**
 * `concealed` hands a credential over without putting it on screen.
 *
 * The plaintext reaches the DOM only once the operator asks for it, while Copy
 * copies the real value either way. So a key can be pasted elsewhere without
 * ever being read off the screen, which is the point: a screen share or a
 * screenshot of this page does not leak it.
 *
 * `CONCEALED_SECRET` is the stand-in, and it is one fixed run rather than a
 * bullet per character. The length of a key is itself something not to show.
 *
 * A snippet passes the same snippet built around the stand-in, so what is
 * hidden is the key rather than the request that explains it.
 */
export const Concealed: Story = {
  render: () => (
    <div className="flex w-[34rem] flex-col gap-4">
      <CopyField
        label="API key"
        value="sk-otari-4f8a2c9e1b7d3a6f5e0c8b2d"
        concealed={CONCEALED_SECRET}
      />
      <CopyField
        label="Example request"
        isMultiline
        value={`curl https://gateway.example.com/api/v1/chat/completions \\\n  -H "Authorization: Bearer sk-otari-4f8a2c9e1b7d3a6f5e0c8b2d"`}
        concealed={`curl https://gateway.example.com/api/v1/chat/completions \\\n  -H "Authorization: Bearer ${CONCEALED_SECRET}"`}
      />
    </div>
  ),
}

/** Explicit opt-in for an uncontrolled field that starts visible. */
export const RevealedOnArrival: Story = {
  render: () => (
    <div className="flex w-[34rem] flex-col gap-4">
      <CopyField
        label="Secret key"
        value="otari-sk-9f3a1c77b0e244d1e8a972fc0a3bc5d8"
        concealed={CONCEALED_SECRET}
        defaultRevealed
      />
    </div>
  ),
}

/**
 * Several fields carrying one credential, revealing and concealing together.
 *
 * `isRevealed` and `onRevealChange` make the field controlled, so the caller
 * holds one piece of state and the key and the requests that embed it cannot
 * end up in two states on one screen. The eye stays on every field: whichever
 * one is pressed moves all of them.
 */
export const CoupledReveal: Story = {
  render: function CoupledRevealStory() {
    const [isRevealed, setIsRevealed] = useState(false)
    const key = "otari-sk-9f3a1c77b0e244d1e8a972fc0a3bc5d8"
    const fingerprint = concealedFingerprint(key.slice(0, 15), key.slice(-4))
    const request = (secret: string) =>
      `curl https://gateway.example.com/v1/chat/completions \\\n  -H "Authorization: Bearer ${secret}"`
    return (
      <div className="flex w-[34rem] flex-col gap-4">
        <CopyField
          label="Secret key"
          value={key}
          concealed={fingerprint}
          isRevealed={isRevealed}
          onRevealChange={setIsRevealed}
        />
        <CopyField
          label="Example request"
          isMultiline
          value={request(key)}
          concealed={request(fingerprint)}
          isRevealed={isRevealed}
          onRevealChange={setIsRevealed}
        />
      </div>
    )
  },
}

/**
 * `onCopy` reports a copy that truly copied, for a caller that has to know a
 * one-time secret was taken: here, a count of the keys still to copy.
 */
export const ReportsCopy: Story = {
  render: function ReportsCopyStory() {
    const keys = [
      { name: "staging", secret: "otari-sk-1b7d3a6f5e0c8b2d4f8a2c9e" },
      { name: "ci-smoke", secret: "otari-sk-0a3bc5d89f3a1c77b0e244d1" },
    ]
    const [copied, setCopied] = useState<ReadonlySet<string>>(new Set())
    return (
      <div className="flex w-[34rem] flex-col gap-4">
        <p className="text-caption">{`${keys.length - copied.size} still to copy`}</p>
        {keys.map((key) => (
          <CopyField
            key={key.name}
            label={key.name}
            value={key.secret}
            concealed={concealedFingerprint(
              key.secret.slice(0, 15),
              key.secret.slice(-4),
            )}
            onCopy={() =>
              setCopied((current) => new Set(current).add(key.name))
            }
          />
        ))}
      </div>
    )
  },
}

/** The caller can focus the field through `fieldRef`. */
export const WithFieldRef: Story = {
  render: () => {
    const fieldRef = useRef<HTMLInputElement | HTMLTextAreaElement | null>(null)
    return (
      <div className="flex w-[34rem] flex-col gap-3">
        <CopyField
          label="API key"
          value="sk-otari-4f8a2c9e1b7d3a6f5e0c8b2d"
          fieldRef={fieldRef}
        />
        <button
          type="button"
          className="min-h-11 self-start border border-control-border px-3 text-body"
          onClick={() => {
            fieldRef.current?.focus()
            fieldRef.current?.select()
          }}
        >
          Select the value from outside the field
        </button>
      </div>
    )
  },
}

/**
 * `action` puts a control beside the field, which moves the copy affordance
 * inside the field and drops the button from the label row. It is the
 * arrangement a value comes in when the operator has something to do with it
 * once pasted: paste the record, then press Verify.
 *
 * Typed `ReactElement` rather than `ReactNode`, because the latter admits
 * `false`: `action={enabled && <Button />}` compiled and then silently fell
 * back to the default arrangement, which is the one this exists to replace.
 * It is also excluded from `multiline` at the type level, since the right
 * padding an in-field control needs indents every line of a textarea instead
 * of making room on the first.
 */
export const FieldWithAction: Story = {
  render: () => (
    <div className="w-[48rem]">
      <CopyField
        label="Copy TXT record for example.com"
        value="otari-verify=9f3c1a7b4e2d8065af13c9b27d4e5f60"
        action={<ActionButton variant="primary">Verify</ActionButton>}
      />
    </div>
  ),
}
