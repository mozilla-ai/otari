import { render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

import { PendingAttachmentChips, SentAttachmentList } from "./AttachmentChips"

const NAME = "very-long-report-name-final-v3.pdf"

describe("AttachmentChips", () => {
  it("puts the full file name on hover for a pending file", () => {
    render(
      <PendingAttachmentChips
        attachments={[
          { key: "a", filename: NAME, bytes: 2048, status: "ready" } as never,
        ]}
        onRemove={vi.fn()}
      />,
    )
    expect(screen.getByTitle(NAME)).toBeInTheDocument()
  })

  it("puts the full file name on hover for a sent file", () => {
    render(
      <SentAttachmentList attachments={[{ filename: NAME, bytes: 2048 }]} />,
    )
    expect(screen.getByTitle(NAME)).toBeInTheDocument()
  })
})
