import type { ReactNode } from "react"
import type { ScanTone } from "@/design-system/feedback/Dialog"

/**
 * What one step puts in the import dialog's frame. The frame stays mounted for
 * the whole journey (one title, one size); each step fills its slots.
 */
export interface StepFace {
  /** The header's line under the fixed title: `Step 1 of 3 · Connect`. */
  description: string
  mark?: ReactNode
  body: ReactNode
  /** What happens next, or why the primary is held. */
  footerStart?: ReactNode
  actions?: ReactNode
  /** Something in flight: a scan, the apply, the test call. */
  status?: ReactNode
  isScanning?: boolean
  scanTone?: ScanTone
  isDismissable?: boolean
}

/** `Step 2 of 3 · Review`. */
export function stepLine(step: number, name: string): string {
  return `Step ${step} of 3 · ${name}`
}

/** A router link in the dialog's prose, with a phone's 44px tap target. */
export const INLINE_LINK =
  "text-link hover:text-link-hover underline max-md:inline-flex max-md:min-h-11 max-md:items-center"
