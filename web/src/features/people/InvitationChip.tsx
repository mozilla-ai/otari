import { Chip } from "@/design-system/indicators/Chip"

/**
 * An invited person's chip. An expired invitation needs someone to send a new
 * one, so it reads as a warning rather than as the invitation it was.
 */
export function InvitationChip({ isExpired }: { isExpired: boolean }) {
  return isExpired ? (
    <Chip tone="warning">Invitation expired</Chip>
  ) : (
    <Chip tone="accent">Invited</Chip>
  )
}
