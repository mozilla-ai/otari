import { createContext, type ReactNode, useContext, useState } from "react"
import type { IssuedInvitation } from "@/client"
import { InvitationLinkDialog } from "@/features/organization/InvitationLinkDialog"
import { useToast } from "@/shared/hooks/useToast"

const Context = createContext<((issued: IssuedInvitation) => void) | null>(null)

/**
 * Shows what a Send again issued, above every page.
 *
 * A resent link replaces one that has already stopped working, and the server
 * hands it out once. The screen that pressed Send again can be gone by the
 * time the answer lands (another view, another workspace, another page), so
 * the answer is shown from here rather than from that screen.
 */
export function InvitationLinksProvider({ children }: { children: ReactNode }) {
  const [shown, setShown] = useState<IssuedInvitation>()
  const toast = useToast()
  const show = (issued: IssuedInvitation) => {
    if (issued.accept_link === null) {
      // Nothing to hand over, so the only sign it worked is this.
      toast.show({ title: "Invitation sent again", description: issued.email })
      return
    }
    setShown(issued)
  }
  return (
    <Context.Provider value={show}>
      {children}
      {shown?.accept_link ? (
        <InvitationLinkDialog
          email={shown.email}
          acceptLink={shown.accept_link}
          expiresAt={shown.invitation.expires_at}
          isOpen
          onClose={() => setShown(undefined)}
          title="Share the new link"
        />
      ) : null}
    </Context.Provider>
  )
}

export function useShowIssuedInvitation(): (issued: IssuedInvitation) => void {
  const show = useContext(Context)
  if (show === null) {
    throw new Error(
      "useShowIssuedInvitation must be used within an InvitationLinksProvider",
    )
  }
  return show
}
