import { PageIntro } from "@/design-system/layout/PageIntro"
import { PageStack } from "@/design-system/layout/PageStack"
import { AccessTokensCard } from "@/features/account/AccessTokensCard"
import { AppearanceCard } from "@/features/account/AppearanceCard"
import { AvatarCard } from "@/features/account/avatar/AvatarCard"
import { DeleteAccountCard } from "@/features/account/DeleteAccountCard"
import { IpConsentCard } from "@/features/account/IpConsentCard"
import { AccountSections } from "@/features/account/overlayAccountSections"
import { PasskeysCard } from "@/features/account/PasskeysCard"
import { PasswordCard } from "@/features/account/PasswordCard"
import { ProfileCard } from "@/features/account/ProfileCard"
import { useDeployment } from "@/shared/hooks/useDeployment"

export function AccountPage() {
  const { passkeys_enabled } = useDeployment()

  return (
    <PageStack>
      <PageIntro title="Account settings" />
      <ProfileCard />
      <AvatarCard />
      <AppearanceCard />
      <PasswordCard />
      {/* Absent where the deployment turned passkeys off: the card would ask
          routes that are not there. A deployment that merely has not set them
          up still shows it, saying so. */}
      {passkeys_enabled ? <PasskeysCard /> : null}
      <AccessTokensCard />
      <IpConsentCard />
      <AccountSections />
      <DeleteAccountCard />
    </PageStack>
  )
}
