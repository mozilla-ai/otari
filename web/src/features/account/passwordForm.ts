import type { CallerIdentity } from "@/client"

/**
 * What the signed-in identity asks for, which is the whole of what the password
 * form has to render.
 *
 * Both flags are the caller's own state and neither is the deployment's, which
 * is the correction behind mozilla-ai/otari-ai#2099: `sign_in_methods` says
 * which credentials this gateway accepts, and the form turns on which one the
 * person reading it holds. They are also exactly the two conditions
 * `PUT /v1/auth/password` branches on, so a form built from them cannot ask for
 * a field the gateway ignores or omit one it requires.
 *
 * Shared by the card and the dialog rather than derived twice: the control that
 * opens the form and the one that completes it have to say the same words, and
 * `FormDialog` makes that a contract.
 */
export interface PasswordFormShape {
  /** The identity has no sign-in address, so this call has to supply one. */
  needsEmail: boolean
  /** The identity holds a password, so replacing it means proving the old one. */
  needsCurrentPassword: boolean
  /** Setting this identity's password stops the master key signing in. */
  claimsDeployment: boolean
  /** A provider is how this identity signs in, so a password would be a second way in. */
  signsInWithAProvider: boolean
  /** The address the identity already signs in with, if it has one. */
  email: string | undefined
}

export function passwordFormShape(caller: CallerIdentity): PasswordFormShape {
  return {
    needsEmail: !caller.email,
    needsCurrentPassword: caller.has_password,
    claimsDeployment: caller.claims_deployment,
    signsInWithAProvider: caller.signs_in_with_a_provider,
    email: caller.email ?? undefined,
  }
}

/**
 * Whether there is a password for this identity to set at all.
 *
 * An account has one kind of credential, so a provider it names is its way in and the gateway
 * refuses a first password for it. A password it already holds can still be replaced, which is why
 * this reads both flags rather than the provider alone.
 */
export function canSetPassword({
  needsCurrentPassword,
  signsInWithAProvider,
}: PasswordFormShape): boolean {
  return needsCurrentPassword || !signsInWithAProvider
}

/** The card's line about what this account signs in with today. */
export function passwordSummary({
  needsCurrentPassword,
  claimsDeployment,
  signsInWithAProvider,
  email,
}: PasswordFormShape): string {
  if (needsCurrentPassword) {
    return "The password you sign in to this dashboard with. Changing it ends every other session this identity holds; this one stays signed in."
  }
  if (claimsDeployment) {
    const action = email
      ? `Set a password to sign in as ${email} from now on.`
      : "Set an address and a password to sign in as yourself from now on."
    return `This gateway still signs in with its master key. ${action} The master key stays the credential for the management API, and it can still reset this password if you forget it.`
  }
  if (signsInWithAProvider) {
    return "You sign in through a connected account, and that is this account's way in. A password would be a second one, so there is none to set here."
  }
  return "You have no dashboard password. However you signed in keeps working, and a password is what lets you sign in where that is not available."
}

/** The dialog's one line under its title: the consequence, not the title again. */
export function passwordDialogDescription({
  needsCurrentPassword,
  claimsDeployment,
  email,
}: PasswordFormShape): string {
  if (needsCurrentPassword) {
    return "You stay signed in here; every other session this identity holds ends."
  }
  if (claimsDeployment) {
    return email
      ? `The password ${email} signs in with from now on. The master key stops being a dashboard login.`
      : "The address and password this deployment signs in with from now on. The master key stops being a dashboard login."
  }
  return "A second way in, beside however you sign in now. Every other session this identity holds ends."
}

/** The label the card's trigger and the dialog's submit both carry. */
export function passwordAction({
  needsCurrentPassword,
  claimsDeployment,
}: PasswordFormShape): string {
  if (needsCurrentPassword) {
    return "Change password"
  }
  return claimsDeployment ? "Claim this deployment" : "Set a password"
}
