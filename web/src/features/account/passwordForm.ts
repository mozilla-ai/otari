import type { CallerIdentity } from "@/client"

/**
 * What the signed-in identity asks for, which is the whole of what the password
 * form has to render.
 *
 * Every flag is the caller's own state and none is the deployment's:
 * `sign_in_methods` says which credentials this gateway accepts, and the form
 * turns on which one the person reading it holds. They are the conditions
 * `PUT /v1/auth/password` branches on, so a form built from them cannot ask for
 * a field the gateway ignores or omit one it requires.
 *
 * Shared by the card and the dialog rather than derived twice: the control that
 * opens the form and the one that completes it have to say the same words, and
 * `FormDialog` makes that a contract.
 */
export type PasswordFormShape =
  | {
      kind: "change_password"
      email: string | undefined
      needsEmail: boolean
    }
  | {
      kind: "claim_deployment"
      email: string | undefined
      needsEmail: boolean
    }
  | {
      kind: "provider_managed"
      email: string | undefined
    }
  | {
      kind: "add_password"
      email: string | undefined
      needsEmail: boolean
    }

export function passwordFormShape(caller: CallerIdentity): PasswordFormShape {
  const email = caller.email ?? undefined
  const needsEmail = !caller.email
  if (caller.has_password) {
    return { kind: "change_password", email, needsEmail }
  }
  if (caller.claims_deployment) {
    return { kind: "claim_deployment", email, needsEmail }
  }
  if (caller.signs_in_with_a_provider) {
    return { kind: "provider_managed", email }
  }
  return { kind: "add_password", email, needsEmail }
}

function assertNever(value: never): never {
  throw new Error(`Unexpected PasswordFormShape: ${JSON.stringify(value)}`)
}

/**
 * Whether there is a password for this identity to set at all.
 *
 * The gateway refuses a first password to an account a provider signs in. A password it already
 * holds can still be replaced, which is why this checks `kind` rather than the provider alone.
 */
export function canSetPassword(shape: PasswordFormShape): boolean {
  switch (shape.kind) {
    case "change_password":
    case "claim_deployment":
    case "add_password":
      return true
    case "provider_managed":
      return false
    default:
      return assertNever(shape)
  }
}

/** The card's line about what this account signs in with today. */
export function passwordSummary(shape: PasswordFormShape): string {
  switch (shape.kind) {
    case "change_password":
      return "The password you sign in to this dashboard with. Changing it ends every other session this identity holds; this one stays signed in."
    case "claim_deployment": {
      const action = shape.email
        ? `Set a password to sign in as ${shape.email} from now on.`
        : "Set an address and a password to sign in as yourself from now on."
      return `This gateway still signs in with its master key. ${action} The master key stays the credential for the management API, and it can still reset this password if you forget it.`
    }
    case "provider_managed":
      return "You sign in through a connected account. This gateway does not give such an account a password as well, so there is none to set here."
    case "add_password":
      return "You have no dashboard password. However you signed in keeps working, and a password is what lets you sign in where that is not available."
    default:
      return assertNever(shape)
  }
}

/** The dialog's one line under its title: the consequence, not the title again. */
export function passwordDialogDescription(shape: PasswordFormShape): string {
  switch (shape.kind) {
    case "change_password":
      return "You stay signed in here; every other session this identity holds ends."
    case "claim_deployment":
      return shape.email
        ? `The password ${shape.email} signs in with from now on. The master key stops being a dashboard login.`
        : "The address and password this deployment signs in with from now on. The master key stops being a dashboard login."
    case "provider_managed":
      return ""
    case "add_password":
      return "A second way in, beside however you sign in now. Every other session this identity holds ends."
    default:
      return assertNever(shape)
  }
}

/** The label the card's trigger and the dialog's submit both carry. */
export function passwordAction(shape: PasswordFormShape): string {
  switch (shape.kind) {
    case "change_password":
      return "Change password"
    case "claim_deployment":
      return "Claim this deployment"
    case "provider_managed":
      return ""
    case "add_password":
      return "Set a password"
    default:
      return assertNever(shape)
  }
}
