import { Button, Input, Label, TextField } from "@heroui/react"
import { useEffect, useState } from "react"
import {
  FiAlertCircle,
  FiChevronRight,
  FiEye,
  FiEyeOff,
  FiKey,
  FiMail,
} from "react-icons/fi"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { errorMessage } from "@/design-system/feedback/errorMessage"
import { IMPORT_PATH } from "@/features/accountImport/importEntry"
import { useAuth } from "@/features/auth/AuthContext"
import {
  LOGIN_REFUSAL_HINT_ID,
  LoginRefusalHint,
} from "@/features/auth/overlayLoginRefusalHint"
import { useSignInReason } from "@/features/auth/overlaySignInReason"
import type { SignInCredential } from "@/shared/api/client"
import {
  ApiError,
  createSession,
  signInWithPasskey,
  startOAuthSignIn,
} from "@/shared/api/client"
import { currentRoute, routePath } from "@/shared/helpers/appLocation"
import { mailDelivers } from "@/shared/helpers/bootstrap"
import {
  PasskeyCancelledError,
  supportsPasskeys,
} from "@/shared/helpers/webauthn"
import { useDeployment } from "@/shared/hooks/useDeployment"
import {
  analyticsErrorCode,
  analyticsStatusCode,
} from "@/shared/telemetry/errorCode"
import { TELEMETRY_EVENTS } from "@/shared/telemetry/events"
import { useTelemetry } from "@/shared/telemetry/overlayTelemetry"
import { AuthHelp } from "./AuthHelp"
import {
  AuthMethodRow,
  AuthOrRule,
  AuthProviderRows,
} from "./AuthProviderButtons"
import {
  approvalInRoute,
  approvalSignInReason,
  useApprovalAppName,
} from "./appApproval"
import { LoginPageShell } from "./LoginPageShell"
import {
  type OAuthProvider,
  oauthProviderLabel,
  renderableOAuthProviders,
} from "./oauthProviders"
import { rememberOAuthState } from "./oauthRoundTrip"
import { PublicAuthLink } from "./PublicAuthLayout"
import { SsoEntry } from "./SsoEntry"
import {
  forgetSignInAddress,
  readSignInAddress,
  rememberSignInAddress,
} from "./signInAddress"
import { forgetSignInNotice, readSignInNotice } from "./signInNotice"
import { forgetSignInReason } from "./signInReason"
import { forgetReturnTo } from "./signupReturn"
import { TermsNotice } from "./TermsNotice"

/** Whether the primary pointer is a mouse or a trackpad rather than a finger. */
function hasFinePointer(): boolean {
  return (
    typeof window.matchMedia === "function" &&
    window.matchMedia("(pointer: fine)").matches
  )
}

/** Which box an error belongs beside. */
type CredentialField = "email" | "password" | "masterKey"

/**
 * `aria` rather than react-aria's default `native`, which puts a `required`
 * attribute on the input and lets the browser cancel the submit event outright.
 * That is a correct refusal announced in the wrong place: an unstyleable bubble
 * saying "Please fill out this field", gone on the next scroll, instead of the
 * message this form renders on the field's own label row. The field still
 * carries `aria-required`, which is the part a screen reader reads.
 */
const VALIDATION = "aria" as const

// Mirrors the gateway's `core/addresses.py` shape check. Keep the two in sync
// so the sign-in screen neither locks out a stored address nor accepts one the
// gateway will refuse.
const EMAIL_PATTERN = /^[^@\s]+@[^@\s]+\.[^@\s]+$/

/**
 * A password sign-in refused because the address is not verified yet. Its own
 * class rather than a match on the wording: the password path's only 403 is
 * `EmailNotVerifiedError` (`api/routes/auth_session.py`), and the message is
 * the gateway's to phrase. Carried on the same `error` state as every other
 * refusal, so typing clears the resend link together with the message.
 */
class EmailUnverifiedRefusal extends Error {}

/**
 * The gateway's 401 to a password sign-in: it will not say whether the address
 * or the password was wrong, so a contributed hint under the field may add
 * what this build can say about where the account might be.
 */
class CredentialRefusal extends Error {}

const ERROR_IDS: Record<CredentialField, string> = {
  email: "login-email-error",
  password: "login-password-error",
  masterKey: "login-master-key-error",
}

/** The description for a signed-out visitor following a link to the import. */
export const IMPORT_SIGN_IN_REASON =
  "Sign in to this Otari gateway to preview your OpenRouter import."

const CARD = "flex flex-col gap-4"

/** The screen's one page-defining line. */
const HEADING = "text-display"

/**
 * An inline code chip. The guide used to be a tinted block, which read as a
 * second surface inside a card that already is one; a chip keeps the two names
 * an operator has to copy inside the sentence that explains them.
 * `bg-surface-alt` is the registered utility for `--color-surface-muted`:
 * `bg-surface-muted` is declared nowhere and would compile to nothing at all.
 */
const CODE_CHIP =
  "bg-surface-alt px-1 py-px font-mono text-xs whitespace-nowrap text-foreground"

/** Sits on the label row beside a refusal. */
function AlertIcon() {
  return <FiAlertCircle aria-hidden="true" className="h-3.5 w-3.5 shrink-0" />
}

/** The reveal toggle's two states, both taking `currentColor`. */
function EyeIcon({ isCrossedOut }: { isCrossedOut: boolean }) {
  const Glyph = isCrossedOut ? FiEyeOff : FiEye
  return <Glyph aria-hidden="true" className="h-4.5 w-4.5" />
}

/** The disclosure's caret, rotating with its `<details open>`. */
function DisclosureCaret() {
  return (
    <FiChevronRight
      aria-hidden="true"
      className="h-3 w-3 shrink-0 transition-transform group-open:rotate-90 motion-reduce:transition-none"
    />
  )
}

/** Label, required marker, and inline validation for a credential field. */
function LabelRow({
  label,
  error,
  errorId,
  className = "",
  messageOnOwnLine = false,
}: {
  label: string
  error: unknown
  errorId: string
  /** Placement in the caller's own layout. */
  className?: string
  /** Break the refusal onto a line of its own under the label. */
  messageOnOwnLine?: boolean
}) {
  const message = error ? errorMessage(error) : null

  // Content-sized where a caller places it with `justify-self-start` in a grid
  // of its own, which makes the `justify-between` below inert and sits a
  // refusal beside its label rather than at the column's right edge.
  // Deliberate: the password row shares its line with the recovery link, so
  // stretching this to reach that link only parts the refusal from the label it
  // belongs to. That caller spans both columns and puts the refusal on its own
  // line (`messageOnOwnLine`), because beside the label it has too little width
  // at 320px: it wraps to three lines and touches the recovery link.
  return (
    <div
      className={`flex min-h-5 flex-wrap items-center justify-between gap-x-3 ${className}`}
    >
      <span className="flex shrink-0 items-center">
        {/* `text-foreground` holds the label at its resting ink while the field
            is invalid: HeroUI turns any `.label` under `[data-invalid]` red, and
            a red label beside a red message says the same thing twice. */}
        <Label className="text-foreground">{label}</Label>
        {/* HeroUI draws the asterisk from `[data-required] > .label`, a
            direct-child selector this row's wrapper breaks, so the marker is
            explicit. `isRequired` stays on the TextField, which is what carries
            `aria-required` to the input. */}
        <span
          aria-hidden="true"
          className="ms-0.5 text-sm font-medium text-danger"
        >
          *
        </span>
      </span>
      {message ? (
        <span
          id={errorId}
          role="alert"
          className={
            messageOnOwnLine
              ? "flex min-w-0 basis-full items-center gap-1 text-caption text-danger"
              : "flex min-w-0 items-center gap-1 text-caption text-danger"
          }
        >
          <AlertIcon />
          <span title={message}>{message}</span>
        </span>
      ) : null}
    </div>
  )
}

/**
 * The sign-in screen, rendering whichever credential this deployment accepts.
 *
 * A gateway takes the master key until an operator claims it by
 * setting a password (mozilla-ai/otari-ai#1716), and takes a password from
 * whichever identity holds one, whenever one does. The gateway publishes both
 * facts in the bootstrap's `sign_in_methods`, so the form is chosen from that
 * rather than from a refusal: presenting the master-key box to a claimed
 * deployment would ask for the one credential its sign-in endpoint no longer
 * takes.
 *
 * The two are not alternatives to each other, which is what otari-ai#2100 was
 * about. A deployment publishes both whenever a member holds a password on one
 * its operator never claimed, and this screen used to show the master-key box
 * alone, so the member whose password would have worked had no form to put it
 * in. With both published the password form is what renders, and the
 * master-key box is one press away under the rule below it: somebody holding a
 * key knows they hold one, and everybody else would be reading a box about a
 * credential they have never seen.
 *
 * Below the form sit the ways in that are not a credential: claiming a rostered
 * identity, recovering a forgotten password, and asking for a fresh
 * verification link (otari#650, the pages in `publicAuthPaths.ts`). All three
 * start by sending a message, so all three are hidden on a deployment whose
 * bootstrap reports no mail rather than offered and then refused
 * with a 503, the way otari#648 already settled it for the invitation form.
 * The two recovery links need one thing more: `password` in that same list,
 * which is the gateway saying some identity holds one. Nothing has a reset link
 * to reset before then, and an operator who has not claimed the deployment
 * recovers through the master key against `PUT /v1/auth/password` instead (see
 * docs/sign-in.md) rather than through a mailed link.
 *
 * A passkey signs in as a row above the typed credential rather than instead
 * of it (otari#652), offered only when the gateway publishes `passkey` *and*
 * this browser can run the ceremony. OAuth rows sit with it (otari#651), one per provider in
 * the bootstrap's `oauth_providers`, which lists only the providers an operator
 * configured: a provider nobody set up is absent rather than rendered disabled,
 * and a deployment that configured none carries no OAuth affordance at all.
 *
 * A company-connection row sits last, offered where the bootstrap's
 * `organization_oidc_enabled` says this deployment serves organization SSO. Which
 * organization an address belongs to is resolved per address rather than
 * published, so that flag answers only whether the feature is served at all.
 *
 * Refusals render on the field label, and empty fields remain submittable so
 * validation can explain what to enter.
 */
export function Login() {
  const { login, isSigningOut } = useAuth()
  const { recordEvent } = useTelemetry()
  const {
    sign_in_methods,
    mail,
    maintenance_mode,
    oauth_providers,
    open_signup,
    organization_oidc_enabled,
    terms_url,
  } = useDeployment()
  const canSendMail = mailDelivers(mail)
  const offersPasswordForm = sign_in_methods.includes("password")
  const offersMasterKeyForm = sign_in_methods.includes("master_key")
  // Both are published whenever a member holds a password on a deployment its
  // operator never claimed, so which box is on screen is a choice rather than a
  // reading of the bootstrap. The password form is the default wherever it is
  // offered, because a deployment has one master key and as many passwords as
  // it has people.
  const [typedCredential, setTypedCredential] = useState<
    "password" | "masterKey"
  >(offersPasswordForm ? "password" : "masterKey")
  const usesPassword = typedCredential === "password"
  const offersCredentialSwitch = offersPasswordForm && offersMasterKeyForm
  // An empty list is the gateway saying it cannot mint a session at all right
  // now. Two ways to get there: `/bootstrap` answers [] when it cannot reach
  // its database, and `normalizeBootstrap` fills the same [] in for a gateway
  // too old to publish the field (otari#806). Falling through to a credential
  // form would offer the operator a box whose only possible outcome is a
  // refusal, and on a claimed deployment it would be the *master-key* box,
  // whose refusal reads as "wrong key".
  const signInUnavailable = sign_in_methods.length === 0
  // Every flow below the form begins with an email, so none of them can work
  // on a gateway that cannot send one. The two recovery links need one thing
  // more: an identity that already holds a password, which is exactly what
  // `password` (rather than `master_key`) reports. Nothing has a reset link to
  // reset or a verification to redo before then, and a claimed-but-unverified
  // signup already flips the deployment to `password`, so this is not the
  // caller who needs a resend being left without one.
  const offersSignup = canSendMail
  // Off the bootstrap rather than off `usesPassword`, which now says which box
  // is showing: whether a password can be reset is a fact about the deployment,
  // and it does not stop being true while somebody is looking at the master-key
  // box.
  const offersRecovery = canSendMail && offersPasswordForm
  // Two independent conditions, and both have to hold. The gateway publishes
  // `passkey` only while some credential could actually answer, and a browser
  // that cannot run the ceremony would turn the button into a dead end.
  const offersPasskey =
    sign_in_methods.includes("passkey") && supportsPasskeys()
  // Narrowed rather than rendered straight from the bootstrap: the gateway's
  // provider vocabulary is open (an overlay may bind an adapter for a
  // connection this build never named), and a provider with no label here would
  // become a button with no name.
  const oauthProviders = renderableOAuthProviders(oauth_providers)

  const [masterKey, setMasterKey] = useState("")
  const [isKeyVisible, setIsKeyVisible] = useState(false)
  // Handed over by the accept-invitation page after it set a first password.
  const [prefilledEmail] = useState(readSignInAddress)
  // Why a link landed here instead of where it pointed (the setup page).
  const [notice] = useState(readSignInNotice)
  // Why a page sent the visitor here (an invitation), said as the description.
  const reason = useSignInReason()
  // The route this screen was opened at, read once. It is also the destination
  // after a sign-in: `login()` only flips the session, and `DeploymentRoot`
  // then renders whatever page the URL names, which is how an approval link
  // survives signing in without a redirect of its own.
  const [route] = useState(currentRoute)
  const approval = approvalInRoute(route)
  const approvalAppName = useApprovalAppName(route)
  // A link to Import from OpenRouter says what signing in is for.
  const isImportLink = routePath(route) === IMPORT_PATH
  useEffect(() => {
    forgetSignInAddress()
    forgetSignInNotice()
    forgetSignInReason()
    // A sign-in is starting. Where it lands is this screen's own URL, so any
    // page a sign-up remembered is either already in the address bar (the
    // approval this screen is showing) or belongs to a visit that is over.
    forgetReturnTo()
  }, [])
  const [email, setEmail] = useState(prefilledEmail)
  const [password, setPassword] = useState("")
  const [error, setError] = useState<unknown>(null)
  const [errorField, setErrorField] = useState<CredentialField>()
  const [isSubmitting, setIsSubmitting] = useState(false)
  // Separate from `isSubmitting` because the two say different things while
  // they are true: the form's button reads "Signing in…", and this one has to
  // say the browser is waiting on an authenticator, which is a wait the person
  // has to act on rather than one they watch.
  const [isPasskeyPending, setIsPasskeyPending] = useState(false)
  // Which provider button was pressed, so only that one reads "Redirecting…".
  // The navigation that follows leaves this page, so this is never cleared on
  // success; it clears on the refusal path, where the person stays here.
  const [pendingProvider, setPendingProvider] = useState<string>()
  // The typed credential is folded behind a row while another way in is offered
  // above it, and open straight away when it is the only one or an address was
  // handed over. Opened by the visitor, it takes focus. Open on arrival, it
  // takes focus only under a fine pointer: on a touch screen focus raises the
  // soft keyboard over the page before anyone asked to type.
  const [isFormOpen, setIsFormOpen] = useState(
    () =>
      (oauthProviders.length === 0 && !offersPasskey) || prefilledEmail !== "",
  )
  const [didOpenForm, setDidOpenForm] = useState(false)
  const [focusesOnArrival] = useState(() => isFormOpen && hasFinePointer())
  // A refusal from a provider or a passkey, which belongs under the rows it came
  // from and not under the typed credential's own fields.
  const [methodError, setMethodError] = useState<unknown>(null)

  // The unverified refusal tells the reader to request a new verification
  // email, so the request is offered beside it rather than left as a sentence
  // with nothing to press. Gated on mail alone, not `offersRecovery`: the
  // resend page only sends a message, and the refusal itself has already
  // proven a password exists.
  const offersResendVerification =
    canSendMail && error instanceof EmailUnverifiedRefusal

  // The recovery and resend pages each ask for the address again, so the one
  // typed here goes with the visitor.
  const handOverAddress = () => {
    if (email.trim() !== "") rememberSignInAddress(email.trim())
  }

  const isCredentialRefusal = error instanceof CredentialRefusal

  const clearError = () => {
    if (error) {
      setError(null)
      setErrorField(undefined)
    }
  }

  const fail = (field: CredentialField, message: string) => {
    setErrorField(field)
    setError(new Error(message))
  }

  /**
   * A refusal this form made itself, before any request went out.
   *
   * Recorded separately from a refusal the gateway made, because they are
   * different steps of the same funnel: this one is a form that could not be
   * sent, and `LOGIN_FAILED` is a credential the gateway would not take. The
   * reason is a code from a fixed set, never the box's contents.
   */
  const failValidation = (
    field: CredentialField,
    message: string,
    reason: string,
  ) => {
    recordEvent(TELEMETRY_EVENTS.FORM_VALIDATION_FAILED, {
      form_name: "login",
      errors: [reason],
    })
    fail(field, message)
  }

  /**
   * Which credential an attempt actually presented, read off the credential
   * itself rather than off what the deployment offers.
   *
   * `sign_in_methods.includes("password")` answers the same question only while
   * that list has exactly two values. #652 adds `passkey`, and on a deployment
   * publishing `["password", "passkey"]` a passkey sign-in would report itself
   * as a password one with nothing failing. The platform's own vocabulary for
   * this property, minus the OAuth values whose buttons are still #651's.
   */
  const authenticationMethod = (credential: SignInCredential) =>
    "masterKey" in credential ? "master_key" : "password"

  // The third value the other two are drawn from `SignInCredential` for. A
  // passkey sign-in carries no credential object to derive it from: the whole
  // point is that nothing is typed, so the method is named rather than read.
  const PASSKEY_METHOD = "passkey"

  /**
   * The credential, or `null` with the missing box already named. Emptiness is
   * checked here rather than by disabling the button: a disabled primary button
   * is white on the brand tint at 1.95:1, and an empty form is this screen's
   * resting state, so that unreadable pairing was the first thing an operator
   * saw on every visit. Submitting says which box to fill instead.
   */
  const readCredential = (): SignInCredential | null => {
    if (usesPassword) {
      if (!email.trim()) {
        failValidation("email", "Enter your email.", "email_required")
        return null
      }
      if (!EMAIL_PATTERN.test(email.trim())) {
        failValidation(
          "email",
          "Enter a valid email address.",
          "email_invalid_format",
        )
        return null
      }
      if (!password) {
        failValidation("password", "Enter your password.", "password_required")
        return null
      }
      return { email: email.trim(), password }
    }
    if (!masterKey.trim()) {
      failValidation(
        "masterKey",
        "Enter your master key.",
        "master_key_required",
      )
      return null
    }
    return { masterKey: masterKey.trim() }
  }

  const submit = async () => {
    // isSigningOut blocks a new sign-in until a prior sign-out's server-side
    // revocation has finished (or timed out): otherwise its expiring cookie
    // could land after this one mints a fresh session and clobber it (#557).
    //
    // isPasskeyPending is the same hazard from the other direction. A ceremony
    // in flight has the system sheet open over this page, but the form is still
    // live behind it and Enter still submits, so without this a passkey and a
    // password sign-in race and whichever cookie lands second wins.
    // `pendingProvider` blocks this for the same reason `isPasskeyPending`
    // does, and it matters more: an OAuth attempt ends in a navigation away
    // from this page, so a credential submitted while one is in flight can
    // mint a session that the provider's callback then replaces with a
    // session for whichever identity that account resolves to.
    if (isSubmitting || isSigningOut || isPasskeyPending || pendingProvider) {
      return
    }
    setMethodError(null)
    setError(null)
    setErrorField(undefined)
    const credential = readCredential()
    if (!credential) {
      return
    }
    setIsSubmitting(true)
    try {
      const result = await createSession(credential)
      if (result.isOk) {
        recordEvent(TELEMETRY_EVENTS.LOGIN_SUCCESS, {
          authentication_method: authenticationMethod(credential),
        })
        login()
      } else {
        // The status, not a bucket of our own: a 401 is a wrong credential and
        // a 403 is a master key presented to a deployment that has retired it,
        // a distinction this screen already calls load-bearing, and collapsing
        // the two would throw it away in the one place it is measurable.
        recordEvent(TELEMETRY_EVENTS.LOGIN_FAILED, {
          authentication_method: authenticationMethod(credential),
          error_code: analyticsStatusCode(result.status),
        })
        // The gateway's own wording, not a guess: it distinguishes a wrong
        // credential from a master key presented to a deployment that has
        // retired it as a sign-in, and only it knows which happened. It is
        // about the credential rather than one box, so it lands on the last row
        // above the button, where the operator's eye already is.
        //
        // A password 403 is the one refusal with a remedy other than retyping:
        // on that path the gateway sends it only for an unverified address, so
        // it is marked here and the form answers it with the resend link the
        // wording asks for.
        const message =
          result.message ??
          (usesPassword
            ? "Incorrect email or password."
            : "Invalid master key.")
        setErrorField(usesPassword ? "password" : "masterKey")
        setError(
          usesPassword && result.status === 403
            ? new EmailUnverifiedRefusal(message)
            : usesPassword && result.status === 401
              ? new CredentialRefusal(message)
              : new Error(message),
        )
      }
    } catch (caught) {
      // The gateway's message is not recorded, only its status: a refusal's
      // wording is the one part of it that can carry something the operator
      // typed.
      recordEvent(TELEMETRY_EVENTS.LOGIN_FAILED, {
        authentication_method: authenticationMethod(credential),
        error_code: analyticsErrorCode(caught),
        status: caught instanceof ApiError ? caught.status : undefined,
      })
      setErrorField(usesPassword ? "password" : "masterKey")
      setError(caught)
    } finally {
      setIsSubmitting(false)
    }
  }

  /**
   * Sign in with a passkey: options, the browser ceremony, then the assertion.
   *
   * A dismissed prompt clears back to the resting state and says nothing. It is
   * not a refused credential, and the person who pressed Escape does not need
   * the screen to tell them what they just did.
   *
   * A refusal lands on the credential row above the button, where the form's
   * own refusals land, for the same reason: it is about the credential rather
   * than about one box.
   */
  const submitPasskey = async () => {
    if (isSubmitting || isSigningOut || isPasskeyPending || pendingProvider) {
      return
    }
    setError(null)
    setErrorField(undefined)
    setMethodError(null)
    setIsPasskeyPending(true)
    try {
      const result = await signInWithPasskey()
      if (result.isOk) {
        recordEvent(TELEMETRY_EVENTS.LOGIN_SUCCESS, {
          authentication_method: PASSKEY_METHOD,
        })
        login()
      } else {
        recordEvent(TELEMETRY_EVENTS.LOGIN_FAILED, {
          authentication_method: PASSKEY_METHOD,
          error_code: analyticsStatusCode(result.status),
        })
        setMethodError(
          new Error(result.message ?? "That passkey did not sign you in."),
        )
      }
    } catch (caught) {
      // A dismissed prompt is recorded as its own outcome rather than as a
      // failure or not at all: it is the most common way this button ends, and
      // counting it as a failure would make the passkey path look broken while
      // dropping it would hide how often people back out of the sheet.
      if (caught instanceof PasskeyCancelledError) {
        recordEvent(TELEMETRY_EVENTS.LOGIN_FAILED, {
          authentication_method: PASSKEY_METHOD,
          error_code: "passkey_cancelled",
        })
        return
      }
      recordEvent(TELEMETRY_EVENTS.LOGIN_FAILED, {
        authentication_method: PASSKEY_METHOD,
        error_code: analyticsErrorCode(caught),
        status: caught instanceof ApiError ? caught.status : undefined,
      })
      setMethodError(caught)
    } finally {
      setIsPasskeyPending(false)
    }
  }

  /**
   * Start an OAuth sign-in: ask the gateway for a consent URL, then leave.
   *
   * The `state` the gateway mints is stored before the navigation and compared
   * on the way back, in `OAuthCallbackPage`. That is the CSRF check, and it
   * happens in the browser because this deployment keeps nothing between the
   * two requests; see `src/gateway/services/oauth_service.py`.
   *
   * `window.location.assign` rather than a router navigation, because the
   * destination is the provider's own origin: this really is leaving the app.
   * No success telemetry is recorded here. Nothing has succeeded yet, and the
   * callback page records the outcome once there is one.
   */
  const submitOAuth = async (provider: string) => {
    if (isSubmitting || isSigningOut || isPasskeyPending || pendingProvider) {
      return
    }
    setError(null)
    setErrorField(undefined)
    setMethodError(null)
    setPendingProvider(provider)
    try {
      const started = await startOAuthSignIn(provider)
      if (!started.isOk) {
        recordEvent(TELEMETRY_EVENTS.LOGIN_FAILED, {
          authentication_method: provider,
          error_code: analyticsStatusCode(started.status),
        })
        setMethodError(
          new Error(
            started.message ??
              `${oauthProviderLabel(provider)} sign-in is not available on this gateway.`,
          ),
        )
        setPendingProvider(undefined)
        return
      }
      // The sign-in screen renders in place of whatever page was asked for,
      // so this route is the link the person followed.
      rememberOAuthState(started.state, {
        returnRoute: currentRoute(),
        termsAccepted: terms_url !== null,
      })
      window.location.assign(started.authorizationUrl)
    } catch (caught) {
      recordEvent(TELEMETRY_EVENTS.LOGIN_FAILED, {
        authentication_method: provider,
        error_code: analyticsErrorCode(caught),
        status: caught instanceof ApiError ? caught.status : undefined,
      })
      setMethodError(caught)
      setPendingProvider(undefined)
    }
  }

  if (signInUnavailable) {
    return (
      <LoginPageShell>
        <div className={CARD}>
          <h1 className={HEADING}>Otari sign-in is unavailable</h1>
          {/* Two causes, because reloading only answers one of them. An empty
              `sign_in_methods` is what the gateway sends when it cannot reach
              its database, and also what `normalizeBootstrap` fills in for a
              gateway too old to publish the field at all (otari#806). Naming
              only the first sends an operator to restart a database that was
              never the problem. */}
          <p className="text-sm text-muted">
            This gateway published no sign-in method. That usually means it
            cannot reach its database, and it says which credentials it accepts
            once it recovers, so reloading is worth a try. It can also mean the
            gateway is older than the dashboard it is serving, and reloading
            will not settle that: the two have to be brought back into step.
          </p>
          <p className="text-sm text-muted">
            The management API is unaffected by this screen and still accepts
            the master key.
          </p>
        </div>
      </LoginPageShell>
    )
  }

  // An operator has frozen sign-ins to redeploy this gateway. Rendering the
  // form instead would offer a credential whose only outcome is a 503, and one
  // whose refusal reads as "wrong key" to anyone who does not already know a
  // freeze is on. Read from the bootstrap, so this is what the page shows on a
  // fresh load; a tab that was already open when the freeze started still has
  // the form, and submitting it renders the gateway's own 503 wording on the
  // label row, the same way every other refusal arrives.
  //
  // Checked after `signInUnavailable` because the two cannot both be true: the
  // database failure that empties `sign_in_methods` is also what makes the
  // bootstrap report no freeze, and "cannot reach its database" is the more
  // actionable of the two if they ever did collide.
  if (maintenance_mode) {
    return (
      <LoginPageShell>
        <div className={CARD}>
          <h1 className={HEADING}>Otari is under maintenance</h1>
          <p className="text-sm text-muted">
            This gateway is not starting new dashboard sessions while it is
            being updated. It should be back shortly, so reload this page to try
            again.
          </p>
          <p className="text-sm text-muted">
            The API is unaffected by this screen and still serves requests, and
            the management API still accepts the master key.
          </p>
        </div>
      </LoginPageShell>
    )
  }

  return (
    <LoginPageShell
      isBusy={
        isSubmitting ||
        isSigningOut ||
        isPasskeyPending ||
        pendingProvider !== undefined
      }
    >
      <div className={CARD}>
        <div className="flex flex-col gap-1.5 text-center">
          <h1 className={HEADING}>Sign in to Otari</h1>
          <p className="text-sm text-pretty text-muted">
            {approval
              ? approvalSignInReason(approvalAppName)
              : (reason ??
                (isImportLink
                  ? IMPORT_SIGN_IN_REASON
                  : usesPassword
                    ? "One account for every model."
                    : "Sign in with your master key to browse models, set pricing, and manage settings."))}
          </p>
        </div>

        {notice ? (
          <p role="status" className="text-center text-sm text-pretty">
            {notice}
          </p>
        ) : null}

        <div className="flex flex-col">
          {oauthProviders.length > 0 ? (
            <AuthProviderRows
              providers={oauthProviders}
              layout="stacked"
              verb="Sign in"
              pendingProvider={pendingProvider}
              isDisabled={isSubmitting || isSigningOut || isPasskeyPending}
              onSelect={(provider: OAuthProvider) => void submitOAuth(provider)}
            />
          ) : null}
          {offersPasskey ? (
            <div className={oauthProviders.length > 0 ? "pt-3" : undefined}>
              <AuthMethodRow
                icon={FiKey}
                isDisabled={
                  isSubmitting || isSigningOut || pendingProvider !== undefined
                }
                onPress={() => void submitPasskey()}
              >
                {isPasskeyPending
                  ? "Waiting for your passkey…"
                  : "Sign in with a passkey"}
              </AuthMethodRow>
            </div>
          ) : null}
          {methodError ? (
            <div className="pt-3">
              <ErrorBanner error={methodError} />
            </div>
          ) : null}
          {oauthProviders.length > 0 || offersPasskey ? (
            <AuthOrRule className="pt-4 pb-3" />
          ) : null}
          {isFormOpen ? (
            <form
              className={`flex flex-col ${usesPassword ? "gap-4" : "gap-3"}`}
              noValidate
              onSubmit={(event) => {
                event.preventDefault()
                void submit()
              }}
            >
              {usesPassword ? (
                <>
                  <TextField
                    value={email}
                    onChange={(next) => {
                      setEmail(next)
                      clearError()
                    }}
                    type="email"
                    isRequired
                    validationBehavior={VALIDATION}
                    isInvalid={errorField === "email"}
                    className="flex flex-col gap-2"
                  >
                    <LabelRow
                      label="Email"
                      error={errorField === "email" ? error : null}
                      errorId={ERROR_IDS.email}
                    />
                    {/* 16px, not the 14px HeroUI drops to from `sm:` up: under
                        16px iOS Safari zooms the page on focus. */}
                    <Input
                      placeholder="you@example.com"
                      autoFocus={
                        didOpenForm ||
                        (focusesOnArrival && prefilledEmail === "")
                      }
                      autoComplete="username"
                      aria-describedby={
                        errorField === "email" ? ERROR_IDS.email : undefined
                      }
                      className="h-10 text-base"
                    />
                  </TextField>
                  <TextField
                    value={password}
                    onChange={(next) => {
                      setPassword(next)
                      clearError()
                    }}
                    type="password"
                    isRequired
                    validationBehavior={VALIDATION}
                    isInvalid={errorField === "password"}
                    // A grid so the recovery link can share the label's line
                    // while following the input in the DOM: the tab order then
                    // goes from the address to the password, not to the link.
                    className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-2 gap-y-2"
                  >
                    <LabelRow
                      label="Password"
                      error={errorField === "password" ? error : null}
                      errorId={ERROR_IDS.password}
                      className="col-span-2 col-start-1 row-start-1 justify-self-start"
                      messageOnOwnLine
                    />
                    <Input
                      autoFocus={focusesOnArrival && prefilledEmail !== ""}
                      autoComplete="current-password"
                      aria-describedby={
                        errorField === "password"
                          ? [
                              ERROR_IDS.password,
                              isCredentialRefusal
                                ? LOGIN_REFUSAL_HINT_ID
                                : undefined,
                            ]
                              .filter(Boolean)
                              .join(" ")
                          : undefined
                      }
                      className="col-span-2 h-10 text-base"
                    />
                    {offersRecovery ? (
                      <div className="col-start-2 row-start-1 flex self-start">
                        <PublicAuthLink
                          isInline
                          to="/recover-password"
                          onPress={handOverAddress}
                        >
                          Forgot your password?
                        </PublicAuthLink>
                      </div>
                    ) : null}
                    <LoginRefusalHint
                      email={email.trim()}
                      refused={isCredentialRefusal}
                    />
                  </TextField>
                  {offersResendVerification ? (
                    <PublicAuthLink
                      to="/resend-verification"
                      onPress={handOverAddress}
                    >
                      Send a new verification link
                    </PublicAuthLink>
                  ) : null}
                </>
              ) : (
                <>
                  <TextField
                    value={masterKey}
                    onChange={(next) => {
                      setMasterKey(next)
                      clearError()
                    }}
                    type={isKeyVisible ? "text" : "password"}
                    isRequired
                    validationBehavior={VALIDATION}
                    isInvalid={errorField === "masterKey"}
                    className="flex flex-col gap-2"
                  >
                    <LabelRow
                      label="Master key"
                      error={errorField === "masterKey" ? error : null}
                      errorId={ERROR_IDS.masterKey}
                    />
                    <div className="relative">
                      <Input
                        placeholder="otari-mk-…"
                        autoFocus={didOpenForm || focusesOnArrival}
                        autoComplete="off"
                        aria-describedby={
                          errorField === "masterKey"
                            ? ERROR_IDS.masterKey
                            : undefined
                        }
                        fullWidth
                        className="h-10 pr-14 font-mono text-base"
                      />
                      {/* Center on the field even when the mobile touch target grows. */}
                      <Button
                        type="button"
                        variant="ghost"
                        isIconOnly
                        size="sm"
                        aria-label={
                          isKeyVisible ? "Hide master key" : "Show master key"
                        }
                        onPress={() => setIsKeyVisible((shown) => !shown)}
                        className="absolute top-1/2 right-1 h-9 w-9 -translate-y-1/2 text-muted before:absolute before:-inset-1"
                      >
                        <EyeIcon isCrossedOut={isKeyVisible} />
                      </Button>
                    </div>
                  </TextField>
                  <details className="group">
                    <summary className="flex min-h-11 cursor-pointer list-none items-center gap-2 text-sm font-medium text-link hover:text-link-hover [&::-webkit-details-marker]:hidden">
                      <DisclosureCaret />
                      First run? Where to find your key
                    </summary>
                    {/* The 12px tail is what keeps the gap to the button reading
                        24px once this is open, since the 12px it sits at closed
                        is the summary row's invisible padding doing that job. */}
                    <p className="pb-3 text-caption">
                      No <code className={CODE_CHIP}>OTARI_MASTER_KEY</code>{" "}
                      set? Otari printed one to the server logs on startup. Find
                      it with{" "}
                      <code className={CODE_CHIP}>
                        docker logs &lt;container&gt;
                      </code>
                      .
                    </p>
                  </details>
                </>
              )}
              {/* Disabled only while a prior sign-out is still revoking (#557),
                  or while another credential is already mid-flight. Never for an
                  empty box: see readCredential. */}
              <Button
                type="submit"
                variant="primary"
                fullWidth
                isDisabled={
                  isSubmitting ||
                  isSigningOut ||
                  isPasskeyPending ||
                  pendingProvider !== undefined
                }
                className="h-11"
              >
                {isSigningOut
                  ? "Finishing sign-out…"
                  : isSubmitting
                    ? "Signing in…"
                    : "Sign in"}
              </Button>
              {offersCredentialSwitch ? (
                <Button
                  type="button"
                  variant="ghost"
                  fullWidth
                  isDisabled={
                    isSubmitting ||
                    isSigningOut ||
                    isPasskeyPending ||
                    pendingProvider !== undefined
                  }
                  onPress={() => {
                    setTypedCredential(usesPassword ? "masterKey" : "password")
                    setEmail("")
                    setPassword("")
                    setMasterKey("")
                    setError(null)
                    setErrorField(undefined)
                  }}
                  className="h-11"
                >
                  {usesPassword
                    ? "Use your master key"
                    : "Use your email and password"}
                </Button>
              ) : null}
            </form>
          ) : (
            <AuthMethodRow
              icon={usesPassword ? FiMail : FiKey}
              isDisabled={
                isSubmitting ||
                isSigningOut ||
                isPasskeyPending ||
                pendingProvider !== undefined
              }
              onPress={() => {
                setDidOpenForm(true)
                setIsFormOpen(true)
              }}
            >
              {usesPassword ? "Sign in with email" : "Sign in with master key"}
            </AuthMethodRow>
          )}
          {organization_oidc_enabled && (
            <div className="pt-3">
              <SsoEntry
                termsAccepted={terms_url !== null}
                isDisabled={
                  isSubmitting ||
                  isSigningOut ||
                  isPasskeyPending ||
                  pendingProvider !== undefined
                }
              />
            </div>
          )}
          {terms_url !== null &&
          (oauthProviders.length > 0 || organization_oidc_enabled) ? (
            <div className="pt-4">
              <TermsNotice termsUrl={terms_url} action="continuing" />
            </div>
          ) : null}
        </div>
        <div className="otari-auth-actions flex flex-wrap items-center justify-between gap-x-4 border-t border-border pt-2">
          {offersSignup ? (
            <PublicAuthLink
              to={
                approval
                  ? `/signup?returnTo=${encodeURIComponent(route)}`
                  : "/signup"
              }
            >
              {open_signup ? "Create an account" : "Set your password"}
            </PublicAuthLink>
          ) : null}
          <AuthHelp
            offersRecovery={offersRecovery}
            credential={usesPassword ? "password" : "master-key"}
          />
        </div>
      </div>
    </LoginPageShell>
  )
}
