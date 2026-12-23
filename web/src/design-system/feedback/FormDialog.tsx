import { Modal, Spinner } from "@heroui/react"
import {
  type ReactNode,
  type RefObject,
  useEffect,
  useId,
  useRef,
  useState,
} from "react"
import { createPortal } from "react-dom"
import { FiX } from "react-icons/fi"

import { Button } from "../actions/Button"
import { ErrorBanner } from "./ErrorBanner"
import { useDirtyGuard } from "./useDirtyGuard"

/**
 * Moves focus to `target` when it unmounts, if nothing else took it.
 *
 * Rendered inside the overlay subtree, so its cleanup runs when the frame is
 * actually gone rather than when it was asked to close: react-aria keeps that
 * subtree mounted through the exit animation, and the dialog holds focus for
 * every one of those ~100ms.
 */
export function RestoreFocus({
  target,
}: {
  target: RefObject<HTMLElement | null>
}) {
  useEffect(
    () => () => {
      // A frame, because the overlay's own `FocusScope` restores on its way out
      // too; this has to read what focus settled on, not what it was mid-teardown.
      requestAnimationFrame(() => {
        if (document.activeElement === document.body) target.current?.focus()
      })
    },
    [target],
  )
  return null
}

/** `sm` 440px, `md` 520px (the default), `lg` 640px, `xl` 896px for a document. */
export type FormDialogSize = "sm" | "md" | "lg" | "xl"

export interface FormDialogProps {
  isOpen: boolean
  onOpenChange: (isOpen: boolean) => void
  /** Names the object being made, not the action: "New key", not "Create key". */
  title: string
  /** One line under the title. The consequence, not a restatement of the title. */
  description?: ReactNode
  size?: FormDialogSize
  /**
   * The submit button's label, and the trigger's, word for word: the control
   * that opened this dialog and the one that completes it say the same thing.
   */
  submitLabel: string
  onSubmit: () => void
  isPending: boolean
  /**
   * Work started from the body (not the submit) whose answer the dialog has to
   * stay open for. Every way to close it is refused, Discard included, and so
   * is the submit, which can close it too.
   */
  isCloseBlocked?: boolean
  /** The caught value. Rendered by `ErrorBanner` at the top of the body. */
  error?: unknown
  /**
   * Whether the form holds work that closing would lose. Arms the footer guard,
   * so Escape and a click outside ask before discarding.
   */
  isDirty?: boolean
  /**
   * Whether Escape, a backdrop click and the close control can dismiss it.
   *
   * On by default, and `isDirty` is the answer for a form holding unsaved
   * input: the guard asks rather than refusing. The one case for turning it off
   * is content that cannot be recovered once the frame closes, which is a
   * different thing from unsaved: a key's plaintext secret is shown once and is
   * gone forever, so the acknowledgement is the only way out.
   */
  isDismissable?: boolean
  /** For a result screen: the footer's one action acknowledges, so no Cancel. */
  hideCancel?: boolean
  /**
   * For a form with nothing to choose from yet: Cancel is the only way out, and
   * a Save that could only save an empty draft is not offered at all.
   */
  hideSubmit?: boolean
  /**
   * Where focus goes if the frame's own restore has nowhere to land.
   *
   * react-aria returns focus to the control that opened the dialog, which is
   * enough until that control is the thing the dialog removed: a page whose
   * empty state disappears after the first create has no trigger left to
   * restore to, and focus falls to `<body>`, where the next Tab starts at the
   * top of the document. Pass the control that survives (a page heading's
   * action). Checked when the frame actually goes away rather than on a timer:
   * the overlay subtree lives through its ~100ms exit, so a `requestAnimationFrame`
   * at close time finds the dialog still holding focus and does nothing.
   */
  returnFocusRef?: RefObject<HTMLElement | null>
  /**
   * Whether the form is not yet in a state that can be submitted.
   *
   * The submit is shown disabled rather than allowed to fail: a press that does
   * nothing teaches nothing, and the reason belongs beside the control that is
   * missing. Reserve it for what the browser cannot check itself; `required` on
   * a field is better than a boolean here, because it also says which field.
   */
  isSubmitDisabled?: boolean
  /** The footer's left slot: a "Create another" `Checkbox`, or a caption. */
  footerStart?: ReactNode
  /**
   * A sentence pinned above the footer's buttons, outside the scrolling body:
   * what submitting will do, kept in view however long the form grows. One or
   * two lines; anything longer belongs in the body.
   */
  footerNotice?: ReactNode
  /** A `TabRow` under the header. `lg` only, where a form has two shapes. */
  tabs?: ReactNode
  /**
   * `Field`, `SecretField`, `Select`, `Checkbox`. A field reserves its message
   * line by default, so an error replaces that line instead of moving the
   * footer; one with nothing to say under it takes `shouldReserveMessage={false}`.
   */
  children: ReactNode
}

/**
 * The surface every create and edit form opens in.
 *
 * `ConfirmDialog` is the sibling for a destructive "are you sure", and the
 * difference is not decorative: that one is an `AlertDialog`, which interrupts
 * to ask one question, and a form is not an alert. This is a `Modal`.
 *
 * Controlled only, like every dialog here: it opens from a trigger elsewhere on
 * the page (a heading row's Create, an empty state's CTA) and mounts its body
 * only while open, so one row's draft cannot survive into the next row's.
 */
export function FormDialog({
  isOpen,
  onOpenChange,
  title,
  description,
  size = "md",
  submitLabel,
  onSubmit,
  isPending,
  isCloseBlocked = false,
  error,
  isDirty = false,
  isDismissable = true,
  hideCancel = false,
  hideSubmit = false,
  returnFocusRef,
  isSubmitDisabled = false,
  footerStart,
  footerNotice,
  tabs,
  children,
}: FormDialogProps) {
  const descriptionId = useId()
  const { isGuarding, requestClose, keepEditing, discard } = useDirtyGuard({
    isOpen,
    onOpenChange,
    isDirty,
    isPending,
    isCloseBlocked,
    isDismissable,
  })
  const isHeld = isPending || isCloseBlocked
  // Whether the body has been scrolled away from its top, which is what puts a
  // rule between the pinned header and the content passing under it. The footer
  // keeps its rule in every state, so only this end of the body is conditional.
  const [isScrolled, setIsScrolled] = useState(false)
  const bodyRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!isOpen) setIsScrolled(false)
  }, [isOpen])
  // A failed submit mounts `ErrorBanner` at the top of the body, which in a
  // scrolled `lg` body is above the fold: `role="alert"` reaches a screen
  // reader, and a sighted operator watches the submit finish and sees nothing
  // change. So the body goes back to the top, where the banner is.
  useEffect(() => {
    if (error === undefined || error === null) return
    if (bodyRef.current) bodyRef.current.scrollTop = 0
    setIsScrolled(false)
  }, [error])

  return (
    <Modal
      isOpen={isOpen}
      onOpenChange={(next) => {
        if (next) {
          onOpenChange(true)
          return
        }
        requestClose()
      }}
    >
      {/* HeroUI renders a press responder for the trigger slot and warns when
          nothing fills it. These dialogs are driven from state, so the slot is
          filled and hidden rather than absent; `WorkspaceSwitcher` does the
          same. In the body, so a closed dialog leaves nothing between two parts of a
          page (design/lines.md). `aria-hidden` as well as the class, because the label rule puts
          the same string on the real trigger and on the submit, and a third
          copy of it in the accessibility tree makes all three ambiguous to a
          screen reader and to a test. `display: none` would do it in a browser;
          this also does it in jsdom, which loads no stylesheet. */}
      {createPortal(
        <Modal.Trigger aria-hidden className="hidden">
          {submitLabel}
        </Modal.Trigger>,
        document.body,
      )}
      {/* No `bg-backdrop/50`: an unlayered globals.css rule dims
          `.modal__backdrop--opaque` and outranks the utility. */}
      <Modal.Backdrop isDismissable={isDismissable && !isHeld}>
        <Modal.Container
          placement="top"
          // 120px from the top on a desktop viewport: a dialog optically
          // centered sits high, and a form that grows as fields appear should
          // grow downward rather than creep up the screen. The same 120px below,
          // because the gap is symmetric by design and the height cap the body
          // scrolls at is the viewport minus both. Below `sm` the container is
          // the sheet's own frame and takes no padding.
          className="otari-form-dialog__container p-0 sm:px-4 sm:pt-[7.5rem] sm:pb-[7.5rem]"
        >
          {/* No edge spelled here: globals.css gives every floating surface one
              opaque control-border hairline, unlayered, and argues that tier by
              name, so a `border-border` here would lose to it. */}
          <Modal.Dialog
            // The description is the dialog's accessible description rather
            // than a paragraph that happens to sit under the title: what a
            // screen reader announces on open is the dialog, and the object
            // this form is about is in here. Verified in the DOM, because
            // react-aria filters unrecognized ARIA off some components.
            aria-describedby={description ? descriptionId : undefined}
            className={`otari-form-dialog otari-form-dialog--${size} flex flex-col p-0`}
          >
            {returnFocusRef ? <RestoreFocus target={returnFocusRef} /> : null}
            <header
              className={`flex shrink-0 items-start justify-between gap-4 otari-gutter pt-5 ${
                tabs ? "" : "pb-4"
              } ${!tabs && isScrolled ? "border-border border-b" : ""}`}
            >
              <div className="flex flex-col gap-1">
                <Modal.Heading className="text-heading">{title}</Modal.Heading>
                {description ? (
                  <p id={descriptionId} className="text-body text-muted">
                    {description}
                  </p>
                ) : null}
              </div>
              {/* `isIconOnly` at `sm` is what makes this a 32px square with no
                  edge: the rule that drops a ghost's border is keyed on the
                  control being icon-only, so a `border-0` here would be a call
                  site trying to remember something the system already knows.
                  Lifted 4px to center on the title's own line rather than on
                  the header block, with the 44px target bled outward so
                  raising it moves no layout. */}
              {/* Absent rather than dead when the dialog cannot be dismissed:
                  a close control that refuses is worse than none, and the
                  footer's one action is the way out in that case. */}
              {isDismissable ? (
                <Button
                  aria-label="Close"
                  isIconOnly
                  size="sm"
                  className="relative -top-1 shrink-0 before:absolute before:-inset-1.5 before:content-['']"
                  isDisabled={isHeld}
                  onPress={requestClose}
                >
                  <FiX aria-hidden className="text-muted size-3.5" />
                </Button>
              ) : null}
            </header>
            {tabs ? (
              <div className="border-border shrink-0 border-b otari-gutter pt-4 pb-3">
                {tabs}
              </div>
            ) : null}
            <form
              // A real form, so a label associates, a password manager sees a
              // submit, and Enter in a single-line field submits the way it
              // does everywhere else. Cmd/Ctrl+Enter is added on top, for the
              // fields where Enter is a newline.
              onSubmit={(event) => {
                event.preventDefault()
                // Every reason the button is not pressable has to hold for the
                // keyboard too. The guard has taken the footer, so the submit
                // control is not even on screen; `isSubmitDisabled` renders it
                // disabled, which stops a click and a plain Enter but is not
                // consulted by `requestSubmit`.
                if (!isHeld && !isGuarding && !isSubmitDisabled && !hideSubmit)
                  onSubmit()
              }}
              onKeyDown={(event) => {
                if (event.key !== "Enter") return
                if (!event.metaKey && !event.ctrlKey) return
                event.preventDefault()
                // `requestSubmit`, not `onSubmit` directly: it runs the form's
                // constraint validation first, so the shortcut and the button
                // are one path rather than two, and a required field left empty
                // cannot reach the mutation through the keyboard alone.
                //
                // Gated here as well as in `onSubmit`, where every path funnels,
                // because `requestSubmit` validates before it submits and would
                // focus an invalid field to answer a gesture that is refused.
                if (!isHeld && !isGuarding && !isSubmitDisabled && !hideSubmit)
                  event.currentTarget.requestSubmit()
              }}
              aria-busy={isPending}
              // `flex-1` as well as `min-h-0`: on a phone the dialog is the height of
              // the viewport rather than of its content, so without this the form
              // sizes to its fields and the footer sits halfway up an empty sheet.
              // On a desktop the dialog has a max-height and no height, so there is
              // no free space to claim and this changes nothing.
              className="flex min-h-0 flex-1 flex-col"
            >
              {/* `min-h-0` above and here is what lets this scroll rather than
                  push the footer off the viewport: a flex child's default
                  `min-height: auto` refuses to shrink below its content. */}
              <div
                ref={bodyRef}
                onScroll={(event) =>
                  setIsScrolled(event.currentTarget.scrollTop > 0)
                }
                className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto otari-gutter pt-1 pb-6"
              >
                <ErrorBanner error={error} />
                {children}
              </div>
              {/* Above the footer rather than in it, so the footer keeps its
                  row (and its stacked column on a phone) unchanged; the rule
                  moves up to sit above the notice, so the pair reads as one
                  pinned band. */}
              {footerNotice ? (
                <div className="border-border text-muted shrink-0 border-t otari-gutter pt-3 text-sm">
                  {footerNotice}
                </div>
              ) : null}
              <footer
                className={`otari-form-dialog__footer border-border flex shrink-0 items-center justify-between gap-2 otari-gutter py-3 ${
                  footerNotice ? "" : "border-t"
                }`}
              >
                {isGuarding ? (
                  <>
                    <p className="text-caption">Unsaved changes</p>
                    <div className="otari-form-dialog__actions flex items-center gap-2">
                      <Button onPress={keepEditing}>Keep editing</Button>
                      <Button
                        variant="danger"
                        isDisabled={isHeld}
                        onPress={discard}
                      >
                        Discard
                      </Button>
                    </div>
                  </>
                ) : (
                  <>
                    <div className="min-w-0">{footerStart}</div>
                    <div className="otari-form-dialog__actions flex shrink-0 items-center gap-2">
                      {/* Cancel IS the dismiss, so it goes with it: a dialog
                          that cannot be dismissed has one way out and the
                          primary is it. */}
                      {isDismissable && !hideCancel ? (
                        <Button isDisabled={isHeld} onPress={requestClose}>
                          Cancel
                        </Button>
                      ) : null}
                      {/* Not `isPending`, and not `isDisabled`. Both land on
                          the product's one disabled treatment, which is 0.4
                          opacity and has to read as *denied*; a submit in
                          flight is working, not refused, and the design keeps
                          its fill. So the press is blocked by hand
                          (`pointer-events`, plus the guard in `onSubmit` for
                          the keyboard) and `aria-busy` says what is happening.

                          The spinner replaces the label in place rather than
                          sitting beside it, so the button keeps its resting
                          width and the footer keeps its height. `opacity-0`
                          rather than `invisible`: `visibility: hidden` would
                          take the label out of the accessibility tree and
                          leave the button with no name mid-submit.

                          The busy state is announced from the form's
                          `aria-busy` rather than the button's: react-aria
                          filters unrecognized ARIA off a Button, so an
                          `aria-busy` here reaches no DOM node at all. */}
                      {hideSubmit ? null : (
                        <Button
                          type="submit"
                          variant="primary"
                          isDisabled={isSubmitDisabled || isCloseBlocked}
                          className={`relative ${isPending ? "pointer-events-none" : ""}`}
                        >
                          <span className={isPending ? "opacity-0" : undefined}>
                            {submitLabel}
                          </span>
                          {isPending ? (
                            <span className="absolute inset-0 flex items-center justify-center">
                              {/* `current`, not the default `accent`: the accent
                                is this button's own fill, so the default paints
                                teal on teal. `current` inherits the button's
                                ink, which is what makes it white here and would
                                make it right on any other ground. */}
                              <Spinner
                                size="sm"
                                color="current"
                                aria-hidden="true"
                              />
                            </span>
                          ) : null}
                        </Button>
                      )}
                    </div>
                  </>
                )}
              </footer>
            </form>
          </Modal.Dialog>
        </Modal.Container>
      </Modal.Backdrop>
    </Modal>
  )
}
