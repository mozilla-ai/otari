import { Component, type ReactNode } from "react"

import { PageError } from "./PageError"

/**
 * Catches `App`'s branches above `RouterProvider`, where a throw would
 * otherwise blank the document. Logs nothing: `src/` writes to no console.
 */

interface Props {
  children: ReactNode
  /**
   * Clears the caught state when it changes, the way the router's own boundary
   * takes `getResetKey`. Without one the panel latches: `App` picks the branch
   * to render from the URL, so following a second emailed link after one of
   * them threw would keep showing the first link's failure.
   */
  resetKey?: string
}

interface State {
  hasCaught: boolean
  error: unknown
  /** The key the current caught state belongs to, to compare the next one against. */
  seenKey: string | undefined
}

// A falsy throw is legal, and a boundary that keys on the thrown value's own
// truthiness renders the child that threw it a second time, which React answers
// by unmounting to the root: the failure this file exists to prevent. So the
// flag is what decides. Showing such a value is `PageError`'s end.

export class ErrorBoundary extends Component<Props, State> {
  state: State = { hasCaught: false, error: undefined, seenKey: undefined }

  static getDerivedStateFromError(error: unknown): Partial<State> {
    return { hasCaught: true, error }
  }

  static getDerivedStateFromProps(props: Props, state: State): State | null {
    if (props.resetKey === state.seenKey) {
      return null
    }
    return { hasCaught: false, error: undefined, seenKey: props.resetKey }
  }

  render() {
    if (!this.state.hasCaught) {
      return this.props.children
    }
    return (
      <PageError error={this.state.error}>
        The dashboard could not finish rendering this page. Reload to try again.
        If it keeps happening, this gateway and the dashboard it serves may be
        out of step, and restarting the gateway on a matching build is what puts
        them back.
      </PageError>
    )
  }
}
