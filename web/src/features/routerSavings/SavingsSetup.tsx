import { useNavigate } from "@tanstack/react-router"

import { CodeBlock } from "@/design-system/content/CodeBlock"
import { EmptyState } from "@/design-system/feedback/EmptyState"
import { DocsLink } from "@/design-system/navigation/DocsLink"
import { useDeploymentOperator } from "@/shared/api/organizations"
import { docsSourceHref } from "@/shared/helpers/docs"

const WHAT_IT_IS =
  "The subagent router picks a cheaper model for each new subagent your coding agent starts, and this page adds up what that saved."

// One block each: Claude Code takes a multi-line paste as a single message.
const CLAUDE_CODE_STEPS = [
  "/plugin marketplace add mozilla-ai/otari",
  "/plugin install otari-router@otari",
]

/**
 * No router is switched on, so nothing answers a recommendation. The operator
 * is sent to the page that switches one on; anyone else is told who can.
 */
export function NoRouterSetup() {
  const navigate = useNavigate()
  const { isOperator, isSettled } = useDeploymentOperator()
  // Who can act is said once it is known, so the copy does not flip under them.
  const next = !isSettled
    ? ""
    : isOperator
      ? " Set one up to start."
      : " A deployment operator sets one up."
  const canSetUp = isSettled && isOperator
  return (
    <EmptyState
      title="No subagent router yet"
      description={`${WHAT_IT_IS}${next}`}
      actionLabel={canSetUp ? "Set up a subagent router" : undefined}
      onAction={
        canSetUp ? () => void navigate({ to: "/admin/recommender" }) : undefined
      }
    >
      <p className="max-w-prose text-caption">
        Then install the plugin in your coding agent.{" "}
        <DocsLink href={docsSourceHref("routing.md", "subagent-routers")}>
          Read how
        </DocsLink>
      </p>
    </EmptyState>
  )
}

/**
 * A router is on but no subagent asked it anything in the window: the plugin
 * is what asks, so this is how to install it.
 */
export function InstallPluginSetup({ window }: { window: string }) {
  return (
    <EmptyState
      title={`No subagents routed ${window}`}
      description={`${WHAT_IT_IS} Install the plugin and each subagent it starts shows up here.`}
    >
      <div className="flex max-w-prose flex-col gap-3">
        <p className="text-sm">In a Claude Code session, run each in turn:</p>
        {CLAUDE_CODE_STEPS.map((step) => (
          <CodeBlock key={step} label="Claude Code" value={step} />
        ))}
        <p className="text-caption">
          It asks for this gateway's URL and an API key with Coding agent
          access.{" "}
          <DocsLink
            href={docsSourceHref(
              "claude-code.md",
              "let-otari-choose-a-subagents-model",
            )}
          >
            Claude Code guide
          </DocsLink>{" "}
          <DocsLink href={docsSourceHref("pi.md", "what-else-it-does")}>
            Using pi instead
          </DocsLink>
        </p>
      </div>
    </EmptyState>
  )
}
