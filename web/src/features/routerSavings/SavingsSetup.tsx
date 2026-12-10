import { useNavigate } from "@tanstack/react-router"
import { useState } from "react"

import { CodeBlock } from "@/design-system/content/CodeBlock"
import { EmptyState } from "@/design-system/feedback/EmptyState"
import { DocsLink } from "@/design-system/navigation/DocsLink"
import { Tab, TabRow } from "@/design-system/navigation/TabRow"
import { useDeploymentOperator } from "@/shared/api/organizations"
import { docsSourceHref } from "@/shared/helpers/docs"

const WHAT_IT_IS =
  "The subagent router picks a cheaper model for each new subagent your coding agent starts, and this page adds up what that saved."

// One block each: Claude Code takes a multi-line paste as a single message.
const CLAUDE_CODE_STEPS = [
  "/plugin marketplace add mozilla-ai/otari",
  "/plugin install otari-router@otari",
]

const PI_INSTALL_STEPS = [
  "pi install npm:@mozilla-ai/pi-otari",
  "pi install npm:pi-subagents",
]
const PI_SETTINGS_FILE = "~/.pi/agent/settings.json"
// pi sends its own candidates, and the gateway refuses a request without them.
const PI_SETTINGS = `{
  "otari": {
    "subagentRouting": {
      "enabled": true,
      "candidates": {
        "alibaba/qwen3.8-27b": "Simple, mechanical work: find, search, read and report.",
        "openai/gpt-oss-120b": "Moderate reasoning: contained code changes, tests.",
        "deepseek/deepseek-v4-pro": "Hard reasoning: design choices, subtle bugs, large refactors."
      }
    }
  }
}`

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

type Harness = "claude-code" | "pi"

// Only a coding agent's plugin asks the router, so no recommendations means none is installed.
export function InstallPluginSetup({ window }: { window: string }) {
  const [harness, setHarness] = useState<Harness>("claude-code")
  return (
    <EmptyState
      title={`No subagents routed ${window}`}
      description={`${WHAT_IT_IS} Install the plugin for your coding agent and each subagent it starts shows up here.`}
    >
      <div className="flex max-w-prose flex-col gap-3">
        <p className="text-sm">
          With the otari CLI, one command sets it up in Claude Code and pi:
        </p>
        <CodeBlock label="Terminal" value="otari routing on" />
        <p className="text-sm">Or by hand:</p>
        <TabRow>
          <Tab
            isActive={harness === "claude-code"}
            onPress={() => setHarness("claude-code")}
          >
            Claude Code
          </Tab>
          <Tab isActive={harness === "pi"} onPress={() => setHarness("pi")}>
            pi
          </Tab>
        </TabRow>
        {harness === "claude-code" ? (
          <>
            <p className="text-sm">
              In a Claude Code session, run each in turn:
            </p>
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
              </DocsLink>
            </p>
          </>
        ) : (
          <>
            <p className="text-sm">
              With pi 0.99.0 or newer, install both extensions, then turn
              routing on in pi's settings and name the models to choose among,
              at least two, by the ids <code>/model</code> shows in pi:
            </p>
            {PI_INSTALL_STEPS.map((step) => (
              <CodeBlock key={step} label="Terminal" value={step} />
            ))}
            <CodeBlock label={PI_SETTINGS_FILE} value={PI_SETTINGS} />
            <p className="text-caption">
              pi takes this gateway and an API key at <code>/login otari</code>.{" "}
              <DocsLink href={docsSourceHref("pi.md", "what-else-it-does")}>
                pi guide
              </DocsLink>
            </p>
          </>
        )}
      </div>
    </EmptyState>
  )
}
