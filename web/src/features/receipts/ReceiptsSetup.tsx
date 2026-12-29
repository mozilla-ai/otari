import { CodeBlock } from "@/design-system/content/CodeBlock"
import { EmptyState } from "@/design-system/feedback/EmptyState"
import { DocsLink } from "@/design-system/navigation/DocsLink"
import { docsSourceHref } from "@/shared/helpers/docs"

/** No session reported a branch in the window: how to turn the report on. */
export function ReceiptsSetup({ window }: { window: string }) {
  return (
    <EmptyState
      title={`No receipts ${window}`}
      description="A receipt adds up what your coding agent spent on one Git branch. Turn it on once per machine, then work through Otari as usual."
    >
      <div className="flex max-w-prose flex-col gap-3">
        <CodeBlock label="Terminal" value="otari receipts on" />
        <p className="text-caption">
          It sends the repository name and the branch name to this gateway, and
          nothing else. Start the agent with <code>otari claude</code>, so its
          requests go through Otari.{" "}
          <DocsLink href={docsSourceHref("receipts.md")}>Read how</DocsLink>
        </p>
      </div>
    </EmptyState>
  )
}
