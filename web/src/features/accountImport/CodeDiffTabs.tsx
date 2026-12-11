import { useState } from "react"
import { CodeBlock } from "@/design-system/content/CodeBlock"
import { Select } from "@/design-system/forms/Select"
import { Tab, TabRow } from "@/design-system/navigation/TabRow"
import {
  buildCodeDiff,
  buildMigrationPrompt,
  CODE_DIFF_TABS,
  type CodeDiffTab,
  type DiffLine,
  diffResult,
} from "./codeDiff"

// The code surface's own diff colors: the page's success and danger tints are
// pastel stripes on a block that is dark in both themes.
const LINE_CLASS: Record<DiffLine["kind"], string> = {
  added: "bg-code-added text-code-added-foreground",
  removed: "bg-code-removed text-code-removed-foreground",
  context: "",
}

const MARK: Record<DiffLine["kind"], string> = {
  added: "+",
  removed: "-",
  context: " ",
}

const isCodeDiffTab = (value: string): value is CodeDiffTab =>
  CODE_DIFF_TABS.some((entry) => entry.id === value)

/**
 * What the app changes, per language. With a passing test call the model line
 * is the id that call sent; without one there is no model line, except in
 * curl, whose body names the untested model or a placeholder.
 *
 * The chooser names the language, so the block is bare: a label row under it
 * would say it twice. A phone gets a `Select`, where five tabs would scroll
 * their last ones out of sight.
 */
export function CodeDiffTabs({
  baseUrl,
  model,
  untestedModel,
}: {
  baseUrl: string
  /** The model id the test call sent and saw pass, or `""`. */
  model: string
  /** A model the keys should reach that no call has passed with, or `""`. */
  untestedModel: string
}) {
  const [tab, setTab] = useState<CodeDiffTab>("python")
  const label = CODE_DIFF_TABS.find((entry) => entry.id === tab)?.label ?? ""
  const lines =
    tab === "agent" ? [] : buildCodeDiff(tab, { baseUrl, model, untestedModel })
  return (
    <div className="flex flex-col gap-3">
      <div className="md:hidden">
        <Select
          label="Format"
          value={tab}
          onChange={(value) => {
            if (isCodeDiffTab(value)) setTab(value)
          }}
          options={CODE_DIFF_TABS.map((entry) => ({
            value: entry.id,
            label: entry.label,
          }))}
        />
      </div>
      <div className="max-md:hidden">
        <TabRow>
          {CODE_DIFF_TABS.map((entry) => (
            <Tab
              key={entry.id}
              isActive={tab === entry.id}
              onPress={() => setTab(entry.id)}
            >
              {entry.label}
            </Tab>
          ))}
        </TabRow>
      </div>
      {tab === "agent" ? (
        <CodeBlock
          arrangement="bare"
          label={label}
          value={buildMigrationPrompt({ baseUrl, model })}
        />
      ) : (
        <CodeBlock arrangement="bare" label={label} value={diffResult(lines)}>
          {/* Lines keep their shape and the block scrolls sideways, so a
              marker never wraps away from its line on a phone. The run is
              pulled out over the block's padding (16px left, the copy
              control's 56px right) so each band spans the whole block. */}
          <span className="-mr-14 -ml-4 block w-max min-w-[calc(100%+4.5rem)] whitespace-pre">
            {lines.map((line, index) => (
              <span
                key={`${index}:${line.text}`}
                className={`block pr-14 pl-4 ${LINE_CLASS[line.kind]}`}
              >
                <span aria-hidden="true">{MARK[line.kind]} </span>
                {line.kind === "removed" ? (
                  <span className="sr-only">Removed: </span>
                ) : line.kind === "added" ? (
                  <span className="sr-only">Added: </span>
                ) : null}
                {line.text}
              </span>
            ))}
          </span>
        </CodeBlock>
      )}
    </div>
  )
}
