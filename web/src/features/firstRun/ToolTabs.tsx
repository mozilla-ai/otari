import {
  type MouseEvent,
  type ReactNode,
  useEffect,
  useRef,
  useState,
} from "react"
import type { ModelObject } from "@/client"
import { Button } from "@/design-system/actions/Button"
import { CopyField } from "@/design-system/actions/CopyField"
import { CodeBlock } from "@/design-system/content/CodeBlock"
import { Select } from "@/design-system/forms/Select"
import { copyToClipboard } from "@/design-system/helpers/clipboard"
import { Tab, TabRow } from "@/design-system/navigation/TabRow"
import { isChatModel, pickCodingModels } from "./codingModels"
import {
  buildToolSetup,
  CODING_TOOLS,
  type CodingToolId,
  endpoints,
  KEY_FROM_ENVIRONMENT,
  type SetupStep,
  TOOL_REQUIREMENTS,
} from "./codingToolSetup"
import { OpenCodeModelSummary } from "./OpenCodeModelSummary"
import { openCodeConfig } from "./openCode"

export type ToolTab = CodingToolId | "other"

/** A block this long is taller than the frame, so it is cut with a way to open it. */
const BOUNDED_LINES = 16

/** The copy control `CodeBlock` draws, matched so a copy can be reported without the block's own handler. */
function isCopyControl(event: MouseEvent): boolean {
  const label = (event.target as HTMLElement)
    .closest("button")
    ?.getAttribute("aria-label")
  return label !== null && label !== undefined
    ? label.startsWith("Copy") || label === "Copied"
    : false
}

/**
 * One block of a tool's setup: the code, its own copy control, and, for a block
 * too tall to show whole, a fade over the last line and a control that opens
 * it. Copying always takes the whole block, whether it is open or cut.
 */
function SetupBlock({
  label,
  shown,
  copyValue,
}: {
  label: string
  /** What the block renders. */
  shown: string
  /** What a copy writes; absent while the page has no key, which disables copying. */
  copyValue: string | undefined
}) {
  const lineCount = shown.split("\n").length
  const isLong = lineCount > BOUNDED_LINES
  const [isExpanded, setIsExpanded] = useState(false)
  const isCut = isLong && !isExpanded
  return (
    <div className="flex flex-col gap-2">
      {/* A cut block drops its bottom edge, so the fade reads as the setup
          continuing rather than a line clipped at the frame. */}
      <div className={`relative ${isCut ? "[&_pre]:border-b-0" : ""}`}>
        <CodeBlock
          label={label}
          value={copyValue}
          arrangement="bare"
          isBounded={isCut}
        >
          {shown}
        </CodeBlock>
        {isCut ? (
          <span
            aria-hidden
            className="pointer-events-none absolute inset-x-px bottom-0 z-10 h-8"
            style={{
              backgroundImage:
                "linear-gradient(to top, var(--color-code-surface), transparent)",
            }}
          />
        ) : null}
      </div>
      {isLong ? (
        <div className="otari-setup-actions self-start">
          <Button
            variant="ghost"
            size="sm"
            className="text-caption text-subtle hover:bg-surface-alt hover:text-foreground -ml-3 min-h-11"
            onPress={() => setIsExpanded((isExpandedValue) => !isExpandedValue)}
          >
            {isExpanded ? "Show less" : `Show all ${lineCount} lines`}
          </Button>
        </div>
      ) : null}
    </div>
  )
}

/**
 * A panel block longer than this is cut to eight lines and a fade (`h-41`),
 * with a way to open it, so the line under the panel stays in view.
 */
const PANEL_BOUNDED_LINES = 9

/**
 * A text control on the panel's label row. Its 19px line is bled outward to a
 * 45px target rather than taking height from the 32px row, and it sits above
 * the code under the row, which would otherwise take the lower bleed.
 */
const PANEL_CONTROL =
  "text-caption text-code-foreground/75 hover:text-code-foreground relative z-10 shrink-0 transition-colors before:absolute before:-inset-x-1.5 before:-inset-y-[0.8125rem] before:content-[''] motion-reduce:transition-none"

/** The label row's copy: "Copied" for a moment, in a box as wide as either word. */
function PanelCopy({
  value,
  label,
  onCopied,
}: {
  value: string
  /** What the control is named for, since every step has one. */
  label: string
  onCopied: () => void
}) {
  const [isCopied, setIsCopied] = useState(false)
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  useEffect(() => () => clearTimeout(timer.current), [])
  const copy = async () => {
    if (!(await copyToClipboard(value))) return
    setIsCopied(true)
    onCopied()
    clearTimeout(timer.current)
    timer.current = setTimeout(() => setIsCopied(false), 2_000)
  }
  return (
    <button
      type="button"
      onClick={() => void copy()}
      aria-label={isCopied ? "Copied" : label}
      className={`${PANEL_CONTROL} grid justify-items-end`}
    >
      <span className={`[grid-area:1/1] ${isCopied ? "invisible" : ""}`}>
        Copy
      </span>
      <span className={`[grid-area:1/1] ${isCopied ? "" : "invisible"}`}>
        Copied
      </span>
    </button>
  )
}

/**
 * One step on the panel: a label row saying what to do with it, and its code
 * under it. A block too tall for the panel is cut with a fade and a control
 * that opens it; copying always takes the whole block.
 */
function PanelStep({
  step,
  name,
  copyValue,
  isFirst,
  onCopied,
}: {
  step: SetupStep
  /** The step as a screen reader hears it, such as "OpenCode step 1". */
  name: string
  /** What a copy writes; absent while the page has no key, which hides the copy. */
  copyValue: string | undefined
  isFirst: boolean
  onCopied: () => void
}) {
  const [isExpanded, setIsExpanded] = useState(false)
  const lineCount = step.code?.split("\n").length ?? 0
  const isLong = lineCount > PANEL_BOUNDED_LINES
  const isCut = isLong && !isExpanded
  const hasCode = step.code !== undefined
  return (
    <>
      <div
        className={`border-code-border bg-code-control flex min-h-8 items-center gap-3 px-4 ${
          isFirst ? "" : "border-t"
        } ${hasCode ? "border-b py-1.5" : "py-2"}`}
      >
        <p
          className={`text-caption min-w-0 flex-1 ${
            hasCode ? "text-code-foreground/75" : "text-code-foreground"
          }`}
        >
          {step.instruction}
        </p>
        {isLong ? (
          <button
            type="button"
            aria-expanded={isExpanded}
            onClick={() => setIsExpanded((isOpen) => !isOpen)}
            className={PANEL_CONTROL}
          >
            {isExpanded ? "Show less" : `Show all ${lineCount} lines`}
          </button>
        ) : null}
        {hasCode && copyValue !== undefined ? (
          <PanelCopy
            value={copyValue}
            label={`Copy ${name}`}
            onCopied={onCopied}
          />
        ) : null}
      </div>
      {hasCode ? (
        <section
          aria-label={`${name} code`}
          className={`relative ${isCut ? "h-41 overflow-hidden" : ""}`}
        >
          <pre
            className={`text-mono-micro px-4 leading-[1.0625rem] whitespace-pre-wrap [overflow-wrap:anywhere] ${
              isLong ? "py-3.5" : "py-3"
            }`}
          >
            {step.code}
          </pre>
          {isCut ? (
            <span
              aria-hidden
              className="from-code-surface pointer-events-none absolute inset-x-0 bottom-0 h-8 bg-linear-to-t to-transparent"
            />
          ) : null}
        </section>
      ) : null}
    </>
  )
}

/**
 * A subscriber's coding-tool setup: one tab per tool, the steps to paste, and
 * the docs link. Shared by the plan welcome dialog and the onboarding's coding
 * agent step so the two cannot drift.
 *
 * `shownKey` is what the blocks display (the real key once revealed, a stand-in
 * while concealed, or the variable a working key was exported as). `copyKey` is
 * what a copy writes, and absent means the blocks are still waiting for a key,
 * so copying is off. The key itself never leaves `shownKey`/`copyKey`, which
 * live in the caller.
 */
export function CodingToolSetup({
  baseUrl,
  shownKey,
  copyKey,
  catalog: rows,
  catalogStatus = "success",
  retryCatalog,
  tab,
  onTabChange,
  title = "Your tool",
  labelClassName = "text-emphasis",
  stackTabs = false,
  stepsClassName = "gap-2",
  guideClassName = "",
  onBlockCopied,
  arrangement = "sections",
  status,
}: {
  baseUrl: string
  /** What the blocks carry on screen. */
  shownKey: string
  /** What a copy carries; absent while no key is ready, which disables copying. */
  copyKey: string | undefined
  catalog: readonly ModelObject[]
  catalogStatus?: "pending" | "error" | "success"
  retryCatalog?: () => void
  tab: ToolTab
  onTabChange: (tab: ToolTab) => void
  /** "Your tool", or the welcome's "Set up your coding tool". */
  title?: string
  /** The group label's role: the dialog's emphasis, the page's caption. */
  labelClassName?: string
  /** The label above the tabs, left aligned, rather than the dialog's one row. */
  stackTabs?: boolean
  /** The steps' own spacing: the dialog sits in a section, the page in a column. */
  stepsClassName?: string
  /** Space above the docs link, where the page sets its own rhythm. */
  guideClassName?: string
  /** A block was copied, for the page that starts waiting on it. */
  onBlockCopied?: () => void
  /**
   * `sections` is the dialog's: each step's line over its own block, the docs
   * link under them. `panel` is the onboarding page's: the docs link beside
   * the tabs, and the steps as rows of one code panel that ends in `status`.
   */
  arrangement?: "sections" | "panel"
  /** The panel's last row, the line waiting on the first request. */
  status?: ReactNode
}) {
  const urls = endpoints(baseUrl)
  const [selected, setSelected] = useState("")
  const [legacy, setLegacy] = useState(false)
  const catalog = catalogStatus === "success" ? rows : []
  const coding = pickCodingModels(catalog)
  const options = coding.length
    ? []
    : [...new Set(catalog.filter(isChatModel).map((row) => row.id))]
  const choice = options.includes(selected) ? selected : ""
  const models = choice ? [choice] : coding
  const picker =
    tab !== "other" && options.length > 0 ? (
      <Select
        label="Chat model for this setup"
        placeholder="Choose a model"
        value={choice}
        onChange={setSelected}
        options={options.map((value) => ({ value, label: value }))}
        description="No coding models are available. This choice applies only to the copied setup."
      />
    ) : null
  const catalogNotice =
    tab === "other" ? null : catalogStatus === "pending" ? (
      <p role="status">Loading workspace models…</p>
    ) : catalogStatus === "error" ? (
      <div className="flex items-center gap-2">
        <p role="alert">Could not load workspace models.</p>
        <Button variant="ghost" onPress={retryCatalog}>
          Try again
        </Button>
      </div>
    ) : null
  const openCode = openCodeConfig(urls.openai, catalog, models, legacy ? 1 : 2)
  const versionChoice =
    tab === "opencode" && openCode ? (
      <Button
        variant="ghost"
        className="self-start"
        onPress={() => setLegacy(!legacy)}
      >
        {legacy ? "Use OpenCode 2 config" : "Use OpenCode 1 config"}
      </Button>
    ) : null
  const summary =
    tab === "opencode" && openCode ? (
      <OpenCodeModelSummary summary={openCode.summary} />
    ) : undefined
  const tool = CODING_TOOLS.find(({ id }) => id === tab)
  const names = Object.fromEntries(
    catalog.map((model) => [model.id, model.name ?? model.id]),
  )
  const stepsFor = (apiKey: string): SetupStep[] => {
    if (!tool) return []
    if (!models[0])
      return options.length
        ? []
        : [
            {
              instruction:
                "No coding models are available. Check workspace access on the Models page.",
            },
          ]
    return buildToolSetup({
      baseUrl,
      apiKey,
      models: [models[0], ...models.slice(1)],
      names,
      openCode,
    })[tool.id]
  }
  const toolSteps = stepsFor(shownKey)
  const copied = copyKey === undefined ? undefined : stepsFor(copyKey)

  if (arrangement === "panel") {
    const requirement = tool ? TOOL_REQUIREMENTS[tool.id] : undefined
    const steps: SetupStep[] =
      tool && !catalogNotice
        ? [...toolSteps, ...(requirement ? [{ instruction: requirement }] : [])]
        : []
    return (
      <div className="flex flex-col gap-4">
        <div className="flex flex-col gap-2">
          <p className={labelClassName}>{title}</p>
          <div className="flex items-center justify-between gap-4">
            <div className="min-w-0">
              <TabRow>
                {CODING_TOOLS.map(({ id, label }) => (
                  <Tab
                    key={id}
                    isActive={tab === id}
                    onPress={() => onTabChange(id)}
                  >
                    {label}
                  </Tab>
                ))}
                <Tab
                  isActive={tab === "other"}
                  onPress={() => onTabChange("other")}
                >
                  Other
                </Tab>
              </TabRow>
            </div>
            {tool ? (
              <a
                href={tool.guide}
                target="_blank"
                rel="noreferrer"
                className="text-caption text-link hover:text-link-hover shrink-0 underline underline-offset-2"
              >
                {tool.label} guide
              </a>
            ) : null}
          </div>
        </div>
        {picker}
        {versionChoice}
        {catalogNotice}
        {tool ? (
          <div className="border-code-border bg-code-surface text-code-foreground flex flex-col border">
            {steps.map((step, index) => (
              <PanelStep
                key={`${tool.id} ${step.instruction}`}
                step={step}
                name={`${tool.label} step ${index + 1}`}
                copyValue={copied?.[index]?.code}
                isFirst={index === 0}
                onCopied={() => onBlockCopied?.()}
              />
            ))}
            {status}
          </div>
        ) : (
          <div className="flex flex-col gap-4">
            <p className="text-caption">
              Any tool that takes a custom OpenAI or Anthropic endpoint works.
            </p>
            <CopyField label="OpenAI-compatible base URL" value={urls.openai} />
            <CopyField label="Anthropic base URL" value={urls.anthropic} />
          </div>
        )}
        {summary}
      </div>
    )
  }

  return (
    <>
      <div
        className={
          stackTabs
            ? "flex flex-col items-start gap-2"
            : "flex flex-wrap items-center justify-between gap-2"
        }
      >
        <p className={labelClassName}>{title}</p>
        <TabRow>
          {CODING_TOOLS.map(({ id, label }) => (
            <Tab key={id} isActive={tab === id} onPress={() => onTabChange(id)}>
              {label}
            </Tab>
          ))}
          <Tab isActive={tab === "other"} onPress={() => onTabChange("other")}>
            Other
          </Tab>
        </TabRow>
      </div>
      {picker}
      {versionChoice}
      {catalogNotice ? (
        catalogNotice
      ) : tool ? (
        <>
          <div
            className={`flex flex-col ${stepsClassName}`}
            onClickCapture={
              onBlockCopied
                ? (event) => {
                    if (isCopyControl(event)) onBlockCopied()
                  }
                : undefined
            }
          >
            {toolSteps.map((step, index) => (
              <div key={step.instruction} className="flex flex-col gap-2">
                <p className="text-caption">{step.instruction}</p>
                {step.code !== undefined ? (
                  <SetupBlock
                    label={`${tool.label} step ${index + 1}`}
                    shown={step.code}
                    copyValue={copied?.[index]?.code}
                  />
                ) : null}
              </div>
            ))}
          </div>
          <p className={`text-caption text-subtle ${guideClassName}`}>
            {shownKey === KEY_FROM_ENVIRONMENT || copyKey === undefined
              ? null
              : "Hidden keys use a stand-in; copies include your real key. "}
            <a
              href={tool.guide}
              target="_blank"
              rel="noreferrer"
              className="text-link hover:text-link-hover font-medium"
            >
              {tool.label} guide
            </a>
          </p>
          {summary}
        </>
      ) : (
        <div className="flex flex-col gap-2">
          <p className="text-caption">
            Any tool that takes a custom OpenAI or Anthropic endpoint works.
          </p>
          <CopyField label="OpenAI-compatible base URL" value={urls.openai} />
          <CopyField label="Anthropic base URL" value={urls.anthropic} />
        </div>
      )}
    </>
  )
}
