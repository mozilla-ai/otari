import type { Dispatch, SetStateAction } from "react"
import { ChatPanel } from "./ChatPanel"
import type { PlaygroundModel } from "./helpers/playgroundModels"
import type { PanelState } from "./helpers/playgroundTypes"
import { ModelSelect } from "./ModelSelect"
import { CHAT_COLUMN } from "./playgroundLayout"

export function PlaygroundConversation({
  isComparing,
  panelA,
  panelB,
  setPanelA,
  setPanelB,
  models,
  pinnedKeys,
  canTogglePin,
  onTogglePin,
  onRegenerate,
  stopPanel,
  abandonLoad,
}: {
  isComparing: boolean
  panelA: PanelState
  panelB: PanelState
  setPanelA: Dispatch<SetStateAction<PanelState>>
  setPanelB: Dispatch<SetStateAction<PanelState>>
  models: readonly PlaygroundModel[]
  pinnedKeys: readonly string[]
  /** False until the pins have been read, when a toggle cannot be written. */
  canTogglePin: boolean
  onTogglePin: (key: string) => void
  onRegenerate: (
    panel: PanelState,
    setPanel: Dispatch<SetStateAction<PanelState>>,
  ) => void
  stopPanel: (setPanel: Dispatch<SetStateAction<PanelState>>) => void
  abandonLoad: () => void
}) {
  if (!isComparing)
    return (
      <div className={`${CHAT_COLUMN} flex pt-8 pb-6`}>
        <ChatPanel
          panel={panelA}
          onRegenerate={() => onRegenerate(panelA, setPanelA)}
        />
      </div>
    )

  return (
    <div className="otari-bleed grid flex-1 grid-cols-1 border-t border-border md:grid-cols-2">
      {(
        [
          { name: "A", panel: panelA, setPanel: setPanelA, other: panelB },
          { name: "B", panel: panelB, setPanel: setPanelB, other: panelA },
        ] as const
      ).map(({ name, panel, setPanel, other }) => {
        // The picker's own strings, so this panel says what the row said. The
        // key itself stands in for a selection the catalog no longer serves.
        const selected = models.find((model) => model.key === panel.model)
        const vendor = selected?.vendor ?? ""
        const label = selected?.label ?? panel.model
        return (
          <section
            key={name}
            aria-label={`Model ${name} response`}
            className={
              name === "B"
                ? "otari-column otari-gutter flex min-w-0 flex-col gap-2 border-t border-border pt-(--air) md:border-t-0 md:border-l"
                : "otari-column otari-gutter flex min-w-0 flex-col gap-2 pt-(--air)"
            }
          >
            <div className="flex items-center gap-2">
              <span className="w-6 shrink-0 text-center text-mono-caption text-subtle">
                {name}
              </span>
              <ModelSelect
                label={`Model ${name}`}
                value={panel.model}
                models={models}
                pinnedKeys={pinnedKeys}
                onTogglePin={onTogglePin}
                canTogglePin={canTogglePin}
                unavailableKeys={other.model ? [other.model] : undefined}
                // A panel's turns belong to the model that produced them, so
                // changing either model drops that column's transcript and
                // trace session. B is cleared as well when A takes its model,
                // or its answers would sit under an unchosen picker and be
                // sent to whatever is chosen next. A reply still streaming
                // would land in the cleared column, so that column's is stopped
                // first; the other column's keeps streaming.
                onChange={(key) => {
                  if (key === panel.model) return
                  abandonLoad()
                  stopPanel(setPanel)
                  setPanel((prev) => ({
                    ...prev,
                    model: key,
                    turns: [],
                    sessionId: undefined,
                  }))
                  if (name === "A" && key === panelB.model) {
                    stopPanel(setPanelB)
                    setPanelB((prev) => ({
                      ...prev,
                      model: "",
                      turns: [],
                      sessionId: undefined,
                    }))
                  }
                }}
                className="min-w-0 flex-1"
              />
            </div>
            <p className="pl-8 text-caption">
              {panel.model
                ? // The vendor, matching the picker's group heading; empty
                  // where the catalog knows none, since a filler word under a
                  // model name states nothing.
                  vendor
                : `Any model other than ${name === "A" ? "B" : "A"}`}
            </p>
            {panel.turns.length === 0 && !panel.isAwaitingFirstToken ? (
              <div className="flex min-h-40 flex-1 items-center justify-center py-12 pl-8 text-center text-body text-subtle">
                {panel.model
                  ? `${label}’s answer appears here.`
                  : `Choose model ${name} to start comparing.`}
              </div>
            ) : (
              <div className="pt-4">
                <ChatPanel
                  panel={panel}
                  onRegenerate={() => onRegenerate(panel, setPanel)}
                />
              </div>
            )}
          </section>
        )
      })}
    </div>
  )
}
