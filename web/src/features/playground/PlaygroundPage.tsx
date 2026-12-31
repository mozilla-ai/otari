import { FiArrowDown } from "react-icons/fi"

import { IconButton } from "@/design-system/actions/IconButton"
import { ConfirmDialog } from "@/design-system/feedback/ConfirmDialog"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { PageIntro } from "@/design-system/layout/PageIntro"
import { useDocumentTitle } from "@/shared/hooks/useDocumentTitle"

import { ComparisonRatingBar } from "./ComparisonRatingBar"
import { useFileDrop } from "./hooks/useFileDrop"
import { useFollowConversation } from "./hooks/useFollowConversation"
import { usePlayground } from "./hooks/usePlayground"
import { ModelSelect } from "./ModelSelect"
import { PlaygroundComposer } from "./PlaygroundComposer"
import { PlaygroundConversation } from "./PlaygroundConversation"
import { PlaygroundFiles } from "./PlaygroundFiles"
import { PlaygroundGateNotice } from "./PlaygroundGateNotice"
import { PlaygroundHistory } from "./PlaygroundHistory"
import { PlaygroundToolbar } from "./PlaygroundToolbar"
import { PlaygroundWelcome } from "./PlaygroundWelcome"
import { PromptCaptureToggle } from "./PromptCaptureToggle"
import { CHAT_COLUMN } from "./playgroundLayout"

export function PlaygroundPage() {
  useDocumentTitle("Playground")
  const playground = usePlayground()
  const turns = [...playground.panelA.turns, ...playground.panelB.turns]
  const follow = useFollowConversation({
    turnCount: turns.length,
    lastRole: playground.panelA.turns[playground.panelA.turns.length - 1]?.role,
    contentLength: turns.reduce(
      (total, turn) =>
        total + turn.content.length + (turn.reasoning?.length ?? 0),
      0,
    ),
  })
  const drop = useFileDrop({
    isEnabled: playground.canAttachFiles && playground.canChat,
    onDrop: playground.attachFiles,
  })

  if (playground.gate !== "ready") {
    return (
      <PlaygroundGateNotice
        gate={playground.gate}
        error={playground.catalogError}
      />
    )
  }

  const composerProps = {
    hasTranscript: playground.panelA.turns.length > 0,
    missingModel:
      playground.isComparing && !playground.panelB.model
        ? ("B" as const)
        : undefined,
    modelPicker: playground.isComparing ? undefined : (
      <ModelSelect
        label="Model"
        value={playground.panelA.model}
        models={playground.models}
        pinnedKeys={playground.pinnedKeys}
        onTogglePin={playground.togglePin}
        canTogglePin={playground.arePinnedModelsRead}
        onChange={playground.selectPanelAModel}
        size="sm"
        className="min-w-0 max-w-full"
      />
    ),
    draft: playground.draft,
    onDraftChange: playground.setDraft,
    onSubmit: playground.submit,
    onKeyDown: playground.handleComposerKeyDown,
    onStop: playground.stop,
    canChat: playground.canChat,
    isBusy: playground.isBusy,
    tools: playground.tools,
    isWebSearchOn: playground.isWebSearchOn,
    isWebFetchOn: playground.isWebFetchOn,
    isCodeExecutionOn: playground.isCodeExecutionOn,
    selectedMcpIds: playground.selectedMcpIds,
    toggleWebSearch: playground.toggleWebSearch,
    toggleWebFetch: playground.toggleWebFetch,
    toggleCodeExecution: playground.toggleCodeExecution,
    toggleMcpServer: playground.toggleMcpServer,
    canAttachFiles: playground.canAttachFiles,
    attachments: playground.attachments,
    onAttachFiles: playground.attachFiles,
    onRemoveAttachment: playground.removeAttachment,
    isUploading: playground.isUploading,
    isLoadingConversation: playground.isLoadingConversation,
    uploadError: playground.uploadError,
  }

  const hasTranscript =
    playground.panelA.turns.length > 0 || playground.panelB.turns.length > 0

  return (
    <div
      {...drop.dropProps}
      className="relative flex min-h-[calc(100dvh-6rem)] flex-col md:min-h-[calc(100dvh-6.5rem)]"
    >
      {drop.isDragging ? (
        <div className="pointer-events-none absolute inset-0 z-20 flex items-center justify-center border-2 border-border-strong border-dashed bg-background/90">
          <p className="text-emphasis">Drop files to attach them</p>
        </div>
      ) : null}
      <PageIntro
        title="Playground"
        action={
          <PlaygroundToolbar
            isComparing={playground.isComparing}
            hasTranscript={hasTranscript}
            onToggleCompare={playground.toggleCompare}
            onNewChat={() => playground.setIsNewChatConfirmOpen(true)}
            capture={
              playground.canCapturePrompts ? (
                <PromptCaptureToggle
                  isSelected={playground.capturePrompts}
                  onChange={playground.setCapturePrompts}
                />
              ) : null
            }
            files={
              playground.canAttachFiles ? (
                <PlaygroundFiles
                  isOpen={playground.isFilesOpen}
                  onOpenChange={playground.setIsFilesOpen}
                  files={playground.files}
                  isLoading={playground.isFilesLoading}
                  hasMore={playground.hasMoreFiles}
                  isLoadingMore={playground.isLoadingMoreFiles}
                  onLoadMore={playground.loadMoreFiles}
                  error={playground.filesError}
                  attachedIds={
                    new Set(
                      playground.attachments.flatMap((attachment) =>
                        attachment.status === "ready"
                          ? [attachment.fileId]
                          : [],
                      ),
                    )
                  }
                  canAttach={playground.canChat && !playground.isBusy}
                  onAttach={playground.attachUploaded}
                  onDelete={playground.removeFile}
                />
              ) : undefined
            }
            history={
              <PlaygroundHistory
                conversations={playground.conversations}
                comparisons={playground.comparisons}
                isOpen={playground.isHistoryOpen}
                onOpenChange={playground.setIsHistoryOpen}
                onLoad={playground.loadConversation}
                onDeleteConversation={playground.removeConversation}
                onDeleteComparison={playground.removeComparison}
                onSave={
                  !playground.isComparing && hasTranscript
                    ? playground.requestSaveConversation
                    : undefined
                }
                isSaveDisabled={
                  playground.isConversationSaved || playground.isBusy
                }
                isSavePending={playground.isSavePending}
                isLoading={playground.isHistoryLoading}
                error={playground.historyError}
              />
            }
          />
        }
      />
      {playground.actionError ? (
        <div className="pt-4">
          <ErrorBanner error={playground.actionError} />
        </div>
      ) : null}

      {playground.isShowingWelcome ? (
        <PlaygroundWelcome
          composerProps={composerProps}
          onSelectPrompt={playground.setDraft}
        />
      ) : (
        <>
          <PlaygroundConversation
            isComparing={playground.isComparing}
            panelA={playground.panelA}
            panelB={playground.panelB}
            setPanelA={playground.setPanelA}
            setPanelB={playground.setPanelB}
            models={playground.models}
            pinnedKeys={playground.pinnedKeys}
            canTogglePin={playground.arePinnedModelsRead}
            onTogglePin={playground.togglePin}
            onRegenerate={playground.regenerate}
            stopPanel={playground.stopPanel}
          />
          <div ref={follow.setEndMarker} aria-hidden className="h-0" />
          <div
            className={`${playground.isComparing ? "otari-bleed border-t border-border pt-3" : `${CHAT_COLUMN} pt-7`} -mb-5 sticky bottom-0 z-10 mt-auto bg-background pb-5 md:-mb-6 md:pb-6`}
          >
            <div
              className={playground.isComparing ? "otari-gutter" : undefined}
            >
              {playground.haveBothAnswered &&
              playground.ratingState !== "dismissed" ? (
                <ComparisonRatingBar
                  isAcknowledged={playground.ratingState === "acknowledged"}
                  isPending={playground.isRatePending}
                  onRate={playground.requestRate}
                />
              ) : null}
              <PlaygroundComposer {...composerProps} />
            </div>
            {follow.isJumpVisible ? (
              <div className="-top-5 pointer-events-none absolute inset-x-0 flex justify-center">
                <IconButton
                  label="Scroll to latest"
                  variant="primary"
                  className="pointer-events-auto"
                  onPress={follow.jumpToLatest}
                >
                  <FiArrowDown aria-hidden className="size-4" />
                </IconButton>
              </div>
            ) : null}
          </div>
          {/* The margin is the padding the composer reaches into, above. */}
          <div
            ref={follow.scrollEndRef}
            aria-hidden
            className="h-0 scroll-mb-5 md:scroll-mb-6"
          />
        </>
      )}
      <ConfirmDialog
        isOpen={playground.pendingModelChange !== undefined}
        onOpenChange={(next) => {
          if (!next) playground.cancelModelChange()
        }}
        heading="Switch model and start over?"
        body="A conversation is sent to one model, so switching clears what is on screen. Save it first if you want to keep it."
        confirmLabel="Switch model"
        confirmVariant="primary"
        isPending={false}
        onConfirm={playground.confirmModelChange}
      />

      <ConfirmDialog
        isOpen={playground.isNewChatConfirmOpen}
        onOpenChange={playground.setIsNewChatConfirmOpen}
        heading="Start a new chat?"
        body="This clears what is on screen. Anything you have not saved is lost."
        confirmLabel="New chat"
        confirmVariant="primary"
        isPending={false}
        onConfirm={() => {
          playground.clearConversation()
          playground.setIsNewChatConfirmOpen(false)
        }}
      />
      <ConfirmDialog
        isOpen={playground.pendingConsent !== undefined}
        onOpenChange={(next) => {
          if (!next) playground.cancelPendingConsent()
        }}
        heading={
          playground.pendingConsent?.kind === "comparison"
            ? "Save this rating?"
            : "Save this conversation?"
        }
        body={
          playground.pendingConsent?.kind === "comparison"
            ? "This stores the question and both models' full answers, visible only to you. You can delete saved comparisons from the Playground."
            : "This stores your messages and the model's replies, visible only to you. You can delete saved conversations from the Playground."
        }
        confirmLabel="Save"
        confirmVariant="primary"
        isPending={playground.isConfirmingConsent}
        error={playground.consentError}
        onConfirm={() => {
          void playground.confirmPendingConsent()
        }}
      />
    </div>
  )
}
