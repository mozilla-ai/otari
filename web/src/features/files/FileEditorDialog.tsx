import { type ReactNode, useState } from "react"
import { Button } from "@/design-system/actions/Button"
import { Dialog, DialogSection } from "@/design-system/feedback/Dialog"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { FormDialog } from "@/design-system/feedback/FormDialog"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { Field } from "@/design-system/forms/Field"
import { Select } from "@/design-system/forms/Select"
import { TextArea } from "@/design-system/forms/TextArea"
import {
  useDownloadWorkspaceFile,
  useMoveWorkspaceFile,
  useSaveWorkspaceFile,
  useWorkspaceFileText,
} from "@/shared/api/workspaceFiles"
import { formatFileSize } from "@/shared/helpers/format"
import { parentOf } from "./fileTree"

// One file of the person's tree or the workspace's shared one, opened for
// reading, editing and moving, or a new one in `folder` when `path` is "". A
// file that is not text (or too large to edit here) shows what it is and offers
// a download instead. A tree the caller may not change opens read-only.

const TOP = "/"
// The largest file the gateway hands the editor as text.
const MAX_EDIT_BYTES = 1024 * 1024
// Long enough for the browser to have started the download from the URL.
const REVOKE_AFTER_MS = 10_000

export function FileEditorDialog({
  workspaceId,
  path,
  folder = "",
  folders = [],
  paths = [],
  shared = false,
  writable = true,
  isOpen,
  onOpenChange,
  onDelete,
}: {
  workspaceId: string
  path: string
  folder?: string
  /** The workspace's shared tree rather than the person's own. */
  shared?: boolean
  /** Whether the caller may change this tree; false opens the file read-only. */
  writable?: boolean
  /** Where the file may move: every folder in the tree, "" for the top. */
  folders?: string[]
  /** Every file in the tree, so a save or move that would replace one asks first. */
  paths?: string[]
  isOpen: boolean
  onOpenChange: (isOpen: boolean) => void
  /** Asks to delete this file; the page confirms it. */
  onDelete?: () => void
}) {
  const isNew = path === ""
  const file = useWorkspaceFileText(workspaceId, path, shared)
  const save = useSaveWorkspaceFile(workspaceId, shared)
  const move = useMoveWorkspaceFile(workspaceId, shared)
  const download = useDownloadWorkspaceFile(workspaceId, shared)
  const [name, setName] = useState("")
  const [draft, setDraft] = useState<string | undefined>(undefined)
  const [moving, setMoving] = useState(false)
  const [moveTo, setMoveTo] = useState(parentOf(path) || TOP)
  // The path a save or move would replace, once the operator has been told so.
  const [replacing, setReplacing] = useState("")

  const isDirty = draft !== undefined || name !== ""
  // An existing file's text is not known until its read answers, and saving
  // what is shown before then would overwrite the file with nothing.
  const isUnread = !isNew && (file.isPending || file.isError)
  const content = draft ?? file.data?.text ?? ""
  const isBinary = !isNew && file.data !== undefined && file.data.text === null
  const fileName = path.slice(path.lastIndexOf("/") + 1)
  const destination = moveTo === TOP ? "" : moveTo
  const movedPath = destination === "" ? fileName : `${destination}/${fileName}`
  const trimmed = name.trim()
  const target = isNew
    ? trimmed && (folder === "" ? trimmed : `${folder}/${trimmed}`)
    : path
  const existing = new Set(paths)
  const createReplaces = isNew && target !== "" && existing.has(target)
  const moveReplaces = movedPath !== path && existing.has(movedPath)
  const confirmingCreate = createReplaces && replacing === target
  const confirmingMove = moveReplaces && replacing === movedPath
  const busy = save.isPending || move.isPending
  const error = file.error ?? save.error ?? move.error ?? download.error

  const close = () => onOpenChange(false)
  const onSave = () => {
    if (createReplaces && !confirmingCreate) {
      setReplacing(target)
      return
    }
    save.mutate({ path: target, content }, { onSuccess: close })
  }
  const onMove = () => {
    if (moveReplaces && !confirmingMove) {
      setReplacing(movedPath)
      return
    }
    move.mutate({ path, to: movedPath }, { onSuccess: close })
  }
  const onDownload = () =>
    download.mutate(path, {
      onSuccess: (blob) => {
        const href = URL.createObjectURL(blob)
        const link = document.createElement("a")
        link.href = href
        link.download = fileName
        link.click()
        setTimeout(() => URL.revokeObjectURL(href), REVOKE_AFTER_MS)
      },
    })

  const description = shared
    ? isNew
      ? `Saved in ${folder === "" ? "the top folder" : `${folder}/`} of the workspace's shared files, which every member and every key in the workspace reads.`
      : writable
        ? "Every member of the workspace, and every harness or agent using one of its keys, reads this same file."
        : "Shared with the whole workspace. Only an owner or admin changes it."
    : isNew
      ? `Saved in ${folder === "" ? "the top folder" : `${folder}/`}, where every harness, agent and workflow using your Otari keys can read it.`
      : "Every harness, agent, application and workflow using your Otari keys reads this same file."

  const notShown =
    file.data !== undefined && file.data.bytes > MAX_EDIT_BYTES
      ? `This file is ${formatFileSize(file.data.bytes)}, too large to edit here. Download it to open it.`
      : `This file is ${file.data?.mime_type}, which can't be shown here. Download it to open it.`

  const body: ReactNode = (
    <>
      {moving ? (
        <div className="flex flex-col gap-2">
          <div className="flex flex-wrap items-end gap-2">
            <Select
              label="Move to folder"
              value={moveTo}
              onChange={setMoveTo}
              options={folders.map((option) => ({
                value: option === "" ? TOP : option,
                label: option === "" ? "Top level" : `${option}/`,
              }))}
              shouldReserveMessage={false}
              autoFocus
            />
            {/* The select keeps an empty message line under its trigger (gap-1). */}
            <div className="mb-1 flex gap-2">
              <Button
                variant={confirmingMove ? "danger" : "primary"}
                isPending={move.isPending}
                isDisabled={movedPath === path || isDirty}
                onPress={onMove}
              >
                {confirmingMove ? "Replace and move" : "Move"}
              </Button>
              <Button
                isDisabled={move.isPending}
                onPress={() => setMoving(false)}
              >
                Cancel
              </Button>
            </div>
          </div>
          {isDirty ? (
            <p className="text-caption">
              Save or discard your edits first: a move takes the saved file.
            </p>
          ) : null}
          {confirmingMove ? (
            <InfoBanner tone="warning">
              {movedPath} already exists. Moving replaces it, and every harness
              reading it gets this file instead.
            </InfoBanner>
          ) : null}
        </div>
      ) : null}
      {isNew ? (
        <Field
          label="Name"
          value={name}
          onChange={setName}
          placeholder="notes.md"
          shouldReserveMessage={false}
          autoFocus
        />
      ) : null}
      {confirmingCreate ? (
        <InfoBanner tone="warning">
          {target} already exists. Saving replaces it, and every harness reading
          it gets the new version.
        </InfoBanner>
      ) : null}
      {isBinary ? (
        <p className="text-muted">{notShown}</p>
      ) : (
        <TextArea
          label={isNew ? "Body" : "Content"}
          value={content}
          onChange={setDraft}
          rows={isNew ? 14 : 24}
          placeholder={isNew ? "Markdown or plain text" : undefined}
          isDisabled={isUnread}
          isReadOnly={!writable}
          className="font-mono"
        />
      )}
    </>
  )

  const fileActions =
    isNew || !writable ? undefined : (
      <div className="flex flex-wrap gap-2">
        <Button size="sm" isDisabled={busy} onPress={onDelete}>
          Delete…
        </Button>
        <Button
          size="sm"
          isDisabled={busy || isDirty || moving || isUnread}
          onPress={() => setMoving(true)}
        >
          Move…
        </Button>
      </div>
    )

  // A file nobody may edit here, or one that is not text, has no draft to
  // lose, so it opens in the plain frame with a way out and a download.
  if (!writable || isBinary) {
    return (
      <Dialog
        isOpen={isOpen}
        onOpenChange={onOpenChange}
        isDismissable={!busy}
        size="xl"
        title={path}
        description={description}
        footerStart={fileActions}
        actions={
          <>
            <Button isDisabled={busy} onPress={close}>
              Close
            </Button>
            {isBinary ? (
              <Button
                variant="primary"
                isPending={download.isPending}
                onPress={onDownload}
              >
                Download
              </Button>
            ) : null}
          </>
        }
      >
        <DialogSection className="gap-4">
          <ErrorBanner error={error} />
          {body}
        </DialogSection>
      </Dialog>
    )
  }

  return (
    <FormDialog
      isOpen={isOpen}
      onOpenChange={onOpenChange}
      size="xl"
      title={isNew ? "New file" : path}
      description={description}
      submitLabel={confirmingCreate ? "Replace file" : "Save"}
      onSubmit={onSave}
      isPending={save.isPending}
      error={error}
      isDirty={isDirty}
      isSubmitDisabled={
        target === "" ||
        isUnread ||
        (!isNew && !isDirty) ||
        moving ||
        move.isPending
      }
      footerStart={fileActions}
    >
      {body}
    </FormDialog>
  )
}
