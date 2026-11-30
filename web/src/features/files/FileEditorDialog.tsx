import { useState } from "react"
import { Button } from "@/design-system/actions/Button"
import { ConfirmButton } from "@/design-system/actions/ConfirmButton"
import { Dialog, DialogSection } from "@/design-system/feedback/Dialog"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { Field } from "@/design-system/forms/Field"
import { Select } from "@/design-system/forms/Select"
import { TextArea } from "@/design-system/forms/TextArea"
import {
  fetchWorkspaceFileBlob,
  useDeleteWorkspaceFile,
  useMoveWorkspaceFile,
  useSaveWorkspaceFile,
  useWorkspaceFileText,
} from "@/shared/api/workspaceFiles"
import { parentOf } from "./fileTree"

// One file of the person's tree or the workspace's shared one, opened for
// reading, editing and moving, or a new one in `folder` when `path` is "". A
// file that is not text (or too large to edit here) shows what it is and offers
// a download instead. A tree the caller may not change opens read-only.

const TOP = "/"

export function FileEditorDialog({
  workspaceId,
  path,
  folder = "",
  folders = [],
  shared = false,
  writable = true,
  isOpen,
  onOpenChange,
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
  isOpen: boolean
  onOpenChange: (isOpen: boolean) => void
}) {
  const isNew = path === ""
  const file = useWorkspaceFileText(workspaceId, path, shared)
  const save = useSaveWorkspaceFile(workspaceId, shared)
  const remove = useDeleteWorkspaceFile(workspaceId, shared)
  const move = useMoveWorkspaceFile(workspaceId, shared)
  const [name, setName] = useState("")
  const [draft, setDraft] = useState<string | undefined>(undefined)
  const [moving, setMoving] = useState(false)
  const [moveTo, setMoveTo] = useState(parentOf(path) || TOP)

  const loaded = file.data?.text ?? ""
  const content = draft ?? loaded
  const isBinary = !isNew && file.data !== undefined && file.data.text === null
  const fileName = path.slice(path.lastIndexOf("/") + 1)
  const destination = moveTo === TOP ? "" : moveTo
  const movedPath = destination === "" ? fileName : `${destination}/${fileName}`
  const target = isNew
    ? name.trim() && (folder === "" ? name.trim() : `${folder}/${name.trim()}`)
    : path
  const busy = save.isPending || remove.isPending || move.isPending

  const close = () => onOpenChange(false)
  const onSave = () =>
    save.mutate({ path: target, content }, { onSuccess: close })
  const onDelete = () => remove.mutate(path, { onSuccess: close })
  const onMove = () =>
    move.mutate({ path, to: movedPath }, { onSuccess: close })
  const onDownload = async () => {
    const blob = await fetchWorkspaceFileBlob(workspaceId, path, shared)
    const link = document.createElement("a")
    link.href = URL.createObjectURL(blob)
    link.download = fileName
    link.click()
    URL.revokeObjectURL(link.href)
  }

  return (
    <Dialog
      isOpen={isOpen}
      onOpenChange={onOpenChange}
      isDismissable={!busy}
      size="xl"
      title={isNew ? "New file" : path}
      description={
        shared
          ? isNew
            ? `Saved in ${folder === "" ? "the top folder" : `${folder}/`} of the workspace's shared files, which every member and every key in the workspace reads.`
            : writable
              ? "Every member of the workspace, and every harness or agent using one of its keys, reads this same file."
              : "Shared with the whole workspace. Only an owner or admin changes it."
          : isNew
            ? `Saved in ${folder === "" ? "the top folder" : `${folder}/`}, where every harness, agent and workflow using your Otari keys can read it.`
            : "Every harness, agent, application and workflow using your Otari keys reads this same file."
      }
      actions={
        <>
          {isNew || !writable ? null : (
            <>
              <ConfirmButton
                triggerVariant="danger"
                isPending={remove.isPending}
                confirmLabel="Delete file"
                onConfirm={onDelete}
              >
                Delete
              </ConfirmButton>
              <Button
                size="sm"
                isDisabled={busy}
                onPress={() => setMoving(true)}
              >
                Move file
              </Button>
            </>
          )}
          <Button isDisabled={busy} onPress={close}>
            {writable ? "Cancel" : "Close"}
          </Button>
          {!writable && !isBinary ? null : isBinary ? (
            <Button variant="primary" onPress={() => void onDownload()}>
              Download
            </Button>
          ) : (
            <Button
              variant="primary"
              isPending={save.isPending}
              isDisabled={
                remove.isPending ||
                move.isPending ||
                target === "" ||
                (!isNew && draft === undefined)
              }
              onPress={onSave}
            >
              Save
            </Button>
          )}
        </>
      }
    >
      <DialogSection className="gap-4">
        <ErrorBanner
          error={file.error ?? save.error ?? remove.error ?? move.error}
        />
        {moving ? (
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
                variant="primary"
                isPending={move.isPending}
                isDisabled={movedPath === path}
                onPress={onMove}
              >
                Move
              </Button>
              <Button
                isDisabled={move.isPending}
                onPress={() => setMoving(false)}
              >
                Cancel
              </Button>
            </div>
          </div>
        ) : null}
        {isNew ? (
          <Field
            label="Name"
            value={name}
            onChange={setName}
            placeholder="notes.md"
            autoFocus
          />
        ) : null}
        {isBinary ? (
          <p className="text-muted">
            This file is {file.data?.mime_type}, which can't be shown here.
            Download it to open it.
          </p>
        ) : (
          <TextArea
            label={isNew ? "Body" : "Content"}
            value={content}
            onChange={setDraft}
            rows={isNew ? 14 : 24}
            placeholder={isNew ? "Markdown or plain text" : undefined}
            isDisabled={!isNew && file.isPending}
            isReadOnly={!writable}
            className="font-mono"
          />
        )}
      </DialogSection>
    </Dialog>
  )
}
