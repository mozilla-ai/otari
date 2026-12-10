import { type DragEvent, useRef, useState } from "react"
import { FiFileText, FiFolder } from "react-icons/fi"
import { Button } from "@/design-system/actions/Button"
import { DataTable, type DataTableColumn } from "@/design-system/data/DataTable"
import { ConfirmDialog } from "@/design-system/feedback/ConfirmDialog"
import { Dialog, DialogSection } from "@/design-system/feedback/Dialog"
import { EmptyState } from "@/design-system/feedback/EmptyState"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { PageIntro } from "@/design-system/layout/PageIntro"
import { TableScrollFrame } from "@/design-system/layout/TableScrollFrame"
import { Tab, TabRow } from "@/design-system/navigation/TabRow"
import { FileEditorDialog } from "@/features/files/FileEditorDialog"
import {
  allFolders,
  cleanFolder,
  crumbsOf,
  type FolderRow,
  isFolderKeeper,
  listFolder,
  parentOf,
} from "@/features/files/fileTree"
import { NewFolderDialog } from "@/features/files/NewFolderDialog"
import {
  useDeleteWorkspaceFile,
  useDeleteWorkspaceFolder,
  useUploadWorkspaceFiles,
  useWorkspaceFiles,
} from "@/shared/api/workspaceFiles"
import { formatDateTime, formatFileSize } from "@/shared/helpers/format"
import { useUrlState } from "@/shared/helpers/urlState"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"

// Otari Files: the signed-in person's own files in this workspace, or the
// workspace's shared files every member reads (`?tree=workspace`), browsed one
// folder at a time. The folder is `?dir=`, so back and refresh keep it. Files
// dropped anywhere on the page upload into the folder being shown, in a tree
// the caller may change.

const URL_DEFAULTS = { dir: "", tree: "mine" }
const SHARED_TREE = "workspace"

// `undefined` while nothing is open, "" for a new file.
type Opened = string | undefined

// What the delete confirmation is about, `undefined` while it is closed.
type PendingDelete =
  | { kind: "file"; path: string }
  | { kind: "folder"; path: string; files: number }
  | undefined

const CRUMB =
  "cursor-pointer text-link hover:text-link-hover max-sm:inline-flex max-sm:min-h-11 max-sm:items-center"

const columns: DataTableColumn<FolderRow>[] = [
  {
    id: "name",
    header: "Name",
    isRowHeader: true,
    cell: (row) => (
      <span className="flex items-center gap-2 text-foreground">
        {row.kind === "folder" ? (
          <FiFolder aria-hidden className="size-5 shrink-0 text-muted" />
        ) : (
          <FiFileText aria-hidden className="size-5 shrink-0 text-muted" />
        )}
        <span className="font-mono">{row.name}</span>
      </span>
    ),
  },
  {
    id: "size",
    header: "Size",
    cell: (row) => (
      <span className="text-muted">
        {row.kind === "folder"
          ? `${row.files} ${row.files === 1 ? "file" : "files"}`
          : formatFileSize(row.entry.bytes)}
      </span>
    ),
  },
  {
    id: "updated",
    header: "Updated",
    cell: (row) => (
      <span className="text-muted">
        {formatDateTime(
          row.kind === "folder" ? row.updated_at : row.entry.updated_at,
        )}
      </span>
    ),
  },
  {
    id: "created",
    header: "Created",
    cell: (row) => (
      <span className="text-muted">
        {formatDateTime(
          row.kind === "folder" ? row.created_at : row.entry.created_at,
        )}
      </span>
    ),
  },
]

const INTRO =
  "Files every coding harness, agent, application or workflow using Otari can read and write: skills, instructions, notes, or anything else they should share."

/** What the delete confirmation says it removes. */
function deleteBody(pending: PendingDelete): string {
  if (pending === undefined) return ""
  if (pending.kind === "file") {
    return `${pending.path} is deleted, and every harness reading it loses it. This cannot be undone.`
  }
  const holds =
    pending.files === 0
      ? "is empty and is deleted"
      : `and the ${pending.files} ${pending.files === 1 ? "file" : "files"} in it are deleted`
  return `${pending.path}/ ${holds}, and every harness reading from it loses them. This cannot be undone.`
}

const rowKey = (row: FolderRow) =>
  row.kind === "folder" ? `dir:${row.path}` : row.entry.path

export function FilesPage() {
  const { selected, isSettled } = useSelectedWorkspace()
  const workspaceId = selected?.workspace_id
  const url = useUrlState(URL_DEFAULTS)
  const shared = url.get("tree") === SHARED_TREE
  const files = useWorkspaceFiles(workspaceId, shared)
  // Until the list says, offer nothing that might be refused.
  const writable = files.data?.writable ?? false
  const [opened, setOpened] = useState<Opened>(undefined)
  const [creatingFolder, setCreatingFolder] = useState(false)
  const upload = useUploadWorkspaceFiles(workspaceId, shared)
  const removeFolder = useDeleteWorkspaceFolder(workspaceId, shared)
  const removeFile = useDeleteWorkspaceFile(workspaceId, shared)
  const [pendingDelete, setPendingDelete] = useState<PendingDelete>(undefined)
  const picker = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  // Uploads held back because they would replace files already here.
  const [pending, setPending] = useState<{ path: string; file: File }[]>([])

  const folder = cleanFolder(url.get("dir"))
  const openFolder = (path: string) => url.patch({ dir: path })
  const openTree = (tree: string) => url.patch({ tree, dir: "" })
  const rootLabel = shared ? "Workspace files" : "My files"
  const rows = listFolder(files.data?.data ?? [], folder)
  const isLoading = files.isPending && !files.data
  const inFolder = (files.data?.data ?? []).filter(
    (entry) =>
      entry.path.startsWith(`${folder}/`) && !isFolderKeeper(entry.path),
  ).length
  const onConfirmDelete = () => {
    if (pendingDelete === undefined) return
    if (pendingDelete.kind === "file") {
      removeFile.mutate(pendingDelete.path, {
        onSuccess: () => setPendingDelete(undefined),
      })
      return
    }
    removeFolder.mutate(pendingDelete.path, {
      onSuccess: () => {
        setPendingDelete(undefined)
        openFolder(parentOf(pendingDelete.path))
      },
    })
  }
  const closeDelete = () => {
    setPendingDelete(undefined)
    removeFile.reset()
    removeFolder.reset()
  }

  // Dropped or picked files land in the folder being shown, under their own
  // names, after a confirmation when that would replace a file already here.
  const existing = new Set((files.data?.data ?? []).map((entry) => entry.path))
  const uploadHere = (picked: FileList | null) => {
    const chosen = [...(picked ?? [])]
    if (workspaceId === undefined || chosen.length === 0) return
    const uploads = chosen.map((file) => ({
      path: folder === "" ? file.name : `${folder}/${file.name}`,
      file,
    }))
    if (uploads.some((item) => existing.has(item.path))) setPending(uploads)
    else upload.mutate(uploads)
  }
  const replacing = pending.filter((item) => existing.has(item.path))
  const onDrop = (event: DragEvent) => {
    event.preventDefault()
    setDragging(false)
    if (writable) uploadHere(event.dataTransfer.files)
  }

  const onRowAction = (key: string) => {
    if (key.startsWith("dir:")) openFolder(key.slice(4))
    else setOpened(key)
  }

  // A caller in no workspace has no tree to show, rather than one still loading.
  if (workspaceId === undefined && isSettled) {
    return (
      <section className="flex flex-col gap-4">
        <PageIntro title="Files" detail={INTRO} />
        <EmptyState
          title="No workspace for files"
          description="Files live in a workspace, and this account is not a member of one yet. Ask an owner or admin to add you."
        />
      </section>
    )
  }

  return (
    <section
      aria-label="Files, drop files here to upload"
      className="flex flex-col gap-4"
      onDragOver={(event) => {
        if (!writable || !event.dataTransfer.types.includes("Files")) return
        event.preventDefault()
        setDragging(true)
      }}
      onDragLeave={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node)) {
          setDragging(false)
        }
      }}
      onDrop={onDrop}
    >
      <PageIntro
        title="Files"
        detail={INTRO}
        action={
          !writable ? null : (
            <div className="flex gap-2">
              <input
                ref={picker}
                type="file"
                multiple
                hidden
                onChange={(event) => {
                  uploadHere(event.target.files)
                  event.target.value = ""
                }}
              />
              <Button
                isDisabled={workspaceId === undefined}
                isPending={upload.isPending}
                onPress={() => picker.current?.click()}
              >
                Upload
              </Button>
              <Button
                isDisabled={workspaceId === undefined}
                onPress={() => setCreatingFolder(true)}
              >
                New folder
              </Button>
              <Button
                variant="primary"
                isDisabled={workspaceId === undefined}
                onPress={() => setOpened("")}
              >
                New file
              </Button>
            </div>
          )
        }
      />

      <div className="flex flex-col gap-1">
        <TabRow>
          <Tab isActive={!shared} onPress={() => openTree("mine")}>
            My files
          </Tab>
          <Tab isActive={shared} onPress={() => openTree(SHARED_TREE)}>
            Workspace
          </Tab>
        </TabRow>
        <p className="text-caption">
          {shared
            ? writable
              ? "Shared with every member of this workspace and every key in it, such as the team's skills or AGENTS.md."
              : "Shared with every member of this workspace. Only an owner or admin changes these files."
            : "Yours alone, in this workspace. Nobody else sees them."}
        </p>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2">
        <nav aria-label="Folder" className="text-body">
          <ol className="flex flex-wrap items-center gap-1">
            <li>
              {folder === "" ? (
                <span aria-current="page" className="text-foreground">
                  {rootLabel}
                </span>
              ) : (
                <button
                  type="button"
                  className={CRUMB}
                  onClick={() => openFolder("")}
                >
                  {rootLabel}
                </button>
              )}
            </li>
            {crumbsOf(folder).map((crumb) => (
              <li key={crumb.path} className="flex items-center gap-1">
                <span aria-hidden className="text-muted">
                  /
                </span>
                {crumb.path === folder ? (
                  <span
                    aria-current="page"
                    className="font-mono text-foreground"
                  >
                    {crumb.name}
                  </span>
                ) : (
                  <button
                    type="button"
                    className={`font-mono ${CRUMB}`}
                    onClick={() => openFolder(crumb.path)}
                  >
                    {crumb.name}
                  </button>
                )}
              </li>
            ))}
          </ol>
        </nav>
        {folder === "" || !writable ? null : (
          <Button
            size="sm"
            onPress={() =>
              setPendingDelete({
                kind: "folder",
                path: folder,
                files: inFolder,
              })
            }
          >
            Delete folder…
          </Button>
        )}
      </div>

      {dragging ? (
        <p className="border-2 border-dashed border-border-strong p-6 text-center text-foreground">
          Drop to upload into {folder === "" ? "the top folder" : `${folder}/`}
        </p>
      ) : null}

      <ErrorBanner error={files.error ?? upload.error} />
      {files.data?.has_more ? (
        <InfoBanner tone="warning">
          {`Showing the first ${files.data.data.length.toLocaleString("en-US")} files. Agents still reach the rest by path.`}
        </InfoBanner>
      ) : null}

      <TableScrollFrame className="min-w-0">
        <DataTable
          ariaLabel={folder === "" ? rootLabel : `Files in ${folder}/`}
          mobileLayout="cards"
          columns={columns}
          rows={rows}
          getRowKey={rowKey}
          onRowAction={onRowAction}
          isLoading={isLoading}
          emptyContent={
            folder !== ""
              ? writable
                ? "Nothing in this folder yet. Add or drop a file here."
                : "Nothing in this folder yet."
              : !shared
                ? "No files yet. Drop files here, or add a skill at skills/<name>/SKILL.md."
                : writable
                  ? "No shared files yet. Add the team's skills at skills/<name>/SKILL.md, or an AGENTS.md every member's harness reads."
                  : "No shared files yet. An owner or admin of this workspace adds them."
          }
        />
      </TableScrollFrame>

      {pending.length > 0 ? (
        <Dialog
          isOpen
          onOpenChange={(isOpen) => {
            if (!isOpen) setPending([])
          }}
          size="sm"
          title={
            replacing.length === 1
              ? `Replace ${replacing[0]?.file.name}?`
              : `Replace ${replacing.length} files?`
          }
          description="Every harness reading them gets the new version."
          actions={
            <>
              <Button onPress={() => setPending([])}>Cancel</Button>
              <Button
                variant="danger"
                onPress={() => {
                  upload.mutate(pending)
                  setPending([])
                }}
              >
                Replace
              </Button>
            </>
          }
        >
          <DialogSection>
            <ul className="font-mono text-foreground">
              {replacing.map((item) => (
                <li key={item.path}>{item.path}</li>
              ))}
            </ul>
          </DialogSection>
        </Dialog>
      ) : null}

      {creatingFolder && workspaceId !== undefined ? (
        <NewFolderDialog
          workspaceId={workspaceId}
          parent={folder}
          shared={shared}
          onCreate={(created) => {
            setCreatingFolder(false)
            openFolder(created)
          }}
          onOpenChange={setCreatingFolder}
        />
      ) : null}

      {workspaceId !== undefined && opened !== undefined ? (
        <FileEditorDialog
          key={opened}
          workspaceId={workspaceId}
          path={opened}
          folder={folder}
          folders={allFolders(files.data?.data ?? [])}
          paths={[...existing]}
          shared={shared}
          writable={writable}
          isOpen
          onOpenChange={(isOpen) => {
            if (!isOpen) setOpened(undefined)
          }}
          onDelete={() => {
            setOpened(undefined)
            setPendingDelete({ kind: "file", path: opened })
          }}
        />
      ) : null}

      <ConfirmDialog
        isOpen={pendingDelete !== undefined}
        onOpenChange={(isOpen) => {
          if (!isOpen) closeDelete()
        }}
        heading={
          pendingDelete?.kind === "folder" ? "Delete folder" : "Delete file"
        }
        body={deleteBody(pendingDelete)}
        confirmLabel="Delete permanently"
        isPending={removeFile.isPending || removeFolder.isPending}
        error={removeFile.error ?? removeFolder.error}
        onConfirm={onConfirmDelete}
      />
    </section>
  )
}
