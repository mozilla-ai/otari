# Otari Files

Otari Files is a folder of files that every harness, agent, application and
workflow using your Otari keys can read and write: skills, an `AGENTS.md`,
notes, PDFs, or anything else they should share. Write a file once and every
tool you point at Otari sees the same copy.

Each person has their own files in a workspace, which a colleague in the same
workspace does not see, and neither does a key that belongs to someone else.
Beside them, the workspace has **shared files** that every member and every key
in it reads: a team's skills library, one `AGENTS.md`, runbooks. Only an owner
or admin of the workspace or its organization changes them, and a key never does.
On a self-hosted deployment this is how a team gives every harness the same
skills without anything leaving its own infrastructure.

## Reach files from a harness

There are three ways in, and a harness can use more than one.

### Over MCP

Otari serves your files as an MCP server at `/api/v1/mcp/files`, authorized by
an API key with the `files:read` scope (and `files:write` to change files).
Its tools are `list_skills`, `load_skill`, `list_files`, `read_file`,
`write_file` and `delete_file`. `list_skills` and `load_skill` include the
workspace's shared skills, and where you keep a skill of the same name, yours
wins. A skill's name is its folder, so `skills/review/SKILL.md` is the skill
`review` whatever its front matter's `name` says. `list_files` and `read_file` reach the shared files with `workspace` set
to true. Writes always go to your own tree. For opencode:

```jsonc
{
  "mcp": {
    "otari-files": {
      "type": "remote",
      "url": "https://api.otari.ai/api/v1/mcp/files",
      "headers": { "Authorization": "Bearer {env:OTARI_API_KEY}" }
    }
  }
}
```

Claude Code takes the same URL and header with
`claude mcp add --transport http otari-files <url> --header "Authorization: Bearer $OTARI_API_KEY"`.

### As skills in the harness's own folder

A skill is a folder under `skills/` with a `SKILL.md` in it, as the
[Agent Skills](https://agentskills.io) format describes:

```text
skills/
  review/
    SKILL.md
    checklist.md
```

Harnesses look for skills in a folder of their own, so `otari files
sync-skills` copies every skill there:

```bash
otari files sync-skills --harness opencode
```

The workspace's shared skills are copied too, and your own skill of the same
name replaces a shared one if it has its own `SKILL.md`. Each skill is
downloaded whole before it replaces the local copy, so a skill that fails to
download stays as it was; the others still sync, and the command reports the
failures and exits nonzero. A `.keep` file, which holds an empty folder, is not
copied.

Sync only replaces a local skill folder it installed itself and that is
unchanged since, which it tracks in `.otari-skills.json` in the skills folder.
Any other folder of the same name is skipped and named; `--overwrite` replaces
it. A skill removed from Otari Files is never deleted locally: sync names the
copies it installed that are no longer there, and you remove them. `--harness` takes `opencode`, `pi`, `claude` or `codex`, `--global` picks the
harness's per-user folder over the project's, and `--dest` names any other
folder. This is the way in for a harness that does not speak MCP, such as pi.

### From the command line or any HTTP client

```bash
otari files ls skills/
otari files cat AGENTS.md
otari files put notes/today.md ./today.md
otari files rm notes/today.md
```

Each command takes `--url` and `--api-key`, or `OTARI_URL` and
`OTARI_API_KEY`; `ls` and `cat` take `--shared` to read the workspace's shared
files. The same operations are plain HTTP under `/api/v1/fs`:
`GET /api/v1/fs` lists, and `GET`, `PUT` and `DELETE /api/v1/fs/<path>` read,
write and remove one file. A `PUT` replaces whatever was at the path. The two
reads take `?shared=true` for the shared files, which a key never writes.

A listing returns at most `limit` files (1,000 by default and at most), in path
order. When more follow, its `has_more` is true and `next_cursor` names the
last path on the page; pass that back as `?cursor=` for the next page. `otari
files ls` follows every page.

## Paths and limits

- A path is relative, uses `/` between folders, and has no empty, `.` or `..`
  segment. A leading `/` is dropped. A path is at most 1,024 bytes of UTF-8,
  and a folder or file name at most 255 characters.
- Any file type may be stored. A file is shown as text only when its type is
  text (Markdown, JSON, YAML, code) and its bytes are UTF-8.
- One file may be as large as the deployment's `files_max_bytes`
  ([Configuration](files.md#configuration)). A listing returns at most 1,000
  files per page.
- Files count against their workspace's storage limit
  (`files_workspace_max_bytes` and `files_workspace_max_files`), and unlike
  other uploads they never expire. Rewriting a file at its path is allowed even
  when the workspace is full, as long as the new version fits.
- Rewriting or moving a file keeps its creation time. The bytes of the version
  it replaced, or of a file or folder you delete, are removed as soon as the
  change is saved; if that fails, the sweep that reclaims other deleted files
  removes them later.
- Two writes to one path at the same moment do not fail: the one saved last
  is the file served. A write that keeps colliding answers 409, and trying it
  again succeeds.
