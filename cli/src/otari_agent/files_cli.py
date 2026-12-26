"""`otari files`: read and write Otari Files, and sync its skills into a harness's skills folder."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote

import click

# Where each harness looks for Agent Skills, per project and per user.
_HARNESS_SKILL_DIRS: dict[str, tuple[str, str]] = {
    "opencode": (".opencode/skills", "~/.config/opencode/skills"),
    "pi": (".pi/skills", "~/.pi/agent/skills"),
    "claude": (".claude/skills", "~/.claude/skills"),
    "codex": (".agents/skills", "~/.codex/skills"),
}
_SKILLS_PREFIX = "skills/"
# Holds an empty folder in the tree; a harness has no use for it.
_FOLDER_KEEPER = ".keep"
_SKILL_FILE = "SKILL.md"
# Records, in the skills folder, a digest of each skill as sync last installed it.
_MANIFEST = ".otari-skills.json"


class _Client:
    def __init__(self, url: str, api_key: str | None) -> None:
        if not api_key:
            raise click.UsageError("Pass --api-key, or set OTARI_API_KEY.")
        import httpx

        self._httpx = httpx
        self._client = httpx.Client(
            base_url=f"{url.rstrip('/')}/api/v1",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=60.0,
        )

    def _send(self, method: str, url: str, **kwargs: Any) -> Any:
        try:
            response = self._client.request(method, url, **kwargs)
        except self._httpx.HTTPError as exc:
            raise click.ClickException(f"request to Otari failed: {exc}") from exc
        return self._check(response)

    def _check(self, response: Any) -> Any:
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise click.ClickException(f"{response.status_code}: {detail}")
        return response

    def tree(self, prefix: str = "", *, shared: bool = False) -> list[dict[str, Any]]:
        """Every file under ``prefix``, following the listing page by page."""
        params: dict[str, str] = {"prefix": prefix} if prefix else {}
        if shared:
            params["shared"] = "true"
        entries: list[dict[str, Any]] = []
        while True:
            page = self._send("GET", "/fs", params=params).json()
            entries.extend(page["data"])
            cursor = page.get("next_cursor")
            if not page.get("has_more") or not cursor:
                return entries
            params["cursor"] = cursor

    def read(self, path: str, *, shared: bool = False) -> bytes:
        params = {"shared": "true"} if shared else {}
        content: bytes = self._send("GET", f"/fs/{quote(path, safe='/')}", params=params).content
        return content

    def write(self, path: str, data: bytes) -> dict[str, Any]:
        entry: dict[str, Any] = self._send("PUT", f"/fs/{quote(path, safe='/')}", content=data).json()
        return entry

    def delete(self, path: str) -> None:
        self._send("DELETE", f"/fs/{quote(path, safe='/')}")


def _skill_of(path: str) -> str | None:
    """The skill folder a path under ``skills/`` sits in, or None for a file directly under ``skills/``."""
    folder, separator, _ = path[len(_SKILLS_PREFIX) :].partition("/")
    return folder if separator else None


def _within(root: Path, relative: str) -> Path:
    """``root / relative``, refusing a path that resolves outside ``root``."""
    target = (root / relative).resolve()
    if target == root or not target.is_relative_to(root):
        raise click.ClickException(f"refusing to write outside {root}: {relative}")
    return target


def _digest(folder: Path) -> str:
    """One hash over every file in ``folder``, by relative path and content."""
    digest = hashlib.sha256()
    for local in sorted(p for p in folder.rglob("*") if p.is_file()):
        digest.update(local.relative_to(folder).as_posix().encode())
        digest.update(hashlib.sha256(local.read_bytes()).digest())
    return digest.hexdigest()


def _read_manifest(root: Path) -> dict[str, str]:
    try:
        installed = json.loads((root / _MANIFEST).read_text())["skills"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return {str(skill): str(digest) for skill, digest in installed.items()} if isinstance(installed, dict) else {}


def _write_manifest(root: Path, installed: dict[str, str]) -> None:
    staged = root / f"{_MANIFEST}.{uuid.uuid4().hex}"
    staged.write_text(json.dumps({"skills": dict(sorted(installed.items()))}, indent=2) + "\n")
    os.replace(staged, root / _MANIFEST)


def _skill_folder(root: Path, skill: str) -> Path:
    """The folder ``skill`` installs to, refusing a name that is not a single folder directly in ``root``."""
    target = _within(root, skill)
    if target.parent != root:
        raise click.ClickException(f"refusing to write outside {root}: {skill}")
    return target


def _install_skill(client: _Client, root: Path, skill: str, entries: list[dict[str, Any]], *, shared: bool) -> str:
    """Download one skill into a fresh folder and put it in place of the old one, and return its digest.

    The swap is two renames, so a skill is either the old copy or the new one
    whole; a download that fails leaves the old copy as it was.
    """
    target = _skill_folder(root, skill)
    staging = Path(tempfile.mkdtemp(prefix=f".{skill}.", dir=root))
    try:
        for entry in entries:
            relative = entry["path"][len(f"{_SKILLS_PREFIX}{skill}/") :]
            local = _within(staging, relative)
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(client.read(entry["path"], shared=shared))
        digest = _digest(staging)
        _swap_into_place(staging, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return digest


def _swap_into_place(staging: Path, target: Path) -> None:
    """Rename ``staging`` to ``target``, moving whatever was there aside first and back on failure."""
    if not target.exists():
        os.replace(staging, target)
        return
    old = target.with_name(f".{target.name}.old-{uuid.uuid4().hex}")
    os.replace(target, old)
    try:
        os.replace(staging, target)
    except OSError:
        os.replace(old, target)
        raise
    shutil.rmtree(old, ignore_errors=True)


def _connection(func: Any) -> Any:
    func = click.option(
        "--api-key", envvar="OTARI_API_KEY", default=None, help="Otari API key (or set OTARI_API_KEY)."
    )(func)
    return click.option(
        "--url", envvar="OTARI_URL", default="https://api.otari.ai", show_default=True, help="Base URL of Otari."
    )(func)


@click.group(name="files")
def files_group() -> None:
    """Otari Files: your skills and files, reachable from every harness."""


_shared_option = click.option("--shared", is_flag=True, help="Read the workspace's shared files rather than your own.")


@files_group.command("ls")
@click.argument("prefix", required=False, default="")
@_shared_option
@_connection
def ls(prefix: str, shared: bool, url: str, api_key: str | None) -> None:
    """List files under PREFIX."""
    for entry in _Client(url, api_key).tree(prefix, shared=shared):
        click.echo(f"{entry['bytes']:>10}  {entry['path']}")


@files_group.command("cat")
@click.argument("path")
@_shared_option
@_connection
def cat(path: str, shared: bool, url: str, api_key: str | None) -> None:
    """Print the file at PATH."""
    sys.stdout.buffer.write(_Client(url, api_key).read(path, shared=shared))


@files_group.command("put")
@click.argument("path")
@click.argument("source", type=click.Path(exists=True, allow_dash=True, path_type=Path), default="-")
@_connection
def put(path: str, source: Path, url: str, api_key: str | None) -> None:
    """Write SOURCE (a file, a folder, or - for stdin) to PATH.

    A folder is uploaded file by file, under PATH as a prefix.
    """
    client = _Client(url, api_key)
    if str(source) == "-":
        entry = client.write(path, sys.stdin.buffer.read())
        click.echo(f"wrote {entry['path']} ({entry['bytes']} bytes)")
        return
    if source.is_dir():
        for local in sorted(p for p in source.rglob("*") if p.is_file()):
            remote = f"{path.rstrip('/')}/{local.relative_to(source).as_posix()}"
            entry = client.write(remote, local.read_bytes())
            click.echo(f"wrote {entry['path']} ({entry['bytes']} bytes)")
        return
    entry = client.write(path, source.read_bytes())
    click.echo(f"wrote {entry['path']} ({entry['bytes']} bytes)")


@files_group.command("rm")
@click.argument("path")
@_connection
def rm(path: str, url: str, api_key: str | None) -> None:
    """Delete the file at PATH."""
    _Client(url, api_key).delete(path)
    click.echo(f"deleted {path}")


@files_group.command("sync-skills")
@click.option("--harness", type=click.Choice(sorted(_HARNESS_SKILL_DIRS)), help="Harness whose skills folder to fill.")
@click.option("--global", "user_level", is_flag=True, help="Use the harness's per-user folder, not the project's.")
@click.option("--dest", type=click.Path(file_okay=False, path_type=Path), help="Write to this folder instead.")
@click.option("--overwrite", is_flag=True, help="Replace local skills sync did not install, or that were edited.")
@_connection
def sync_skills(
    harness: str | None, user_level: bool, dest: Path | None, overwrite: bool, url: str, api_key: str | None
) -> None:
    """Copy every skill in Otari Files into a harness's skills folder.

    The workspace's shared skills come too. Where you keep a skill of the same name with its own SKILL.md, yours
    is copied instead. Each skill replaces its local copy whole, once all of it has downloaded; a skill that fails
    is reported and left as it was, the rest still sync, and the command then exits nonzero.

    A local folder is replaced only if sync installed it and it is unchanged since; any other is skipped and
    named, unless --overwrite is passed. A skill removed from Otari Files is never deleted locally: sync names
    the copies it installed that are no longer upstream.
    """
    if dest is None:
        if harness is None:
            raise click.UsageError("Pass --harness or --dest.")
        project_dir, user_dir = _HARNESS_SKILL_DIRS[harness]
        dest = Path(user_dir if user_level else project_dir).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    client = _Client(url, api_key)
    skills: dict[str, tuple[list[dict[str, Any]], bool]] = {}
    # Shared first, so a skill of the same name in your own tree replaces it.
    for shared in (True, False):
        found: dict[str, list[dict[str, Any]]] = {}
        for entry in client.tree(_SKILLS_PREFIX, shared=shared):
            skill = _skill_of(entry["path"])
            if skill is None or entry["path"].rsplit("/", 1)[-1] == _FOLDER_KEEPER:
                continue
            found.setdefault(skill, []).append(entry)
        for skill, entries in found.items():
            # A personal folder that is not a skill must not hide a shared one that is.
            if skill in skills and not any(e["path"] == f"{_SKILLS_PREFIX}{skill}/{_SKILL_FILE}" for e in entries):
                continue
            skills[skill] = (entries, shared)
    installed = _read_manifest(root)
    count = 0
    synced = 0
    failed: list[str] = []
    skipped: list[str] = []
    for skill, (entries, shared) in sorted(skills.items()):
        try:
            target = _skill_folder(root, skill)
            if target.exists() and not overwrite and installed.get(skill) != _digest(target):
                skipped.append(skill)
                continue
            installed[skill] = _install_skill(client, root, skill, entries, shared=shared)
        except (click.ClickException, OSError) as exc:
            message = exc.format_message() if isinstance(exc, click.ClickException) else str(exc)
            click.echo(f"failed to sync skill {skill}: {message}", err=True)
            failed.append(skill)
            continue
        count += len(entries)
        synced += 1
    stale = sorted(skill for skill in installed if skill not in skills and (root / skill).is_dir())
    _write_manifest(root, {skill: digest for skill, digest in installed.items() if (root / skill).is_dir()})
    click.echo(f"synced {count} file(s) in {synced} skill(s) into {root}")
    if skipped:
        click.echo(
            f"skipped {len(skipped)} local skill(s) sync did not install or that were edited: {', '.join(skipped)}"
            " (pass --overwrite to replace them)",
            err=True,
        )
    if stale:
        click.echo(f"no longer in Otari Files, left in place: {', '.join(stale)}", err=True)
    if failed:
        raise click.ClickException(f"{len(failed)} skill(s) failed to sync: {', '.join(failed)}")
