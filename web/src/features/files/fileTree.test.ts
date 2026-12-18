import { describe, expect, it } from "vitest"
import type { WorkspaceFileEntry } from "@/client"
import {
  allFolders,
  cleanFolder,
  crumbsOf,
  listFolder,
  parentOf,
} from "./fileTree"

function file(path: string, updated_at = "2026-01-01"): WorkspaceFileEntry {
  return {
    path,
    id: path,
    bytes: 1,
    mime_type: "text/plain",
    created_at: updated_at,
    updated_at,
  }
}

const FILES = [
  file("skills/peteskill/SKILL.md", "2026-03-01"),
  file("AGENTS.md"),
  file("skills/review/SKILL.md", "2026-02-01"),
  file("memory/MEMORY.md"),
]

describe("listFolder", () => {
  it("lists folders first, then files, by name", () => {
    expect(listFolder(FILES, "").map((row) => row.name)).toEqual([
      "memory",
      "skills",
      "AGENTS.md",
    ])
  })

  it("counts a folder's files at any depth and keeps its latest update", () => {
    const skills = listFolder(FILES, "").find((row) => row.name === "skills")
    expect(skills).toMatchObject({
      kind: "folder",
      path: "skills",
      files: 2,
      updated_at: "2026-03-01",
    })
  })

  it("opens a nested folder", () => {
    const rows = listFolder(FILES, "skills/peteskill")
    expect(rows).toEqual([{ kind: "file", name: "SKILL.md", entry: FILES[0] }])
  })

  it("does not match a folder by name prefix alone", () => {
    expect(listFolder([file("skillset/a.md")], "skills")).toEqual([])
  })
})

describe("path helpers", () => {
  it("cleans a hand-edited folder", () => {
    expect(cleanFolder("/skills//peteskill/")).toBe("skills/peteskill")
    expect(cleanFolder("")).toBe("")
  })

  it("names the parent and the crumbs", () => {
    expect(parentOf("skills/peteskill/SKILL.md")).toBe("skills/peteskill")
    expect(parentOf("AGENTS.md")).toBe("")
    expect(crumbsOf("skills/peteskill")).toEqual([
      { name: "skills", path: "skills" },
      { name: "peteskill", path: "skills/peteskill" },
    ])
    expect(crumbsOf("")).toEqual([])
  })
})

describe("allFolders", () => {
  it("lists the top and every folder at any depth", () => {
    expect(allFolders(FILES)).toEqual([
      "",
      "memory",
      "skills",
      "skills/peteskill",
      "skills/review",
    ])
  })
})

describe("folder keepers", () => {
  it("keeps an empty folder without listing or counting its keeper", () => {
    const files = [
      file("notes/.keep"),
      file("skills/a/SKILL.md"),
      file("skills/.keep"),
    ]
    expect(listFolder(files, "")).toMatchObject([
      { kind: "folder", name: "notes", files: 0 },
      { kind: "folder", name: "skills", files: 1 },
    ])
    expect(listFolder(files, "notes")).toEqual([])
    expect(allFolders(files)).toContain("notes")
  })
})
