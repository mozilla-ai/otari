import { describe, expect, it } from "vitest"

import {
  looksLikeAddress,
  parseAddresses,
  splitRecipients,
} from "@/shared/helpers/addresses"

describe("splitRecipients", () => {
  it("takes the address out of each recipient a mail client writes", () => {
    expect(splitRecipients("Jane Doe <jane@x.com>")).toEqual(["jane@x.com"])
    expect(
      splitRecipients('"Doe, Jane" <jane@x.com>, bob@x.com; Cy <cy@x.com>'),
    ).toEqual(["jane@x.com", "bob@x.com", "cy@x.com"])
  })

  it("splits any other text as a list", () => {
    expect(splitRecipients("Jane Doe")).toEqual(["Jane", "Doe"])
    expect(splitRecipients("a@x.com b@x.com")).toEqual(["a@x.com", "b@x.com"])
  })

  it("keeps a bare address beside a bracketed one", () => {
    expect(splitRecipients("bob@x.com Jane Doe <jane@x.com>")).toEqual([
      "jane@x.com",
      "bob@x.com",
    ])
    expect(
      splitRecipients("Jane Doe <jane@x.com> bob@x.com, Cy <cy@x.com>"),
    ).toEqual(["jane@x.com", "bob@x.com", "cy@x.com"])
  })

  it.each([
    "'jane@x.com' <jane@x.com>",
    "Jane@Acme <jane@x.com>",
    "Jane (formerly jane@old.com, OldCo) <jane@x.com>",
  ])("takes the bracketed address alone from %s", (text) => {
    expect(splitRecipients(text)).toEqual(["jane@x.com"])
  })
})

describe("parseAddresses", () => {
  it("splits pasted addresses on commas, semicolons and whitespace, once each", () => {
    expect(
      parseAddresses(
        " ada@example.com, bob@example.com;\ncy@example.com  ADA@example.com,,",
      ),
    ).toEqual(["ada@example.com", "bob@example.com", "cy@example.com"])
  })
})

describe("looksLikeAddress", () => {
  it.each([
    ["ops@example.com", true],
    ["ops@mail.example.co", true],
    ["ops", false],
    ["ops@example", false],
    ["ops@@example.com", false],
    ["@example.com", false],
    ["ops@example..com", false],
    ["ops@example.com.", false],
    ["o'brien+ops@example.com", true],
    ["josé@example.com", false],
    ["ops@example.com(x.y)", false],
    ["x<ops@example.com>", false],
    ['"ops"@example.com', false],
    ["ops@example.com,ada@example.com", false],
    ["team:ops@example.com;", false],
    ["ops@[127.0.0.1]", false],
    ["ops\\x@example.com", false],
    ["ops x@example.com", false],
    ["ops\u200b@example.com", false],
    ["ops\u0000@example.com", false],
    ["=?utf-8?q?ops?=@example.com", false],
  ])("%s → %s", (address, expected) => {
    expect(looksLikeAddress(address)).toBe(expected)
  })
})
