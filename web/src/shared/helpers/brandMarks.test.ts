import { describe, expect, it } from "vitest"
import {
  hasHarnessMark,
  hasLanguageMark,
  hasProviderMark,
  isProductMarkProvider,
} from "@/shared/helpers/brandMarkKeys"
import {
  harnessMark,
  languageMark,
  makerMark,
  providerMark,
} from "@/shared/helpers/brandMarks"

describe("providerMark", () => {
  it("resolves a provider id to geometry", () => {
    const mark = providerMark("mistral")

    expect(mark).toBeDefined()
    expect(mark?.viewBox).toBe("0 0 24 24")
    expect(mark?.shapes.length).toBeGreaterThan(0)
    expect(mark?.shapes[0]?.d).toMatch(/^[Mm]/)
  })

  it("does not resolve a key off the prototype", () => {
    // An id is an operator-chosen instance name and the config rejects only ":"
    // and "/", so these are all legal names. A bare index returns `Object` for
    // the first, which then throws when the caller reads `.shapes` from it.
    expect(providerMark("constructor")).toBeUndefined()
    expect(providerMark("toString")).toBeUndefined()
    expect(providerMark("__proto__")).toBeUndefined()
    expect(hasProviderMark("constructor")).toBe(false)
    expect(makerMark("valueOf")).toBeUndefined()
  })

  it("matches case-insensitively on a trimmed id", () => {
    // An id reaches the dashboard from a catalog row, a stored credential and a
    // model selector's prefix, and those do not agree on case or padding.
    const mark = providerMark("mistral")

    expect(providerMark(" Mistral ")).toEqual(mark)
    expect(providerMark("MISTRAL")).toEqual(mark)
  })

  it("returns undefined for an id it has no mark for", () => {
    // The ordinary case, not a fault: an operator names their own instances.
    expect(providerMark("my-local-llm")).toBeUndefined()
    expect(providerMark("")).toBeUndefined()
    // Both synthetic provider types. An API dialect is not a vendor, so a mark
    // would assert a relationship that does not exist.
    expect(providerMark("openai-compatible")).toBeUndefined()
    expect(providerMark("anthropic-compatible")).toBeUndefined()
  })

  it("gives the sibling platform ids the same mark", () => {
    // The mark names the platform vendor the credential belongs to and the name
    // carries the rest, so sharing one is intended rather than a collision.
    const azure = providerMark("azure")

    expect(providerMark("azureopenai")).toEqual(azure)
    expect(providerMark("azureanthropic")).toEqual(azure)
    expect(providerMark("vertexaianthropic")).toEqual(providerMark("vertexai"))
    expect(providerMark("llama")).toEqual(providerMark("meta"))
  })

  it("gives Bedrock its own mark and never the AWS wordmark", () => {
    // Bedrock has a product glyph, drawn with evenodd holes. SageMaker has
    // none, and the only AWS mark in the set is the lowercase wordmark,
    // unreadable at 16px, so it still tiles.
    expect(hasProviderMark("bedrock")).toBe(true)
    expect(providerMark("bedrock")?.shapes[0]?.fillRule).toBe("evenodd")
    expect(providerMark("sagemaker")).toBeUndefined()
    // The glyph names the service, not the company, so the Amazon maker row
    // keeps its tile.
    expect(makerMark("amazon")).toBeUndefined()
  })

  it("ships LM Studio as a single tone", () => {
    // Its lighter tone measures 2.67:1 on the dark ground and 2.00:1 on the
    // light one, under the 3:1 floor for a non-text graphic, so it is flattened
    // at the source rather than rendered and hoped for.
    const mark = providerMark("lmstudio")

    expect(mark?.shapes.length).toBeGreaterThan(1)
    expect(mark?.shapes.every((shape) => shape.fillOpacity === undefined)).toBe(
      true,
    )
  })

  it("keeps the Azure tones, which clear the floor", () => {
    // 5.36:1 and 3.55:1 for the lightest of them, so this one is not flattened.
    // Paired with the LM Studio case: together they pin the rule rather than the
    // outcome for one mark.
    const tones = providerMark("azure")?.shapes.map(
      (shape) => shape.fillOpacity,
    )

    expect(tones).toContain(0.5)
    expect(tones).toContain(0.75)
  })

  it("carries no color of its own", () => {
    // Marks inherit the page's text ink. Any fill baked into the data would
    // survive a retheme and break in one of the two grounds.
    const withFill = Object.values([
      "openai",
      "anthropic",
      "mistral",
      "azure",
      "lmstudio",
      "llamacpp",
    ]).filter((id) =>
      providerMark(id)?.shapes.some((shape) => /#|rgb|hsl/.test(shape.d)),
    )

    expect(withFill).toEqual([])
  })
})

describe("hasProviderMark", () => {
  it("counts a glyph and the product mark alike", () => {
    // The slot decision needs "is there a mark", and ours has no geometry in
    // this module, so asking `providerMark` alone would under-count it.
    expect(hasProviderMark("mistral")).toBe(true)
    expect(hasProviderMark("otari")).toBe(true)
    expect(hasProviderMark("mzai")).toBe(true)
    expect(hasProviderMark("otari-ai")).toBe(true)
    expect(hasProviderMark("my-local-llm")).toBe(false)
  })

  it("keeps our own ids out of the geometry table", () => {
    // Deliberate: the Otari path is written down once, in the design system.
    expect(providerMark("otari")).toBeUndefined()
    expect(isProductMarkProvider("Otari")).toBe(true)
    expect(isProductMarkProvider("openai")).toBe(false)
  })
})

describe("makerMark", () => {
  it("keys on the vendor slug, which is not the provider id", () => {
    // The three companies whose two keys disagree. A single table would have
    // missed all of them, which is why there are two.
    expect(makerMark("mistralai")).toBeDefined()
    expect(makerMark("z-ai")).toBeDefined()
    expect(makerMark("moonshotai")).toBeDefined()
    // The provider ids for the same companies resolve in the other table only.
    expect(makerMark("mistral")).toBeUndefined()
    expect(makerMark("zai")).toBeUndefined()
    expect(makerMark("moonshot")).toBeUndefined()
  })

  it("shares one declaration between a maker and its provider", () => {
    // Identity, not equality: the two tables reference one declaration, so an
    // edit to a company's art cannot reach one key and miss the other. `toEqual`
    // would pass on two copies that happen to match today.
    //
    // The pairs are derived rather than listed, so a company that stops sharing
    // fails here instead of waiting for someone to update a list. The count is
    // asserted too: without it, a table that shared nothing would pass an empty
    // loop.
    const PAIRS = [
      ["mistralai", "mistral"],
      ["moonshotai", "moonshot"],
      ["z-ai", "zai"],
      ["openai", "openai"],
      ["anthropic", "anthropic"],
      ["deepseek", "deepseek"],
      ["meta", "meta"],
      ["cohere", "cohere"],
      ["minimax", "minimax"],
      ["perplexity", "perplexity"],
      ["github", "github"],
      ["fireworks", "fireworks"],
      ["ibm", "watsonx"],
      ["google", "gemini"],
    ] as const
    const shared = PAIRS.filter(
      ([maker, provider]) =>
        makerMark(maker) !== undefined && providerMark(provider) !== undefined,
    )

    expect(shared.length).toBeGreaterThanOrEqual(10)
    for (const [maker, provider] of shared) {
      // Google is the one pair that must NOT share: the maker is the G and the
      // provider `gemini` is the sparkle.
      if (maker === "google") {
        expect(makerMark(maker)).not.toBe(providerMark(provider))
        continue
      }
      expect(makerMark(maker)).toBe(providerMark(provider))
    }
  })

  it("shares one Azure declaration across the three Azure ids", () => {
    const azure = providerMark("azure")

    expect(providerMark("azureopenai")).toBe(azure)
    expect(providerMark("azureanthropic")).toBe(azure)
    expect(providerMark("vertexaianthropic")).toBe(providerMark("vertexai"))
  })

  it("gives Google its own mark, not the Gemini sparkle", () => {
    // `gemini` is the provider and wears the sparkle; the maker is Google and
    // wears the G. They are different marks on purpose.
    expect(makerMark("google")).toBeDefined()
    expect(makerMark("google")).not.toEqual(providerMark("gemini"))
  })

  it("tiles makers that have no usable mark", () => {
    // Amazon's only company mark in the set is the aws wordmark, unreadable at these
    // steps, so it tiles like the SageMaker row. Writer has no vector mark.
    expect(makerMark("amazon")).toBeUndefined()
    expect(makerMark("writer")).toBeUndefined()
  })

  it("marks the makers this list names, and tiles the two it does not", () => {
    // Not a coverage gate, and it does not claim to be: the list below is
    // hand-typed and would drift the moment the gateway's vocabulary grows.
    // `tests/unit/test_provider_mark_coverage.py` is the gate, asserted where
    // a maker is added and against the two dicts it is added to, so a maker
    // added there fails in the change that adds it.
    //
    // What this pins is the outcome a reader of this module expects today: two
    // of the exemptions, and that everything else resolves.
    const TILED = ["amazon", "writer"]
    const SAMPLE = [
      "ai21",
      "alibaba",
      "anthropic",
      "bytedance",
      "cohere",
      "deepseek",
      "google",
      "meta",
      "microsoft",
      "minimax",
      "mistralai",
      "moonshotai",
      "nousresearch",
      "nvidia",
      "openai",
      "perplexity",
      "xai",
      "z-ai",
      ...TILED,
    ]

    expect(SAMPLE.filter((slug) => makerMark(slug) === undefined)).toEqual(
      TILED,
    )
  })
})

describe("harnessMark", () => {
  it("resolves the name a session shows its harness by", () => {
    expect(harnessMark("claude-code")?.shapes.length).toBeGreaterThan(0)
    expect(harnessMark(" Kilo-Code ")).toEqual(harnessMark("kilo-code"))
    expect(hasHarnessMark("roo-code")).toBe(true)
  })

  it("draws the harnesses known only by their User-Agent, and curl as a terminal", () => {
    for (const harness of [
      "hermes-agent",
      "openclaw",
      "oh-my-pi",
      "mistral-vibe",
      "kimi-code",
      "qwen-code",
      "github-copilot",
      "zed",
      "curl",
    ]) {
      expect(harnessMark(harness)?.shapes.length).toBeGreaterThan(0)
    }
    expect(harnessMark("curl")?.source).toBe("BsTerminalFill")
  })

  it("draws the SDK, runtime or browser a client names in place of a harness", () => {
    const sources: Record<string, string> = {
      "ai-sdk-openai-compatible": "SiVercel",
      "langchainjs-openai": "SiLangchain",
      "pydantic-ai": "SiPydantic",
      node: "SiNodedotjs",
      undici: "SiNodedotjs",
      "node-fetch": "SiNodedotjs",
      bun: "SiBun",
      mozilla: "BsGlobe2",
    }
    for (const [harness, source] of Object.entries(sources)) {
      expect(hasHarnessMark(harness)).toBe(true)
      expect(harnessMark(harness)?.source).toBe(source)
    }
    // An SDK wears its maker's mark rather than a copy of it.
    expect(hasHarnessMark("openai")).toBe(true)
    expect(harnessMark("openai")).toBe(providerMark("openai"))
    expect(harnessMark("anthropic")).toBe(providerMark("anthropic"))
  })

  it("draws an SDK under its package scope or client class name as the SDK", () => {
    for (const [alias, sdk] of [
      ["@anthropic-ai", "anthropic"],
      ["asyncopenai", "openai"],
      ["openaiclientasyncimpl", "openai"],
    ]) {
      expect(hasHarnessMark(alias)).toBe(true)
      expect(harnessMark(alias)).toBe(harnessMark(sdk))
    }
  })

  it("draws DeepSeek Harness, oh-my-pi's old name and gptel", () => {
    expect(harnessMark("deepseek-harness")).toBe(providerMark("deepseek"))
    expect(harnessMark("omp")).toBe(harnessMark("oh-my-pi"))
    expect(harnessMark("gptel")?.source).toBe("SiGnuemacs")
    for (const harness of ["deepseek-harness", "omp", "gptel"]) {
      expect(hasHarnessMark(harness)).toBe(true)
    }
  })

  it("gives Otari's own clients the product mark", () => {
    for (const harness of [
      "otari-playground",
      "otari-python",
      "otari-ts",
      "otari-go",
      "otari-rust",
      "otari-vscode",
      "otari-cli",
      "otari-hook",
    ]) {
      expect(hasHarnessMark(harness)).toBe(true)
      expect(harnessMark(harness)).toBeUndefined()
    }
  })

  it("does not give the product mark to any client that calls itself otari-", () => {
    for (const harness of [
      "otari-shim",
      "otari-gateway",
      "otari-pool",
      "otari-elixir",
    ]) {
      expect(hasHarnessMark(harness)).toBe(false)
    }
  })

  it("has no mark for a harness LobeHub does not draw, or one a client named itself", () => {
    // The caller tiles these: Crush has no mark in the source set, and any
    // other `User-Agent` product can reach a session as its harness.
    expect(harnessMark("crush")).toBeUndefined()
    expect(hasHarnessMark("my-agent")).toBe(false)
    expect(harnessMark("constructor")).toBeUndefined()
    expect(hasHarnessMark("toString")).toBe(false)
  })
})

describe("languageMark", () => {
  it("draws each language a client's headers can name", () => {
    for (const language of [
      "python",
      "javascript",
      "go",
      "java",
      "rust",
      "ruby",
    ]) {
      expect(languageMark(language)?.shapes.length).toBeGreaterThan(0)
      expect(hasLanguageMark(language)).toBe(true)
    }
    expect(languageMark(" Python ")).toEqual(languageMark("python"))
  })

  it("has no mark for a language it does not know, or a prototype key", () => {
    expect(languageMark("cobol")).toBeUndefined()
    expect(hasLanguageMark("constructor")).toBe(false)
  })
})
