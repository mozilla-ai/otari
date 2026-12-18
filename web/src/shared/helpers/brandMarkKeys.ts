/**
 * Which companies have a mark, without the geometry that draws one.
 *
 * Split from {@link brandMarks} because the two questions have different
 * costs. "Does this list need a mark slot" is asked at first paint, for every
 * row, and answering it needs ~80 short strings. "What shapes draw this mark"
 * is about 130 kB of path data that only matters once something is on screen. Held
 * together, every visitor to the Models page downloaded all of the art before
 * the page painted, for the handful of providers a deployment actually has.
 *
 * So this module stays a static import and the geometry is fetched on demand.
 * The cost of the split is that these lists can drift from the tables they
 * mirror, which is what `brandMarkKeys.test.ts` exists to prevent: it compares
 * them against the tables and fails on any difference in either direction.
 */

/** Provider ids and instance names with a mark. */
const PROVIDER_MARK_IDS: ReadonlySet<string> = new Set([
  "anthropic",
  "atlascloud",
  "azure",
  "azureanthropic",
  "azureopenai",
  "bedrock",
  "cerebras",
  "cohere",
  "dashscope",
  "databricks",
  "deepinfra",
  "deepseek",
  "fireworks",
  "gemini",
  "github",
  "gmi",
  "groq",
  "huggingface",
  "inception",
  "llama",
  "llamacpp",
  "lmstudio",
  "meta",
  "minimax",
  "mistral",
  "moonshot",
  "nebius",
  "ollama",
  "openai",
  "openrouter",
  "ovhcloud",
  "perplexity",
  "qiniu",
  "sambanova",
  "together",
  "typesafe",
  "verda",
  "vertexai",
  "vertexaianthropic",
  "vllm",
  "voyage",
  "watsonx",
  "xai",
  "zai",
])

/** Vendor slugs with a maker mark. */
const MAKER_MARK_SLUGS: ReadonlySet<string> = new Set([
  "ai21",
  "alibaba",
  "anthropic",
  "baai",
  "black-forest-labs",
  "bosonai",
  "bytedance",
  "canopylabs",
  "cartesia",
  "cohere",
  "deepseek",
  "elorian",
  "fireworks",
  "google",
  "ibm",
  "ideogram",
  "lightricks",
  "meta",
  "microsoft",
  "minimax",
  "mistralai",
  "moonshotai",
  "nousresearch",
  "nvidia",
  "openai",
  "openbmb",
  "perplexity",
  "pixverse",
  "prunaai",
  "reflection",
  "sesame",
  "stabilityai",
  "stepfun",
  "tencent",
  "xai",
  "xiaomi",
  "z-ai",
])

/** Agent harnesses, and the SDKs, runtimes and browsers shown in their place, with a mark. */
const HARNESS_MARK_IDS: ReadonlySet<string> = new Set([
  "claude-code",
  "codex",
  "opencode",
  "amp",
  "goose",
  "kilo-code",
  "pi",
  "roo-code",
  "openhands",
  "hermes-agent",
  "openclaw",
  "oh-my-pi",
  "omp",
  "deepseek-harness",
  "gptel",
  "mistral-vibe",
  "kimi-code",
  "qwen-code",
  "github-copilot",
  "zed",
  "curl",
  "openai",
  "anthropic",
  "@anthropic-ai",
  "asyncopenai",
  "openaiclientasyncimpl",
  "ai-sdk-openai-compatible",
  "langchainjs-openai",
  "pydantic-ai",
  "node",
  "undici",
  "node-fetch",
  "bun",
  "mozilla",
])

/** Client languages with a mark, by the `client_language` a session carries, and how each reads. */
const LANGUAGE_LABELS: Readonly<Record<string, string>> = {
  python: "Python",
  javascript: "JavaScript",
  go: "Go",
  java: "Java",
  rust: "Rust",
  ruby: "Ruby",
}

const LANGUAGE_MARK_IDS: ReadonlySet<string> = new Set(
  Object.keys(LANGUAGE_LABELS),
)

/**
 * The ids this deployment serves its own models under.
 *
 * They take the Otari mark, which lives in `ProductMark` rather than in the
 * geometry table: it is already written down once in the design system, and a
 * second copy would be a second place to edit when the mark moves.
 *
 * They are named for the reason every vendor is. A deployment serving its own
 * models would otherwise show a lettermark tile while every third party got a
 * logo, which is the bug this pair of modules exists to fix, pointed at us.
 * `otari-ai` is the instance **Connect otari.ai** creates
 * (`PLATFORM_PROVIDER_NAME`), whose offerings can arrive without a type.
 */

const PRODUCT_MARK_IDS: readonly string[] = ["mzai", "otari", "otari-ai"]

const normalize = (value: string): string => value.trim().toLowerCase()

/** Whether this id is one of ours, and so takes the Otari mark. */
export function isProductMarkProvider(providerId: string): boolean {
  return PRODUCT_MARK_IDS.includes(normalize(providerId))
}

/**
 * Whether a provider has any mark at all, geometry or the product mark.
 *
 * A `Set` rather than an object index, so an operator-chosen instance named
 * `constructor` or `toString` cannot resolve a key off a prototype.
 */
export function hasProviderMark(providerId: string): boolean {
  return (
    isProductMarkProvider(providerId) ||
    PROVIDER_MARK_IDS.has(normalize(providerId))
  )
}

/** The same question for a model maker, by its vendor slug. */
export function hasMakerMark(vendorSlug: string): boolean {
  return MAKER_MARK_SLUGS.has(normalize(vendorSlug))
}

/** The same question for an agent harness, by the name a session shows. */
export function hasHarnessMark(harness: string): boolean {
  return (
    isProductMarkHarness(harness) || HARNESS_MARK_IDS.has(normalize(harness))
  )
}

/**
 * Otari's own clients, which take the Otari mark: the SDKs, the VS Code
 * extension, the CLI and its hook, and the Playground. Named one by one, since
 * anyone can call a client `otari-something`, and relays do.
 */
const PRODUCT_MARK_HARNESSES: ReadonlySet<string> = new Set([
  "otari-python",
  "otari-ts",
  "otari-go",
  "otari-rust",
  "otari-vscode",
  "otari-cli",
  "otari-hook",
  "otari-playground",
])

/** Whether a client is one of Otari's own, and so takes the Otari mark. */
export function isProductMarkHarness(harness: string): boolean {
  return PRODUCT_MARK_HARNESSES.has(normalize(harness))
}

/** The same question for a client's language. */
export function hasLanguageMark(language: string): boolean {
  return LANGUAGE_MARK_IDS.has(normalize(language))
}

/** A client language as it reads, `Python` for `python`, or the value itself when unknown. */
export function languageLabel(language: string): string {
  const key = normalize(language)
  return LANGUAGE_MARK_IDS.has(key) ? LANGUAGE_LABELS[key] : language
}

/** Read by the drift gate beside this module, not by the app. */
export const MARK_KEYS_FOR_TEST = {
  providers: PROVIDER_MARK_IDS,
  makers: MAKER_MARK_SLUGS,
  harnesses: HARNESS_MARK_IDS,
  languages: LANGUAGE_MARK_IDS,
}
