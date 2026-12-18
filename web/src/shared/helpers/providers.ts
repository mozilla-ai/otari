/**
 * Keys must be any-llm ids (`AnyLLM.get_supported_providers()`): a wrong key
 * silently never matches. Unknown ids are returned unchanged. Names only,
 * because vendor logos carry trademark terms.
 */
const PROVIDER_DISPLAY_NAMES: Readonly<Record<string, string>> = {
  anthropic: "Anthropic",
  atlascloud: "AtlasCloud",
  // Two different any-llm providers, and they must not read the same: `azure`
  // is the models Azure sells directly, `azureopenai` is Azure OpenAI. Given one
  // label they produced two identical options in the Models provider filter.
  azure: "Azure AI Foundry",
  azureanthropic: "Azure Anthropic",
  azureopenai: "Azure OpenAI",
  bedrock: "Amazon Bedrock",
  cascadia: "Cascadia",
  cerebras: "Cerebras",
  cohere: "Cohere",
  dashscope: "DashScope",
  databricks: "Databricks",
  deepinfra: "DeepInfra",
  deepseek: "DeepSeek",
  edenai: "Eden AI",
  fireworks: "Fireworks AI",
  gemini: "Google Gemini",
  github: "GitHub Models",
  groq: "Groq",
  huggingface: "Hugging Face",
  inception: "Inception",
  liner: "Liner",
  llama: "Llama API",
  llamacpp: "llama.cpp",
  llamafile: "llamafile",
  lmstudio: "LM Studio",
  meta: "Meta",
  minimax: "MiniMax",
  mistral: "Mistral AI",
  moonshot: "Moonshot AI",
  mzai: "Mozilla AI",
  nebius: "Nebius",
  neosantara: "Neosantara",
  ollama: "Ollama",
  openai: "OpenAI",
  openrouter: "OpenRouter",
  otari: "Otari",
  ovhcloud: "OVHcloud",
  perplexity: "Perplexity",
  portkey: "Portkey",
  qiniu: "Qiniu",
  requesty: "Requesty",
  sagemaker: "Amazon SageMaker",
  sambanova: "SambaNova",
  telnyx: "Telnyx",
  tinfoil: "Tinfoil",
  tokenhub: "TokenHub",
  together: "Together AI",
  typesafe: "TypeSafe",
  verda: "Verda",
  vertexai: "Vertex AI",
  vertexaianthropic: "Vertex AI Anthropic",
  vllm: "vLLM",
  voyage: "Voyage AI",
  watsonx: "IBM watsonx",
  xai: "xAI",
  zai: "Z.ai",
}

/**
 * The reader-facing name for a provider id, or the id itself when none is
 * known.
 *
 * Matching is case-insensitive on a trimmed id, because an id reaches the
 * dashboard from several places (a catalog row, a stored credential, a model
 * selector's prefix) and they do not all agree on case.
 */
export function providerDisplayName(providerId: string): string {
  return PROVIDER_DISPLAY_NAMES[providerId.trim().toLowerCase()] ?? providerId
}

/**
 * The name a provider picker shows for a catalog row.
 *
 * Our own map wins over the backend's name, which is shared across ids (`azure`
 * and `azureopenai` both arrive as "Azure", `vertexai` and `vertexaianthropic`
 * as "Vertex") and so makes two options read the same. The backend's name is
 * the fallback for an id the map does not know, and the id is the last resort,
 * which is also what the backend sends when it has no name at all.
 */
export function providerCatalogName(
  providerId: string,
  backendName: string | undefined,
): string {
  const known = providerDisplayName(providerId)
  return known !== providerId ? known : backendName || providerId
}
