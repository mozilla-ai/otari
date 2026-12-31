// Reviewed explanations of provider errors, looked up when a span is read: no
// model is called. Each entry says what went wrong and exactly one next step.
// The first entry whose every given field matches wins, so the specific
// entries come before the general ones. `{provider}` and `{model}` fill in
// from the span, and a named group of `message` fills in by its name.
// A new entry goes above any broader one it overlaps, with its provider's own
// message added to errorCatalog.test.ts.

export interface CatalogEntry {
  id: string
  /** any-llm provider ids; any provider when absent. */
  provider?: readonly string[]
  status?: readonly number[]
  /** The `Otari-Error-Code` the call carried. */
  code?: readonly string[]
  /** Read against the provider's own message. */
  message?: RegExp
  explanation: string
  next: string
}

export interface CatalogInput {
  provider: string | null
  /** The provider's name as the dashboard writes it. */
  providerName: string
  model: string | null
  status: number | null
  code: string | null
  message: string
}

export interface CatalogMatch {
  id: string
  explanation: string
  next: string
  /** Matched on the status alone, so it knows no more than the status says. */
  isGeneric: boolean
}

const FALL_BACK =
  "Add another provider for {model} in Routing, so Otari can fall back."

export const ERROR_CATALOG: readonly CatalogEntry[] = [
  // Parameters and request shape.
  {
    id: "tool-type-unsupported",
    message: /tool type '(?<tool>[^']+)' is not supported/i,
    explanation: "{provider} can't run the {tool} tool for {model}.",
    next: "Drop the {tool} tool from your agent's request.",
  },
  {
    id: "max-tokens-use-max-completion-tokens",
    message: /'max_tokens' is not supported.*max_completion_tokens/i,
    explanation:
      "{model} takes its output limit as max_completion_tokens, not max_tokens.",
    next: "Send max_completion_tokens instead of max_tokens.",
  },
  {
    id: "parameter-unsupported-openai",
    message: /Unsupported parameter: '(?<param>[^']+)'/i,
    explanation: "{model} doesn't accept the {param} parameter.",
    next: "Remove {param} from your agent's request.",
  },
  {
    id: "value-unsupported-openai",
    message: /Unsupported value: '(?<param>[^']+)'/i,
    explanation:
      "{model} doesn't accept the value this request set for {param}.",
    next: "Remove {param} from your agent's request, so the model uses its default.",
  },
  {
    id: "extra-inputs-not-permitted",
    message: /(?<param>[\w.]+): Extra inputs are not permitted/i,
    explanation: "{provider} doesn't recognize the {param} field.",
    next: "Remove {param} from your agent's request.",
  },
  {
    id: "temperature-while-reasoning",
    message:
      /temperature.*(?:thinking|reasoning)|(?:thinking|reasoning).*temperature/i,
    explanation:
      "{model} only accepts its default temperature while it reasons.",
    next: "Remove temperature from your agent's request.",
  },
  {
    id: "thinking-budget-over-max-tokens",
    message:
      /budget_tokens.{0,80}(?:less than|smaller than|below|must be <|exceeds?|greater than|>=?).{0,30}max_tokens|max_tokens.{0,30}must be greater than.{0,30}budget_tokens/i,
    explanation: "The thinking budget has to be smaller than max_tokens.",
    next: "Lower the thinking budget below max_tokens.",
  },
  {
    id: "context-overflow-with-output",
    message: /exceed context limit/i,
    explanation:
      "The request's input plus the output it asked for was longer than {model}'s context window.",
    next: "Compact or shorten the conversation, then send it again.",
  },
  {
    id: "max-tokens-over-model-limit",
    message:
      /max_tokens.*(?:too large|exceeds|maximum allowed|must be less than|> \d+)/i,
    explanation:
      "The request asked for more output tokens than {model} can write.",
    next: "Lower max_tokens in your agent's settings.",
  },
  {
    id: "invalid-tool-schema",
    message: /Invalid schema for function '(?<tool>[\w-]{1,64})'/i,
    explanation:
      "The {tool} tool's parameters do not match the schema {provider} accepts.",
    next: "Correct the parameters of the {tool} tool in your agent's request.",
  },
  {
    id: "invalid-field",
    provider: [
      "openai",
      "azureopenai",
      "mistral",
      "groq",
      "deepseek",
      "together",
      "fireworks",
    ],
    message: /Invalid '(?<param>[^']+)'/i,
    explanation: "{provider} rejected the value of {param}.",
    next: "Correct {param} in your agent's request.",
  },
  {
    id: "response-format-rejected",
    message: /response_format|json_schema/i,
    explanation:
      "{provider} rejected the response format this request asked for.",
    next: "Simplify the JSON schema in response_format to what {provider} supports.",
  },
  {
    id: "parameter-unsupported-quoted",
    message: /(?<!Unsupported value: )'(?<param>[\w.[\]-]+)' is not supported/i,
    explanation: "{provider} doesn't accept the {param} parameter for {model}.",
    next: "Remove {param} from your agent's request.",
  },
  // Conversation shape.
  {
    id: "tool-call-without-result",
    message:
      /tool_use.*without.*tool_result|tool_result.*corresponding.*tool_use|role 'tool' must be a response/i,
    explanation:
      "The conversation has a tool call with no matching result, so {provider} refused it.",
    next: "Make your agent send a result for every tool call before the next message.",
  },
  {
    id: "empty-message",
    message:
      /(?:content|message|text).{0,40}(?:must be non-empty|must not be empty|cannot be empty)/i,
    explanation:
      "A message in the conversation was empty, which {provider} refuses.",
    next: "Drop empty messages from the conversation before sending it.",
  },
  {
    id: "must-start-with-user",
    message:
      /(?:first message|conversation) must (?:start with|use|be) (?:a |the )?.?user/i,
    explanation:
      "{provider} needs the conversation to start with a user message.",
    next: "Make the first message in the request a user message.",
  },
  {
    id: "roles-must-alternate",
    message: /roles must alternate|must alternate between/i,
    explanation: "{provider} needs user and assistant messages to alternate.",
    next: "Merge consecutive messages from the same role before sending.",
  },
  // Model capabilities.
  {
    id: "no-tool-support",
    message:
      /(?:does not|doesn't|do not) support (?:tools|tool use|tool calling|function calling)/i,
    explanation: "{model} can't call tools on {provider}.",
    next: "Pick a model that supports tool use for this agent.",
  },
  {
    id: "no-image-support",
    message:
      /(?:does not|doesn't) support (?:image|images|vision)|image input is not supported/i,
    explanation: "{model} on {provider} doesn't accept images.",
    next: "Pick a model that accepts images.",
  },
  {
    id: "image-too-large",
    message: /image.{0,40}(?:exceeds|too large)/i,
    explanation: "An image in the request is larger than {provider} accepts.",
    next: "Send a smaller image.",
  },
  {
    id: "image-unreadable",
    message:
      /could not process image|invalid image|image.{0,20}(?:is not valid|could not be decoded)/i,
    explanation: "{provider} couldn't read an image in the request.",
    next: "Re-encode the image as PNG or JPEG.",
  },
  {
    id: "no-streaming",
    message: /stream(?:ing)? is not supported|does not support stream/i,
    explanation: "{provider} can't stream responses from {model}.",
    next: "Turn off streaming for this model in your agent.",
  },
  {
    id: "no-endpoint-supports",
    provider: ["openrouter"],
    message: /No endpoints found that support (?<feature>[^.]+)/i,
    explanation:
      "OpenRouter has no provider for {model} that supports {feature}.",
    next: "Pick a model that supports {feature}.",
  },
  {
    id: "no-allowed-providers",
    provider: ["openrouter"],
    message: /No allowed providers are available/i,
    explanation:
      "Your OpenRouter provider settings leave no provider for {model}.",
    next: "Allow more providers for {model} in your OpenRouter settings.",
  },
  // Which model, and whether it can be reached.
  {
    id: "model-retired",
    message:
      /decommissioned|no longer (?:available|supported)|has been deprecated/i,
    explanation: "{provider} has retired {model}.",
    next: "Switch your agent to a current model from Models.",
  },
  {
    id: "model-not-found",
    message: /model.{0,60}(?:not found|does not exist|is not available)/i,
    explanation: "{provider} doesn't serve a model under the name {model}.",
    next: "Copy the model's id from Models into your agent's settings.",
  },
  {
    id: "bedrock-model-access",
    provider: ["bedrock"],
    message: /AccessDeniedException|don't have access to the model/i,
    explanation:
      "The Amazon Bedrock account hasn't been granted access to {model}.",
    next: "Enable {model} under Model access in that account's Bedrock console.",
  },
  {
    id: "bedrock-needs-inference-profile",
    provider: ["bedrock"],
    message: /on-demand throughput isn.t supported/i,
    explanation:
      "Amazon Bedrock serves {model} only through an inference profile, not on demand.",
    next: "Call {model} by its cross-region inference profile id.",
  },
  {
    id: "bedrock-model-not-ready",
    provider: ["bedrock"],
    message: /ModelNotReadyException/i,
    explanation: "Amazon Bedrock is still loading {model}.",
    next: "Send the request again in a minute.",
  },
  {
    id: "bedrock-service-quota",
    provider: ["bedrock"],
    message: /ServiceQuotaExceededException/i,
    explanation:
      "This Amazon Bedrock account reached its service quota for {model}.",
    next: "Request a higher quota for {model} in the AWS Service Quotas console.",
  },
  {
    id: "region-not-served",
    message:
      /location is not supported|not available in your (?:country|region)/i,
    explanation:
      "{provider} doesn't serve requests from the region this one came from.",
    next: "Route {model} through another provider in Routing.",
  },
  {
    id: "content-filtered",
    message:
      /content (?:management )?policy|content_filter|safety (?:system|filter)|responsible ai|flagged/i,
    explanation: "{provider}'s content filter refused this request.",
    next: "Rephrase the part of the prompt the filter flagged.",
  },
  {
    id: "context-too-long-message",
    message:
      /maximum context length|context (?:length|window)|prompt is too long|input is too long|reduce the length/i,
    explanation: "The request was longer than {model} accepts.",
    next: "Compact or shorten the conversation, then send it again.",
  },
  // Capacity and quota.
  {
    id: "quota-exhausted",
    message: /insufficient_quota|exceeded your current quota/i,
    explanation: "The {provider} account behind this request is out of quota.",
    next: "Top up the {provider} account this key belongs to.",
  },
  {
    id: "bedrock-throttled",
    provider: ["bedrock"],
    message: /ThrottlingException/i,
    explanation: "Amazon Bedrock throttled this account's requests to {model}.",
    next: FALL_BACK,
  },
  {
    id: "resource-exhausted",
    message: /RESOURCE_EXHAUSTED/,
    explanation:
      "{provider} had no capacity or quota left for {model} at that moment.",
    next: FALL_BACK,
  },
  {
    id: "overloaded",
    message: /overloaded/i,
    explanation: "{provider} was overloaded and turned the request away.",
    next: FALL_BACK,
  },
  {
    id: "overloaded-status",
    status: [529],
    explanation: "{provider} was overloaded and turned the request away.",
    next: FALL_BACK,
  },
  {
    id: "rate-limited",
    status: [429],
    explanation:
      "{provider} is limiting how fast this account can send requests to {model}.",
    next: FALL_BACK,
  },
  // Errors Otari mapped from the provider's own.
  {
    id: "otari-unsupported-parameter",
    code: ["unsupported_parameter"],
    explanation: "{model} doesn't accept a parameter this request set.",
    next: "Remove the parameter the message below names from your agent's request.",
  },
  {
    id: "otari-unsupported-content",
    code: ["unsupported_content"],
    explanation:
      "{model} can't take a kind of content in this request, such as an image or a file.",
    next: "Pick a model that accepts the content your agent sends.",
  },
  {
    id: "otari-structured-output-failed",
    code: ["structured_output_failed"],
    explanation:
      "{model} didn't return output that matches the JSON schema the request asked for.",
    next: "Simplify the JSON schema the request asks for.",
  },
  {
    id: "otari-wrong-model-type",
    code: ["wrong_model_type"],
    explanation:
      "{model} isn't a model this endpoint can call, such as an embedding model sent a chat request.",
    next: "Pick a chat model for this request.",
  },
  {
    id: "otari-model-not-found",
    code: ["model_not_found", "invalid_model"],
    explanation: "No provider Otari knows serves a model named {model}.",
    next: "Copy the model's id from Models into your agent's settings.",
  },
  {
    id: "otari-stream-interrupted",
    code: ["provider_stream_interrupted"],
    explanation: "{provider} cut the response off partway through.",
    next: "Send the request again.",
  },
  // The provider's servers.
  {
    id: "timed-out",
    message: /timed? ?out|DEADLINE_EXCEEDED|ModelTimeoutException/i,
    explanation:
      "{provider} took too long to answer, and the request timed out.",
    next: "Lower max_tokens so the answer fits in the provider's time limit.",
  },
  {
    id: "gateway-timeout",
    status: [504],
    explanation:
      "{provider} took too long to answer, and the request timed out.",
    next: "Lower max_tokens so the answer fits in the provider's time limit.",
  },
  {
    id: "bad-gateway",
    status: [502],
    explanation:
      "{provider}'s servers returned a gateway error before the request reached {model}.",
    next: FALL_BACK,
  },
  {
    id: "unavailable",
    status: [503],
    explanation: "{provider} was temporarily unavailable.",
    next: FALL_BACK,
  },
  {
    id: "internal-error",
    status: [500],
    explanation: "{provider} hit an internal error while handling the request.",
    next: "Send the request again.",
  },
]

function matches(
  entry: CatalogEntry,
  input: CatalogInput,
): RegExpExecArray | true | null {
  if (
    entry.provider &&
    !(input.provider && entry.provider.includes(input.provider.toLowerCase()))
  )
    return null
  if (
    entry.status &&
    !(input.status !== null && entry.status.includes(input.status))
  )
    return null
  if (entry.code && !(input.code && entry.code.includes(input.code)))
    return null
  if (!entry.message) return true
  return entry.message.exec(input.message)
}

function fill(
  text: string,
  input: CatalogInput,
  groups: Record<string, string>,
): string {
  return text.replace(/\{(\w+)\}/g, (whole, name: string) => {
    if (name === "provider") return input.providerName
    if (name === "model") return input.model ?? "this model"
    return groups[name] ?? whole
  })
}

/** The first entry that matches the call, worded for it; null when none does. */
export function lookUpError(input: CatalogInput): CatalogMatch | null {
  for (const entry of ERROR_CATALOG) {
    const found = matches(entry, input)
    if (!found) continue
    const groups = found === true ? {} : { ...found.groups }
    // Provider prose must stay in the untrusted message, never in an instruction.
    if (
      Object.entries(groups).some(
        // A tool's own capture is this strict already, and its name may start
        // with a digit or a hyphen.
        ([name, value]) =>
          name !== "tool" && !/^[a-zA-Z_][\w.[\]-]{0,95}$/.test(value),
      )
    )
      continue
    return {
      id: entry.id,
      explanation: fill(entry.explanation, input, groups),
      next: fill(entry.next, input, groups),
      isGeneric: !entry.message && !entry.code,
    }
  }
  return null
}
