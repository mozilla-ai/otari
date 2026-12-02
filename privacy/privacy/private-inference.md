# Private Inference

With private inference, a request is encrypted on your machine for hardware
that has proved which code it runs, and nobody on the way, Otari included, can
read it. Otari offers it through [Tinfoil](https://tinfoil.sh); to set it up,
see [Private inference with Tinfoil](https://docs.otari.ai/guides/build/private-inference-with-tinfoil).

## Why Otari is normally trusted

Otari reads every request it forwards: it picks a provider from the model,
counts tokens to bill them, runs guardrails over the prompt and calls the tools
the model asks for. So Otari, the provider and the cloud they run on can all
see your prompts and answers, and each is trusted not to keep or misuse them.
[Zero data retention](zdr.md) narrows that trust, but it is a policy about data
already seen.

## What a TEE is

A trusted execution environment (TEE) is a part of a processor that runs a
program sealed off from the rest of the machine. The chip encrypts its memory,
so the operating system, the cloud's staff and anyone with physical access see
only ciphertext. A program running in a TEE is called an enclave.

Tinfoil uses AMD's TEEs (SEV-SNP) and Intel's (TDX), and runs models on NVIDIA
GPUs in their confidential computing mode.

## What attestation proves

When an enclave starts, the processor measures the code it loads and signs that
measurement with a key only the chip holds, which AMD or Intel certified. The
report also names the keys the enclave generated. No one, Tinfoil included, can
sign a measurement the hardware did not take.

Before sending anything, Tinfoil's SDKs check three things:

1. **The report is genuine**: its signature traces back to AMD's or Intel's
   root certificate.
2. **The code is the published code**: the measurement matches the one Tinfoil
   published for its open-source code in [Sigstore](https://www.sigstore.dev), a
   public, append-only log.
3. **The keys are the enclave's**: the key the client encrypts to is the one the
   report names.

If any check fails, the client sends nothing.

## How a request travels

1. Your client checks the enclave and encrypts the request body for it. Only the
   model and a few routing fields stay readable, as headers.
2. It sends the request to Otari with your Otari key.
3. Otari applies your allow-lists and budgets to the model the header names,
   swaps your key for the deployment's Tinfoil key, and forwards the body
   unchanged.
4. Tinfoil's router, the enclave your client checked, decrypts the request and
   passes it to the enclave serving the model. Its code,
   [`tinfoilsh/confidential-model-router`](https://github.com/tinfoilsh/confidential-model-router),
   is public.
5. The answer comes back encrypted for your client, with the token counts in
   plaintext, which Otari bills on.

The enclave refuses a request whose model header differs from its body, so the
readable header cannot buy one model at another's price. Otari refuses a request
that is not encrypted, and never relays an answer that is not encrypted for the
client, apart from EHBP's own notice that the enclave's key changed, which
carries nothing private.

Every request through Otari uses one Tinfoil account, the deployment's. A shared
prompt cache could reveal through its timing that someone sent a prompt starting
the same way, so each client sends a secret of its own inside the encrypted
body, and Tinfoil keeps the cache of each secret apart.

## Two checks

Your client and Otari check the enclave independently, with the same Tinfoil
SDK:

| | Your client's check | Otari's check |
| --- | --- | --- |
| Protects | Your request: only the checked enclave can decrypt it | The deployment's Tinfoil key: only a server that proves it is the checked enclave receives it |
| Binds | The enclave's encryption key | The TLS key of the connection Otari opened |
| Record | In your client, while it runs | On each request, in **Activity** and in `GET /api/v1/usage` |

Your privacy rests on your client's check alone; Otari's record is Otari's word.
Both records name the same keys, measurement and code release, so you can
compare them rather than trust Otari's.

## Who you trust

You still trust:

- **AMD, Intel and NVIDIA**: that their chips isolate the enclave and sign only
  what they measured.
- **Tinfoil's published code**: attestation proves the enclave runs it, not that
  it is correct. It is public so that anyone can check.
- **Your client**: the library that checks the enclave and encrypts, such as
  any-llm or Tinfoil's SDK.

You no longer trust Otari, Tinfoil's operators or the cloud with your prompts
and answers.

## What Otari still sees

| Otari sees | Otari never sees |
| --- | --- |
| Your API key, user, workspace and organization | Prompts, messages and system prompts |
| The model and the enclave | Completions and reasoning |
| Request sizes, timing and status | Tool definitions, tool calls and their results |
| The output limit, the session your client names, and your client's IP address and identifying headers (such as its user agent) | |
| The size and timing of each chunk of a streamed answer | |
| Token counts and cost, including Tinfoil's charge for web searches | Web search queries and results |

## Limits

- **Metadata stays visible.** Who sent a request, when, to which model, its size
  and its tokens are readable by Otari and Tinfoil, which need them to route and
  bill it.
- **A streamed answer's shape is visible.** Each chunk is encrypted, but its size
  and arrival time are not hidden, and they follow the length of the tokens in
  it, which can hint at the answer. Where that matters, ask for the whole answer
  instead of a stream.
- **Features that read content do not run.** Guardrails, Otari's built-in tools,
  content traces and fallback to another provider need plaintext. Client-side
  tool calling works, and so does Tinfoil's web search, which runs inside the
  enclave.
- **Hardware has flaws.** TEEs have had vulnerabilities, some leaking data
  through timing. Firmware updates fix them, and Tinfoil's SDK refuses firmware
  older than a minimum it sets. A TEE makes an attack harder, not impossible.
