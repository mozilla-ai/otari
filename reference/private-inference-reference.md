# Private inference reference

The rules of Otari's Tinfoil relay: its endpoints, the headers it reads, how a
request is held and charged, the attestation it records, and what each refusal
means. [Private inference with Tinfoil](https://docs.otari.ai/guides/build/private-inference-with-tinfoil) sets
it up, and [Private inference](https://docs.otari.ai/privacy/private-inference) explains what it
protects.

## Endpoints

| Endpoint | Auth | What it does |
| --- | --- | --- |
| `POST /api/v1/tinfoil/chat/completions` | Otari API key | Relays an encrypted chat completion. |
| `POST /api/v1/tinfoil/responses` | Otari API key | Relays an encrypted Responses API request. |
| `POST /api/v1/tinfoil/embeddings` | Otari API key | Relays an encrypted embeddings request. |
| `GET /api/v1/tinfoil/attestation` | None | Returns Tinfoil's attestation bundle for its default router. |
| `POST /api/v1/tinfoil/attestation` | None | Returns the bundle for the router or repository the JSON body names (`enclaveUrl`, `repo`). |

An attestation bundle is public and verified by the client, so serving one needs
no key. Only routers Tinfoil publishes and the repository
`tinfoilsh/confidential-model-router` may be asked about, and answers are cached
for 10 seconds.

## Listing private models

`GET /api/v1/models` describes each model by an offering a plain request can
use, and lists its private offerings in `private_inference`:

```json
{
  "id": "openai/gpt-oss-120b",
  "private_inference": [
    {
      "selector": "tinfoil:gpt-oss-120b",
      "provider": "tinfoil",
      "protocol": "ehbp",
      "relay": "/api/v1/tinfoil/",
      "model": "gpt-oss-120b",
      "pricing": { "input_price_per_million": 0.1, "output_price_per_million": 0.5 }
    }
  ]
}
```

| Field | Meaning |
| --- | --- |
| `selector` | The offering, as `tinfoil:<model>`. |
| `provider` | The private provider. |
| `protocol` | How the client verifies the enclave and encrypts: `ehbp` for Tinfoil. |
| `relay` | Where the client sends the encrypted request. |
| `model` | The model as the provider names it, which `X-Tinfoil-Model` carries. |
| `pricing` | The offering's price, which can differ from the model's. |

A model only private offerings serve is marked `"private_only": true`, so a
client knows a plain request for it fails. Private offerings are listed only
where the caller's organization allows private inference, and a Tinfoil
provider under another name than `tinfoil` is listed nowhere, since the relay
cannot reach it.

The model's card, `GET /api/v1/catalog/models/{model_id}`, marks each private
offering with the same `private_inference` object, and a hosted provider reports
`"private_inference": true` where it serves this way. Both follow from the
provider and are not settings.

## Request headers

| Header | Required | Meaning |
| --- | --- | --- |
| `Ehbp-Encapsulated-Key` | Yes | Marks the body as encrypted for the enclave: 64 lowercase hex characters. The client's SDK sets it. |
| `X-Tinfoil-Model` | Yes | The model, which Otari prices and allow-lists. The enclave refuses a request whose body names another model. |
| `X-Tinfoil-Enclave-Url` | Yes | The enclave the client verified: `https://inference.tinfoil.sh` or `https://router-<n>.tinfoil.sh`. The client's SDK sets it, and Otari does not send it on. |
| `X-Tinfoil-Max-Output-Tokens` | No | The output limit, a positive integer. Otari sends the lower of this and `tinfoil_max_output_tokens` (16,384 by default), or that setting when it is absent. |
| `Otari-Conversation-Id` | No | The session the request belongs to, as on Otari's other endpoints. Otari writes it on the request's usage row, so **Activity** can show a session's requests together. Where `trace_capture_enabled` is on, the session also appears in **Sessions**, and its trace records each request's timing, tokens and cost, never its content. |

The enclave enforces `X-Tinfoil-Max-Output-Tokens` in place of the `max_tokens`
inside the body, so a lower limit set only in the body does not apply. Otari also
sends `X-Tinfoil-Completion-Count: 1`, which the enclave applies in place of `n`,
so a request gets one completion.

Otari replaces your Otari key with the deployment's Tinfoil key, and answers
with the enclave's `Content-Type` and `Ehbp-Response-Nonce`, its own
`Otari-Request-ID`, and rate limit headers.

## Holds and settlement

Before sending, Otari holds the request's worst case, in dollars and tokens:

- **Input**: one token per byte of the encrypted body, which no prompt exceeds.
- **Output**: the output limit Otari sends, at most `tinfoil_max_output_tokens`. An
  embeddings request holds no output, since it generates none.

The body may be up to `tinfoil_max_request_bytes`, 8 MiB by default: room for a
1M-token prompt and a few images. The [Tinfoil settings](https://docs.otari.ai/self-hosting/configuration)
also set how long the relay waits on an enclave.

The request then settles on the usage Tinfoil reports, at your rate for the
model, or at the cost Tinfoil reports where you set none. A request that used
Tinfoil's web search is also charged one `tinfoil:web_search`, which Tinfoil
bills once per request however many searches the model ran, and which the row
lists as a tool charge. It is priced as
[searches a provider runs itself](tools.md#searches-a-provider-runs-itself) are,
at $0.05 with `default_pricing` on. Where nothing prices it, the request is
charged at least the cost Tinfoil reports, which is the only place Tinfoil
counts its searches.

On a [hosted provider](https://docs.otari.ai/self-hosting/providers/hosted-providers), the organization's funds are checked
before sending, and whatever the request is charged is charged to them once. A
[budget-exempt key](https://docs.otari.ai/guides/control/api-keys) may use an unpriced model and is recorded at
Tinfoil's cost, except on a hosted provider, where every model needs a rate.

Where the reported usage cannot settle a request:

| Outcome | Charged |
| --- | --- |
| A refusal (`4xx`) with no usage | Nothing |
| A server error not encrypted to the client: the request was never decrypted | Nothing |
| A server error encrypted to the client, with no usage: the model may have run | The whole hold |
| A stream the client disconnected from, whose usage did not arrive within `tinfoil_usage_grace_seconds` | The whole hold |
| A response still running when its hold was due to expire | The whole hold |
| An answer lost after the enclave received the request | The whole hold |
| Usage reported for another model than the one admitted | The whole hold |

The hold bounds a plain request. Tinfoil's
[web search](https://docs.tinfoil.sh/guides/web-search) runs more model calls
and charges for searches, so such a request can cost more than its hold, and is
still charged its tokens and its search.

## The enclave attestation record

Before a request is sent, Otari checks that the TLS key the server presented is
the one an attestation it verified names. It verifies each router at most an
hour before use, and again when the router presents a new key. A request that
fails the check is not sent.

`GET /api/v1/usage` returns the attestation as `enclave_attestation`, on each
request whose answer came back encrypted to the client, since only that proves
the enclave received an encrypted request. **Activity** marks those requests
**TEE**. In **Traces**, a session's tree marks them **TEE** too, **At a glance**
counts them, and the sessions list marks a session that has one. A session
detail reads at most its earliest 5,000 spans and says when it was cut, so a
private request past that point is marked in the sessions list but not in the
tree or **At a glance**.

| Field | Meaning |
| --- | --- |
| `host` | The enclave's host. |
| `tls_public_key` | SHA-256 of the enclave's TLS public key. |
| `hpke_public_key` | The key the client encrypted the request to. |
| `measurement_type` | Tinfoil's name for the hardware platform's report (AMD SEV-SNP or Intel TDX). |
| `measurement` | The enclave's measurement, which matched the code's. |
| `release_digest` | The digest of the code release, searchable on [Sigstore](https://search.sigstore.dev). |
| `release_tag` | The release's tag, where Tinfoil gives one. |
| `config_repo` | The repository the code was checked against. |
| `verified_at` | When Otari verified the attestation, in UTC. |
| `verifier` | The software that verified it, and its version. |

## Errors

| Status | Cause |
| --- | --- |
| `400` | The body is not encrypted for the enclave, a required header is missing or invalid, or the model is not one the deployment serves on Tinfoil. The `detail` says which. |
| `401` | The Otari API key is missing or not valid. |
| `402 pricing_required` | The model has no rate. A budget-exempt key is spared on the deployment's own Tinfoil key, never on a hosted provider. |
| `402 insufficient_funds` | The request is served on a hosted provider and the organization has no funds. |
| `403 private_inference_not_allowed` | The organization has private inference off. |
| `403 model_not_allowed` | The API key's allow-list does not include `tinfoil:<model>`. |
| `403 budget_exceeded` | A budget the request counts against has no room for its hold. |
| `404` | The path is not one of the three the relay serves. |
| `413` | The body is larger than `tinfoil_max_request_bytes`. |
| `422` | The enclave's key changed. Tinfoil's SDK verifies again and retries. |
| `424 provider_credential_rejected` | Tinfoil refused the deployment's Tinfoil key. |
| `429` | Otari's rate limit, the organization's concurrency limit on a hosted provider, or Tinfoil's. A refusal from Tinfoil relays its `Retry-After`. |
| `502` | Otari could not reach the enclave or verify its attestation, or Tinfoil answered without encrypting to the client, which Otari never relays. |
| `503` | The organization's funds could not be checked for a request on a hosted provider. |
| `504` | The enclave received the request and its answer never arrived. |
| Any other `5xx` | The enclave failed while serving the request. |

A refusal from the enclave itself comes back encrypted, so only the client can
read its reason. Otari records the status and notes that the reason is sealed to
the client.
