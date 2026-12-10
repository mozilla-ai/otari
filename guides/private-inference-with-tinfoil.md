# Private inference with Tinfoil

[Tinfoil](https://tinfoil.sh) runs open models inside hardware enclaves. Through
Otari, your client encrypts each request for the enclave, and Otari
authenticates, budgets and records it without being able to read it. For what
that protects and what Otari still sees, see
[Private inference](https://docs.otari.ai/privacy/private-inference).

You need a deployment you run, a Tinfoil API key from the
[Tinfoil dashboard](https://dash.tinfoil.sh), and a client that encrypts for
the enclave: any-llm's `tinfoil` provider or Tinfoil's own SDK. A plain OpenAI
client cannot, so Otari serves no `tinfoil:` model on `/api/v1/chat/completions`,
and a catalog model id such as `openai/gpt-oss-120b` never reaches Tinfoil there,
even where Tinfoil serves it too.

## 1. Give Otari your Tinfoil key

Add a `tinfoil` provider to `config.yml`:

```yaml
providers:
  tinfoil:
    api_key: ${TINFOIL_API_KEY}
```

Every private request uses this key. Without one, a
[hosted provider](https://docs.otari.ai/self-hosting/providers/hosted-providers) for Tinfoil serves the request instead,
charged to the organization's funds. Name it `tinfoil`: the relay serves only
that name, and the provider's page then shows it as private inference.

## 2. Price each model

Give each Tinfoil model your members will use a rate, such as
`tinfoil:gpt-oss-120b`, as in [Pricing](https://docs.otari.ai/self-hosting/configuration#pricing). Otari refuses
an unpriced Tinfoil model with `402 pricing_required`, even where
`require_pricing` is off: it cannot read the request, so the budget hold is the
only bound on what one spends. A budget-exempt key may still use an unpriced
model on the deployment's own Tinfoil key, but never on a hosted provider.

Each priced model is listed in `GET /api/v1/models` as a private way to call
it, so a client that speaks the protocol, such as pi-otari, offers it without
further setup; see
[Listing private models](https://docs.otari.ai/reference/gateway/private-inference-reference#listing-private-models).

## 3. Send a request

Point your client at `/api/v1/tinfoil/`, with your Otari key as the API key.
The client still verifies the enclave itself.

With any-llm, after `pip install 'any-llm-sdk[tinfoil]>=1.56.0'`:

```python
from any_llm import AnyLLM

llm = AnyLLM.create(
    "tinfoil",
    api_key="<your-otari-key>",
    api_base="https://otari.example.com/api/v1/tinfoil/",
    attestation_bundle_url="https://atc.tinfoil.sh",
)
response = llm.completion(
    model="gpt-oss-120b",
    messages=[{"role": "user", "content": "Hello"}],
    max_tokens=1024,
)
print(response.choices[0].message.content)
```

With Tinfoil's SDK, after `pip install tinfoil`, also send the model and the
output limit as headers:

```python
from tinfoil import TinfoilAI

client = TinfoilAI(
    api_key="<your-otari-key>",
    base_url="https://otari.example.com/api/v1/tinfoil/",
    attestation_bundle_url="https://atc.tinfoil.sh",
)
response = client.chat.completions.create(
    model="gpt-oss-120b",
    messages=[{"role": "user", "content": "Hello"}],
    max_tokens=1024,
    extra_headers={"X-Tinfoil-Model": "gpt-oss-120b", "X-Tinfoil-Max-Output-Tokens": "1024"},
)
print(response.choices[0].message.content)
```

any-llm 1.56.0 and later send both headers themselves; an earlier release takes
the same `extra_headers` in `llm.completion`. Without `X-Tinfoil-Model`, Otari refuses the
request with `400`. Without `X-Tinfoil-Max-Output-Tokens`, the enclave applies
the deployment's cap, 16,384 by default, instead of the `max_tokens` in the
body; see
[Request headers](https://docs.otari.ai/reference/gateway/private-inference-reference#request-headers).

Streaming works as with any other provider. Where clients can reach only your
deployment, set `attestation_bundle_url` to
`https://otari.example.com/api/v1/tinfoil`, which serves the same bundle.

Embeddings and the Responses API travel the same way, on
`POST /api/v1/tinfoil/embeddings` and `POST /api/v1/tinfoil/responses`.
any-llm reaches both. Tinfoil's Python SDK reaches embeddings as
`client.embeddings` and the Responses API through its OpenAI client, as
`client.client.responses`. Each takes the same headers, with `X-Tinfoil-Model`
set to that request's own model.

## 4. Keep a record of the enclave

Your client's verification is what keeps the request private, and you can keep
its record:

```python
record = llm.verification_document()
print(record.enclave_host, record.hpke_public_key, record.release_digest)
```

With Tinfoil's SDK, call `client.get_verification_document()`. The SDK verifies
again when the enclave's key changes, so read the record again rather than
keeping an old copy.

Otari verifies the enclave too, and records it on each request. **Activity**
marks those requests **TEE**, and their detail shows the enclave, the code
release and when Otari verified it. To compare with your client's record, read
`enclave_attestation` from `GET /api/v1/usage`: its `hpke_public_key`,
`measurement` and `release_digest` match the record of a client that verified
the same enclave.

## Turn private inference on or off

An organization that mandates [guardrails](configure-guardrails.md) has private
inference off, because guardrails cannot run on a request Otari cannot read.
An organization **Owner** or **Admin** decides otherwise with
`PUT /api/v1/organizations/me/private-inference`:

- `{"enabled": true}` allows it despite the organization's guardrails.
- `{"enabled": false}` turns it off.
- `{"enabled": null}` returns to the default.

While it is off, the relay refuses with `403 private_inference_not_allowed`.

For each refusal and how a request is charged, see
[Private inference reference](https://docs.otari.ai/reference/gateway/private-inference-reference).
