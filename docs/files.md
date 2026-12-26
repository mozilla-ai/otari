# File uploads & document understanding

Frontier models read PDFs, office documents, and images natively; many local
and open-source models are text-only. When a request attaches a file to a model
that cannot read it, Otari extracts the file to text (and handles images as
[`vision_strategy`](#configuration) says) before the model sees the request. It decides per attachment, and does only the
work the target model needs.

## Uploading a file

```bash
curl -X POST http://localhost:8000/api/v1/files \
  -H "Otari-Key: <your-api-key>" \
  -F purpose=user_data \
  -F file=@report.pdf
# -> {"id": "file-abc123", "object": "file", "bytes": 84213, "filename": "report.pdf", ...}
```

Then reference it from a chat request. The example below uses the OpenAI chat
format; uploaded files also work with Anthropic `document` blocks and Responses
`input_file` items:

```bash
curl http://localhost:8000/api/v1/chat/completions \
  -H "Otari-Key: <your-api-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ollama:llama3",
    "messages": [
      {
        "role": "user",
        "content": [
          { "type": "text", "text": "Summarize the attached report." },
          { "type": "file", "file": { "file_id": "file-abc123" } }
        ]
      }
    ]
  }'
```

Before you use a local or self-hosted model here (for example
`ollama:llama3`), make sure Otari is configured for that backend under
`providers`: set its route (`api_base`, when needed) and any backend
credentials it expects (such as an API key or token). Otari also requires
pricing for that model key by default: add pricing, enable
`default_pricing` if it covers the model, or set `require_pricing: false` for
an intentionally unpriced backend.

You can also inline a file as a base64 `data:` URL (`file.file_data`) or send an
`image_url` block, with or without uploading first. On the Responses API a
`input_file` or `input_image` item may sit directly in `input` as well as inside
a message.

### Using the OpenAI or Anthropic SDK

The five routes (`POST`/`GET /v1/files`, `GET`/`DELETE /v1/files/{id}`,
`GET /v1/files/{id}/content`) share their paths and verbs with both vendors'
Files APIs, so either official SDK works against Otari with only its base URL
changed. The response shape follows the caller: a request carrying Anthropic's
`anthropic-version` header, which its SDK sends on every call, gets the
`FileMetadata` of Anthropic's GA Files API (`type`, `size_bytes`, `mime_type`,
`downloadable`, and RFC 3339 `created_at` and `expires_at`, with `expires_at`
`null` for a file kept indefinitely); everything else gets the OpenAI file
object (`object`, `bytes`, `purpose`, an epoch `created_at`).

Otari serves Anthropic's GA shapes only. A request whose `anthropic-beta`
header includes `files-api-2025-04-14` gets a 400, because that beta answers in
different shapes. Anthropic's Python SDK before 1.2.0, and earlier releases of
its other SDKs, send that header from `client.beta.files`, so call
`client.files` instead (see Anthropic's
[migration notes](https://platform.claude.com/docs/en/build-with-claude/files#migrate-from-files-api-2025-04-14)).

Mind the base URL: Anthropic's SDK appends `/v1` itself, so it takes
`http://localhost:8000/api`, while an OpenAI-compatible client takes
`http://localhost:8000/api/v1` (see the
[API reference](api-reference.md)).

```python
from anthropic import Anthropic

client = Anthropic(base_url="http://localhost:8000/api", api_key="<your-api-key>")
meta = client.files.upload(file=("report.pdf", open("report.pdf", "rb"), "application/pdf"))
client.files.download(meta.id)  # Otari serves every stored file's bytes back
```

Listings are cursor-paged, and each flavor pages with its own vendor's cursor.
Both take `limit` (default 100, at most 1000).

- OpenAI: `after` names the last file of the previous page, `order` is `desc`
  by default, and the page carries `has_more`, `first_id` and `last_id`.
- Anthropic: the page is `{data, next_page}`, and `next_page` goes back as
  `page` to get the next one. To read up to 100 known files in one page, name
  them with `ids[]`, which cannot be combined with `page` or `limit`; a file you
  cannot see is left out. `after_id` and `before_id` get a 400.

Unlike Anthropic, Otari leaves an expired file out of a listing.

### From the Playground

The dashboard's Playground uploads through `/api/v1/playground/files`, which
takes the dashboard session rather than an API key. A file uploaded there
belongs to the signed-in person in the workspace the switcher has selected, the
same owner a Playground completion runs as, so its `file_id` resolves in their
messages and in nobody else's. The same person's files uploaded with one of
their keys in that workspace are listed there too.

## Who can see an uploaded file

A file belongs to the user who uploaded it and to the workspace the uploading API
key belongs to. Both have to match for a request to reach it, on the listing, the
metadata, the download, the delete, and the `file_id` references resolved out of
a chat message. A user who holds keys in two workspaces reaches each
workspace's files only through that workspace's key. Anything they cannot see
answers 404, not 403, and a request that attaches a `file_id` it cannot see is
refused with a 400 that names the ID, never forwarded to the provider. That
covers every turn the request carries, so a conversation that still attaches a
deleted or expired file is refused until the client drops that block. It covers
a file block placed inside a tool result or an output too: Anthropic's
`tool_result.content`, and the `output` of a Responses `function_call_output`,
`custom_tool_call_output` or `computer_call_output`, are resolved the same way.
A `document` with a `content` source is covered wherever it stands, inside a
tool result included: every image it is built from is resolved in place, the
document stays a document, and one image the caller cannot see refuses the whole
request. Any failure refuses: a file store that cannot answer, or a payload
nested deeper than the walk reads, is refused rather than forwarded, so a
provider file ID passed back from a tool never reaches the provider.

A [service key](end-users.md) that sends `user` naming one of its end users acts
as that end user on every verb: the upload is theirs, and the listing, the
metadata, the download and the delete reach only their files. So a file uploaded
for alice is read in the requests the key sends for alice and in no one else's,
and the key downloads what alice's code execution runs wrote by naming her
again. An upload names the end user into existence as a request would; any
other verb naming one the key never used finds nothing.

The workspace comes from the key, never from a header. The master key sees
every workspace, narrowable with `GET /api/v1/files?workspace_id=<id>`, and a
master-key upload lands in the deployment's default workspace.

## Files and code execution

When a request's code runs on Otari's sandbox, because it declared the
`otari_code_execution` tool or because the
[executor](tools.md#code-execution-executor) brought a provider's own
declaration here, every uploaded file it references is also seeded into the
sandbox session's working directory, so the code the model writes can open it.

- The file keeps its own filename, reduced to its last path segment. A second
  upload with the same name is suffixed (`data.csv`, then `data-2.csv`), and the
  marker the model is given carries the name the file actually has.
- An Anthropic `container_upload` block
  (`{"type": "container_upload", "file_id": "..."}`) is for the sandbox only:
  the model is told the file is there and is not sent its contents, though
  code it runs can read the file and return them. A request
  that runs no code execution at all reads it as a document.
- A `document`, `file`, or `input_file` block with a `file_id` is both shown to
  the model (extracted or passed through as usual) and seeded.
- Where a file goes follows who runs the code, decided per attempt from the
  workspace pin, the header and the deployment default. If the first model runs
  the code itself and its fallback runs it on the sandbox, the file is copied to
  the provider for the one and seeded into the sandbox for the other.

### A file the provider's own code execution reads

A declaration the [executor](tools.md#code-execution-executor) leaves with the
provider runs in the provider's container, which reads only files that provider
holds. So Otari uploads a copy of the attached file to the provider, and the
`container_upload` block carries the provider's ID for that copy rather than
Otari's. The model still never sees the contents.

Otari's store stays the source of truth and the copy is a cache. The copy
carries an expiry, `files_provider_upload_ttl_hours` (1 hour by default, up to
the 90 days Anthropic accepts), and the provider deletes it when that passes. A
copy with time left is reused, so attaching the same file on every turn of a
conversation uploads it once. Otari asks the provider whether it still holds a
recorded copy before using it, and makes one fresh copy where the provider has
dropped it early. A lookup that fails for another reason keeps the copy in use.

A provider file ID exists only inside the account of the credential that
uploaded it, so a copy is recorded against that account, named by a digest of
the credential (never the credential itself). A request whose credential
changed (a rotated key, or an organization adding its own) makes a fresh copy.

The copy is made for each candidate as it is dispatched. A routing policy that
falls over to a model on another key sends that model a copy in its own account.
A candidate whose provider cannot hold a copy is passed over, in the policy's
order, and the request is refused when no candidate can. A candidate whose code
runs on Otari's sandbox needs no copy, so it is not passed over for that.

Each copy is recorded before it is uploaded and confirmed once the provider
holds it. Two requests copying one file at the same moment each make and record
a copy. A copy whose upload or confirmation was cut off is left unnamed for the
provider to expire, and the file sweep removes its unconfirmed row.

**A copy never outlives the file's expiry.**

- Where `files_retention_hours` is set, the copy's expiry is cut back to what
  the file itself has left, less a minute for the provider to accept the
  upload.
- A provider that reports a longer expiry than that has the copy deleted again,
  and the request is refused.
- Anthropic will not hold a file for less than an hour, so a file with less
  than an hour and a minute left cannot be copied, and a request that needs a
  new copy is refused. A copy already recorded, that the provider still holds
  and that still has time left, is reused. With `files_retention_hours: 1`
  against Anthropic, no new copy can be made; keep retention well above an
  hour where provider-side code execution is wanted.
- Deleting a file early does not reach the copy yet (see the end of this
  section).

These refuse the request rather than answering without the file, because the
request asked for code over that file:

- 400: a `file_id` this deployment does not hold, which also keeps a provider
  file ID of the caller's choosing from reaching the provider, whose files are
  scoped to the account rather than to the caller;
- 400: a file with too little left to make a copy that expires no later than it
  does, when no usable copy is already recorded;
- 400: `files_provider_upload_enabled` set to `false`, or
  `OTARI_PROVIDER_ACCOUNT_PEPPER` unset;
- 400: a routing policy with no candidate whose provider can hold a copy;
- 502: a provider that would not take the copy. A routing policy tries its next
  candidate first.

`files_provider_upload_enabled` does not decide whether a file's contents reach
the provider, which they do either way, inline in the request. It decides
whether a copy is stored in the provider's account until it expires.

OpenAI Code Interpreter on Responses accepts Otari file IDs in an automatic
container. Upload through Otari first, then use the returned ID:

```http
POST /api/v1/responses
Otari-Code-Execution: provider
Content-Type: application/json

{
  "model": "openai:gpt-4.1",
  "input": "Use Python to open data.csv and chart its values.",
  "tools": [{
    "type": "code_interpreter",
    "container": {"type": "auto", "file_ids": ["file-your-otari-upload-id"]}
  }]
}
```

Use live Otari file IDs the caller can read; raw upstream IDs are refused.
Give `file_ids` as an array of strings. An omitted or null value attaches no files.
This requires OpenAI's native executor (`provider`, or `auto` when native).
OpenAI copies expire after at most 30 days, subject to the lifetime rules above.

Anthropic's code execution uses `container_upload` blocks. Anthropic's Files
API is available on the Claude API, but unavailable on Amazon Bedrock or
Google Cloud, so those deployments refuse copying.

Deleting the Otari file before its expiry does not yet reach the copy, so the
copy stands at the provider until its own expiry, never later than the file's
would have been. Keep `files_provider_upload_ttl_hours` short where that
matters.

A file the code writes into the working directory comes back as a new stored
file owned by the same user and workspace, with purpose `code_execution_output`:

- Otari finds produced files two ways and unions them: the result block's own
  list, and a listing of the working directory after each call compared with
  the one before. A seeded input the code rewrote counts as produced.
- The model sees it in the tool result as `chart.png (file_id: file-...)` and is
  asked to pass that id on. The caller downloads it with
  `GET /v1/files/{id}/content`.
- A caller who declared Anthropic's own code tool also gets the id in the
  `code_execution_tool_result` block's `code_execution_output` entries.
- Seeding and collecting need a sandbox backend that implements the protocol's
  optional `PutFile` and `GetFile` operations; collecting a file the block does
  not name also needs `ListFiles`.
- A seed the backend refuses fails the request. An output that cannot be
  fetched is named without an id, and the run stands.

### A file the provider's own sandbox produced

A declaration the [executor](tools.md#code-execution-executor) leaves with the
provider runs in the provider's container, and the provider names each file the
code writes by an ID of its own. When the reply arrives, Otari copies each of
those files into its store and keeps the provider's ID as the file's ID. The
copy belongs to the user and workspace the request is billed to, like an
upload. So `GET /v1/files/{id}/content` serves a chart whichever sandbox drew
it, and still serves it after the provider has discarded its container. OpenAI
discards a container 20 minutes after its last use. Each file is read back with
the credential the serving provider was sent, so a file an owned endpoint
produced is read from that endpoint's account.

The ID stays the provider's so that a client sending the turn back with its
container reference still names a file the provider issued. The copy is a
stored file like any other: a listing shows its size, and a later request can
name it in a `file_id` block.

Otari copies a file before the caller sees its ID: before the reply returns,
or, on a stream, before the event that names the file is sent. The reply or
stream waits for the download, for at most `files_provider_copy_max_sec` (60
seconds by default) across the whole request. A stream keeps emitting its usual
keepalive while it waits (`streaming_keepalive_interval_ms`).

Otari skips files that exceed a copy limit, that the provider won't serve, or
that come from providers other than Anthropic or OpenAI. Their IDs stay in the
reply, and downloads return 404 while the files are absent from Otari's store.
A later event naming the same file can trigger a retry after a provider read
failure. Files that exceed an allowance stay skipped.

Gemini is the exception to keeping the provider's ID: its code returns what it
produced as bytes in the reply, with no ID at all. Otari stores each such file
under a new ID of its own and puts that ID where the bytes were. On Messages
that is a `code_execution_output` entry in the `code_execution_tool_result`, the
shape an Anthropic reply has; on Chat Completions it is a `file_id` on the
`code_execution_output` item (see [Code-execution executor](tools.md#code-execution-executor)).
The same allowances apply, and a file past them, or one the store refused, stays
in the reply as bytes. A chart the model also shows inline stays in the
message's `images` as well.

`files_output_max_files` and `files_output_max_bytes` (20 files and 64 MB by
default, the latter also bounded by `files_max_bytes`) apply once per source:
one call may store that many files from Otari's own sandbox, and one request
may copy that many from a provider's. Only the first `files_output_max_files`
files a sandbox produced are considered, and one past either limit is named
without an id rather than stored. A provider's file spends from an allowance
only once it lands; one that does not keeps its provider ID, as above. A
produced file is streamed from the sandbox into the store and never held whole.

> The reference `otari-sandbox-container` leaves the result block's
> file-reference list empty, so with it collection depends on `ListFiles`, which
> it implements. A backend that neither names nor lists a file does not have it
> collected.

#### Unavailable file warnings

For Messages and Responses, Otari reports provider-issued file IDs that lack
live storage metadata for the request's user and workspace. With the Files API
disabled, all referenced provider IDs count as unavailable. Warnings list each
ID once, in first-seen order. Otari omits the warning when the list is empty
or the lookup fails or exceeds its one-second deadline.

**Non-streaming.** Successful Messages replies and successful Responses
replies with status `completed` or `incomplete` include this header:

```http
Otari-Unavailable-Files: {"file_ids":["file_01chart"],"truncated":false}
```

If the header value exceeds 4,096 bytes, Otari keeps the longest prefix that
fits and sets `"truncated":true`. Check Files metadata for omitted IDs before
offering downloads. An `Idempotency-Key` replay returns the original warning.

**Streaming.** Send `Otari-Report-Unavailable-Files: 1` and use a raw SSE reader.
An omitted or blank value keeps the usual stream. Any other nonblank value
returns HTTP 400 before inference.

```text
event: otari.unavailable_files
data: {"type":"otari.unavailable_files","file_ids":["file_01chart"],"truncated":false}

```

On normal stream completion, this event comes immediately before
`message_stop`, `response.completed`, or `response.incomplete`. It includes
the full list and carries no sequence number, which makes the OpenAI Responses
`starting_after` resume helper incompatible with this opt-in. Wait for the
terminal event before offering attachment downloads.

## What Otari does per attachment

For each file/image block it resolves the **target model's** capabilities, then:


| Target model                                          | Documents                                  | Images                                                        |
| ----------------------------------------------------- | ------------------------------------------ | ------------------------------------------------------------- |
| **Natively capable** (e.g. Anthropic, OpenAI, GPT-4o) | forwarded unchanged                        | forwarded unchanged; an upload is inlined as an image part    |
| **Text-only** (most local models)                     | extracted to text and inlined              | captioned by a vision model / OCR, or dropped with a log line |


A natively capable model is sent an uploaded document only when it is a PDF,
because the providers' document parts take PDFs. Any other upload (Markdown,
CSV, plain text, an office document) is extracted to text for every model. A
document block the caller wrote inline is forwarded as written.

A file block (`file`, `input_file`, Anthropic's `document` or `container_upload`)
whose upload or `file_data` is a PNG, JPEG, GIF or WebP image is handled as an
image: a vision model is sent it as an image part, and a text-only model gets
what [`vision_strategy`](#configuration) gives it (a caption, OCR text, or
nothing). Any other image type is treated as a document.

Scanned/image-only PDFs (no extractable text) are rasterized page-by-page and
sent through the image path.

Gemini refuses a request past 20 MB, attachments included. Once a request's
attachments to a Gemini model would pass `files_gemini_inline_max_bytes` (16 MiB
by default, counted as sent, base64-encoded, which leaves room for the rest of
the request), Otari uploads each further one to Gemini's Files API with the key
the request is served with, a hosted provider's included, and sends a reference
to it instead of the bytes. An
upload is remembered for 47 hours, one less than Gemini keeps the file, so an
agent resending the same conversation does not upload it again. Where Gemini
refuses the upload, the request is answered with a 400 before it reaches the
provider. A request that may fall back to a provider other than Gemini is sent
as it is, since a Gemini file reference means nothing to the fallback, and so is
one to Vertex AI, which has no Files API in any-llm.

### Capability resolution

Otari must know whether the target model is natively multimodal. It uses,
in order:

1. `model_capabilities` **config override**: authoritative (see
  [Capabilities](models.md#capabilities) for its syntax).
2. **Known model exceptions** apply where the provider's flag is wrong for one
  of its models, in either direction. Otari forwards images to [Mistral 5 Flash and Nano](https://docs.mistral.ai/resources/release-notes/2026-12-17-mistral-5-nano-and-flash-public-preview)
  under both the `mistral-5-` and `mistral-5-0-` names. It reads images as text
  for `deepseek-v4-pro`, which silently ignores them, even though
  `deepseek-flash` accepts images.
3. **any-llm provider metadata**: trusted only for hosted providers.
4. **Default: extract**, safe, since a needless extraction still yields a
  correct answer while a wrong passthrough silently drops the file.

> any-llm's capability flags are set per provider *class*, so they over-report
> for text-only models served behind OpenAI-compatible servers (vLLM, llama.cpp,
> Ollama). For those, set a `model_capabilities` override to enable native
> passthrough where the served model truly supports it.

The flags are per provider for hosted providers too, so a text-only model on a
provider whose flag says images (Fireworks, Cohere) is sent the image, and the
provider refuses it. Where Otari recognizes the provider's wording for that
refusal (Cohere's and Fireworks' today), it answers a `400` with the code
`unsupported_content` and a `detail` saying the model does not accept image
content (see [Error codes](api-reference.md#error-codes)). A refusal worded
otherwise stays the provider's own `400` message, with no code. To have such a model read images
as text instead, set `supports_image: false` for it in `model_capabilities`.



## Configuration

See [config.example.yml](../config.example.yml) for the full list. Key knobs:

- `files_api_enabled` (formerly `files_enabled`, which still works and logs a
  deprecation warning), `files_backend`, `files_max_bytes`,
  `files_retention_hours`: upload storage (see [Storage backends](#storage-backends)).
- `files_workspace_max_bytes`, `files_workspace_max_files`: the most bytes and
  uploads one workspace may hold at once, counting files not yet deleted or
  expired (code-execution outputs, bounded per call above, are not counted, so
  an upload naming their purpose, `code_execution_output`, is refused with 400): 1 GB and 500 files by default, and `null` in the config file sets
  no limit. An upload past either is refused with 413 and nothing stored is
  deleted, so a workspace makes room by deleting files or waiting for them to
  expire. Usage is read before the bytes flow, so uploads running at the same
  time can each take the room that was left: N of them can together store up
  to N times that room. The limits bound the files a workspace holds, not an
  exact quota, and not physical storage: a deleted or expired file stops
  counting at once, but its bytes stay until the sweep reclaims them.
  A build that bills (otari.ai, through its billing adapter) can grant one
  member an allowance of their own instead, such as a plan's storage: that
  member's uploads are then counted across their organization's workspaces and
  held to it, and to its own per-file size, rather than to these limits. A file
  stored that way does not count toward its workspace's limits, even after the
  allowance ends; that member's later uploads count toward them again.
- `files_workspace_max_file_bytes`: the most bytes one upload held to its
  workspace's limits may have, under `files_max_bytes`; unset, `files_max_bytes`
  alone applies. A member with an allowance is held to the allowance's own
  per-file size instead, still under `files_max_bytes`, so a build can let a
  plan take larger files than everyone else.
  `files_api_enabled` turns off the `/api/v1/files` endpoints only: the sweep
  below keeps reclaiming expired and deleted files. With it off, a backend that
  cannot be built (an `s3` backend with no bucket, say) is logged at startup
  rather than stopping it, and a stored `file_id` then does not resolve and the
  sweep cannot run; with it on, the same fault stops the boot.
- `files_output_max_files`, `files_output_max_bytes`,
  `files_provider_copy_max_sec`: limits on files produced by code execution
  (see [A file the provider's own sandbox produced](#a-file-the-providers-own-sandbox-produced)).
- `files_gemini_inline_max_bytes`: the inline attachment budget for a Gemini
  request (see [What Otari does per attachment](#what-otari-does-per-attachment)).
- `files_sweep_interval_sec`: the background sweep (hourly by default, `0` to
  disable). An expired file answers 404 at once; the sweep then reclaims its
  bytes and row, along with those of deleted files and of uploads that never
  completed, and drops the rows of provider copies that expired or never
  finished. With it at `0`, a deployment that still holds any of these says so
  at startup, since nothing else reclaims them.
- `files_provider_upload_enabled` and `files_provider_upload_ttl_hours`: whether
a copy of an attached file may be stored at the provider that runs a request's
code, and how long that copy lives (see
[A file the provider's own code execution reads](#a-file-the-providers-own-code-execution-reads)).
- `OTARI_PROVIDER_ACCOUNT_PEPPER`: the key for the digest that names the provider
account a copy is in. Without it, provider copies are off whatever
`files_provider_upload_enabled` says (see
[Provider copies](configuration.md#provider-copies)).
- `vision_strategy` (`describe` | `ocr` | `off`) and `vision_describe_model`:
how images are handled for text-only models. The describe model may be a local
vision model (e.g. `ollama:qwen2-vl`) to keep captioning free.
- `model_capabilities`: per-model `supports_image` / `supports_pdf` overrides.

A file's row is written before its bytes, so an interrupted upload leaves a row
naming its blob rather than an orphaned blob. A refused upload removes both at
once; where that cleanup cannot finish, the sweep reclaims the row once it is
more than an hour old (how long an upload has to arrive). Files produced by a
sandbox or copied from a provider are recorded the same way, so nothing needs
manual reconciliation.

### Storage backends

`files_backend` chooses where the file bytes live. Their metadata stays in the
database either way.

- `local`, the default, writes under `files_local_dir`. Use it for development
  and for a single node.
- `s3` writes to `files_s3_bucket` through boto3. Use it for AWS S3 and for
  S3-compatible stores, such as the SeaweedFS below; `files_s3_endpoint_url`
  names a store that is not AWS. Credentials come from boto3's standard chain:
  environment variables, `~/.aws/credentials`, or an IAM role.
- `fsspec` writes under `files_url` through
  [fsspec](https://filesystem-spec.readthedocs.io). Use it for the stores the
  other two do not reach, such as GCS (`gcs://bucket/prefix`), Azure
  (`abfs://container/prefix`) or SFTP (`sftp://host/path`).
  `files_storage_options` holds the keyword arguments of the protocol's
  implementation. It is an optional extra, like `s3` (`uv sync --extra fsspec`
  in a checkout); install the implementation package for the protocol as well
  (`gcsfs`, `adlfs`, `s3fs`, `paramiko`). Most read their standard credential
  environment variables on their own.

`fsspec` also accepts `s3://`, but prefer `s3` for an S3 store: the published
image includes boto3 and does not include `s3fs`.

### Object storage with Docker Compose

The `object-storage` Compose profile runs
[SeaweedFS](https://github.com/seaweedfs/seaweedfs), an S3-compatible store,
with an `otari-files` bucket. Set its credentials in `.env` beside
`docker-compose.yml`. Compose gives Otari the same pair, as
`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`:

```dotenv
OTARI_S3_ACCESS_KEY=otari
OTARI_S3_SECRET_KEY=<a long random secret>
```

```bash
docker compose --profile object-storage up -d
```

Then point `config.yml` at the bucket:

```yaml
files_backend: s3
files_s3_bucket: otari-files
files_s3_endpoint_url: http://seaweedfs:8333
```

A gateway that runs on the host rather than in Compose uses
`http://localhost:8333`, with the pair exported as `AWS_ACCESS_KEY_ID` and
`AWS_SECRET_ACCESS_KEY`. With an image that adds `s3fs`, `fsspec` reaches the
same bucket with `files_url: s3://otari-files` and
`files_storage_options: { endpoint_url: "http://seaweedfs:8333" }`.

Three things to know:

- The AWS variables reach every AWS client in Otari, so Bedrock also uses
  them when its provider entry sets no credentials of its own.
- SeaweedFS's filer API answers on port 8888 without credentials, so the store
  sits on an `object-storage` network that only the otari service joins. Keep
  every other service off that network.
- `OTARI_WEB_SEARCH_ALLOW_PRIVATE_HOSTS` lets Otari call private addresses on
  a request's behalf, and the store is one of them. Leave it off in this setup.



## Dependencies

PDF text extraction and scanned-PDF rasterization use
[pypdfium2](https://github.com/pypdfium2-team/pypdfium2) (Apache-2.0), deliberately
avoiding AGPL PDF libraries since Otari is a network service. Word, PowerPoint and
Excel files (`.docx`, `.pptx`, `.xlsx`) are read with the Python standard library and
come out as Markdown: headings, list items and tables are kept, formatting is not.
HTML, Markdown, CSV, JSON and other text files are read as text. A legacy binary Office
file (`.doc`, `.ppt`, `.xls`) is not extracted. Extracted text stops at 16 MiB, a PDF is
read for its first 1,000 pages, and an Office file whose XML inflates past 256 MiB,
declares a DTD, or carries far more markup than an Office application writes is not
extracted. OCR is optional; install the `ocr` extra
(`uv sync --extra ocr` in a checkout) to enable it.

## Upgrading

### From 0.6

Two things change. `GET /api/v1/files` returns at most
100 files per page where it returned every file, so a client with more than
100 files must follow `has_more`. And the sweep now runs by default, so a
deleted file, or one past `files_retention_hours`, loses its row and bytes
within an hour where cleanup was the operator's task. Set
`files_sweep_interval_sec: 0` to keep it that way.
