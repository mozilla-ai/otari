# Let a workload use a key without its secret

A backend on Google Cloud (Cloud Run, GKE, Compute Engine), or behind another
OpenID Connect issuer, can authenticate as one of your API keys with the
identity token its platform already gives it. The backend then holds no Otari
secret to store, rotate or leak. Claude Code and the Anthropic SDKs support this
directly.

Everything on the key still applies: its active flag, expiry, model and tool
allow-lists, budgets and ceilings.

## Before you start

- You need to be an organization **Owner or Admin**. Members can see and delete
  the rules on their own keys, but cannot add one.
- The deployment has to offer it. If the key's actions menu has no
  **Workload identity…** item, ask whoever runs the deployment to turn it on
  (see [Workload identity on a deployment you run](https://docs.otari.ai/self-hosting/operations/workload-identity#rules-on-a-members-own-key)).
- The workload runs as an identity its platform can mint tokens for, such as a
  Google Cloud service account.

The example below runs a backend on Cloud Run as the service account
`hackbot@my-project.iam.gserviceaccount.com`, calling Otari at
`https://otari.example.com`.

## 1. Create the key

[Create a key](api-keys.md#create-a-key) with the budget, models and tools the
workload should have. You will not need its secret.

## 2. Add a rule

1. Open **API keys**, then choose **Workload identity…** from the key's actions
   menu.
2. Fill in the rule:
   - **Issuer**: who signs the token. Google Cloud's is
     `https://accounts.google.com`, which is filled in.
   - **Audience**: the audience the workload will ask its platform for. The
     gateway's URL is filled in, and works when the operator lists it in
     `federation_audiences`; otherwise ask the operator for one they list. The
     rule, the token and the refresher's `AUDIENCE` below all carry it.
   - **Service account email**, **Subject**, or both: which identity the token
     must carry. Giving both is strictest, since a service account recreated
     under the same email gets a new subject.
3. Click **Add rule**.

A Google Cloud service account's subject is its unique ID:

```bash
gcloud iam service-accounts describe hackbot@my-project.iam.gserviceaccount.com \
  --format='value(uniqueId)'
```

A rule with neither an email nor a subject is refused, since anyone with a
Google account can mint a token for any audience.

## 3. Point the workload at Otari

Click **Show setup** on the rule. The dialog shows the environment for Claude
Code or an Anthropic SDK, with the rule and your organization filled in:

```bash
unset ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN
export ANTHROPIC_BASE_URL="https://otari.example.com/api"
export ANTHROPIC_FEDERATION_RULE_ID="<the rule's id>"
export ANTHROPIC_ORGANIZATION_ID="<your organization's id>"
export ANTHROPIC_IDENTITY_TOKEN_FILE="/var/run/otari/identity-token"
claude
```

Claude Code and the SDKs exchange the identity token for a short-lived access
token at `/api/v1/oauth/token`, send that on every request, and exchange again
before it expires.

| Variable | Value |
| --- | --- |
| `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN` | Unset. Either one, when set, takes precedence over the variables below. |
| `ANTHROPIC_BASE_URL` | The gateway's URL followed by `/api`. |
| `ANTHROPIC_FEDERATION_RULE_ID` | The rule's id. The identity token must match **that** rule. |
| `ANTHROPIC_ORGANIZATION_ID` | Your organization's id. When set, it must be the key's organization. |
| `ANTHROPIC_IDENTITY_TOKEN_FILE` or `ANTHROPIC_IDENTITY_TOKEN` | The identity token, as a file path or a value. |
| `ANTHROPIC_WORKSPACE_ID`, `ANTHROPIC_SERVICE_ACCOUNT_ID` | Ignored by Otari, since the rule alone decides the key. |

A workload moving from Anthropic's own workload identity changes the base URL,
the rule id and the organization id.

### Another client

Any client can make the same exchange and send the access token where a key
would go:

```bash
curl -X POST https://otari.example.com/api/v1/oauth/token \
  -H "Content-Type: application/json" \
  -d '{
        "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
        "assertion": "'"$IDENTITY_TOKEN"'",
        "federation_rule_id": "<the rule id>"
      }'
```

The answer has `access_token` and `expires_in` (seconds). Exchange again before
it runs out.

## 4. Keep the token file fresh

Claude Code and the SDKs reread `ANTHROPIC_IDENTITY_TOKEN_FILE` at every
exchange, but on Cloud Run and Compute Engine nothing writes that file. Run a
refresher beside the workload. It asks the metadata server for a token with the
rule's audience and `format=full` (which puts the email in it), writes it
atomically to a 0600 file, and rewrites it every 30 minutes:

```python
import logging
import os
import tempfile
import threading

import google.auth.transport.requests
from google.oauth2 import id_token

AUDIENCE = "https://otari.example.com"
TOKEN_FILE = "/var/run/otari/identity-token"
REFRESH_SECONDS = 30 * 60
RETRY_SECONDS = 5 * 60

logger = logging.getLogger(__name__)


def write_token() -> None:
    # On Google Cloud this reads the metadata server's identity endpoint with format=full.
    token = id_token.fetch_id_token(google.auth.transport.requests.Request(), AUDIENCE)
    directory = os.path.dirname(TOKEN_FILE)
    os.makedirs(directory, mode=0o700, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=directory)  # created 0600
    with os.fdopen(fd, "w") as handle:
        handle.write(token)
    os.replace(temporary, TOKEN_FILE)


def refresh_forever() -> None:
    stop = threading.Event()
    delay = REFRESH_SECONDS
    while not stop.wait(delay):
        try:
            write_token()
            delay = REFRESH_SECONDS
        except Exception:
            logger.exception("refreshing the identity token failed")
            delay = RETRY_SECONDS


write_token()  # before the workload starts
refresh_forever()  # on the main thread, so a standalone refresher stays up
```

To run the refresher inside the workload's process instead, replace the last line
with `threading.Thread(target=refresh_forever, daemon=True).start()`.

On GKE, a projected service account token volume can write the file instead,
with its own refresh. The cluster's OIDC issuer signs that token rather than
Google, so give the key a rule with that issuer as **Issuer** and the token's
`system:serviceaccount:<namespace>:<name>` as **Subject**, and set the volume's
audience to one the operator lists in `federation_audiences`.

## Remove access

Delete the rule from the same dialog. The identity stops authenticating as the
key on its next request, access tokens it already holds included. Disabling or
deleting the key does the same for every rule on it.

## When an exchange is refused

| Status and error | When |
| --- | --- |
| `400 unsupported_grant_type` | The request is not the `urn:ietf:params:oauth:grant-type:jwt-bearer` grant. |
| `400 invalid_request` | The request has no `assertion` or no `federation_rule_id`. |
| `401 invalid_grant` | The identity token was refused: wrong issuer, audience, email or subject, expired, or a rule or organization that does not match. The description is the same for every case. |
| `503 temporarily_unavailable` | The issuer's signing keys could not be fetched. Retry. |
| `404` | The deployment does not offer workload identity. |

For `401`, check that the token's audience is the rule's, that it names the
rule's email or subject, and that Google issued it with `format=full` when the
rule names an email.

## Over the API

The dialog's actions are also routes under
`/api/v1/organizations/me/keys/{key_id}/federation-rules`, signed in to the
dashboard: `POST` adds a rule and returns its `id`, `GET` lists the key's rules,
and `DELETE .../{rule_id}` removes one.

## Related

- [API keys](api-keys.md)
- [Claude Code](claude-code.md)
- [Workload identity on a deployment you run](https://docs.otari.ai/self-hosting/operations/workload-identity): trusting issuers,
  how a token is checked, and the operator's own rules.
