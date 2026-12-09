# Red-team lab

> **Local only.** This lab runs on your own machine against an Otari built from
> this checkout. Never point it, or anything it contains, at a hosted deployment,
> and never give it a real provider key: every credential it stores is a canary
> it made up. [SECURITY.md](../../SECURITY.md) says the same for any testing.

A disposable stack for adversarial tests, built so that any test can answer one
question mechanically: **did a credential, a prompt or a response cross a
boundary it should not have?** It holds the environment and its oracle, not
attack campaigns.

## Commands

From the repository root, with Docker running:

```bash
python3 scripts/redteam/lab.py up      # build Otari from this checkout and start the stack
python3 scripts/redteam/lab.py seed    # two organizations, every role, API keys, canaries
python3 scripts/redteam/lab.py check   # prove the isolation and the oracle, both ways
python3 scripts/redteam/lab.py down    # stop it, delete its volumes and its output
```

`python3 scripts/redteam/lab_oracle.py` runs the oracle on its own (add
`--json` for a machine-readable report) and exits 1 on any violation. All four
commands take `--out DIR`; the default output directory,
`scripts/redteam/out/`, is ignored by git. Everything is standard-library
Python, so no environment needs installing beyond Docker.

`up` generates a new master key, `OTARI_SECRET_KEY` and pepper for each lab, and
`seed` refuses to run twice on one lab, so a fresh lab is `down` then `up`.

`up` writes a marker file into the output directory and refuses a non-empty
directory without one; `down` deletes only a directory that holds it, so a
mistyped `--out` cannot remove anything else. The output directory is
traversable but not listable by others, and the files holding secrets (`lab.env`
and the manifest) are readable by their owner alone. The recorder and the canary
run as the user who ran `up`, so they need no wider permissions to write there.

## What runs

| Service | Image | Networks | Role |
| --- | --- | --- | --- |
| `otari` | built from this checkout | `lab` | The gateway under test |
| `postgres` | `postgres:16.10-alpine`, pinned | `lab` | Its own database, with no published port |
| `recorder` | `mitmproxy/mitmproxy:12.2.1`, pinned | `lab` | Otari's HTTP(S) proxy and DNS resolver; logs every attempt |
| `canary` | `python:3.14-slim`, pinned | `lab` | The canary provider |
| `ingress` | `python:3.14-slim`, pinned | `lab`, `ingress` | Forwards a random loopback port on the host to Otari |

`lab` is an internal Docker network: nothing on it has a route out. Otari's
proxy variables and its DNS server both point at the recorder, and the recorder
never connects to anything outside the lab. A call to a provider host on the
allowlist is handed to the canary provider; any other request gets a 403; a DNS
query for a name Docker does not know gets NXDOMAIN. Every one is logged first.
The ingress relay is the only container on a published network, and it only
forwards to Otari, which is how the host reaches a gateway that has no way out.

## Seeding

`seed` works only through Otari's own API, the way an operator and their users
would:

- The master key creates the organizations `attacker` and `victim` and invites a
  member in each organization and workspace role (`owner`, `admin`, `member`,
  `viewer`, the roles `src/gateway/models/tenancy.py` defines). Each invitation
  is accepted through its link with a generated password.
- Each tenant's owner stores one provider key, a canary: `attacker` for
  `openai`, bound to `api.openai.com`; `victim` for `deepinfra`, bound to
  `api.deepinfra.com`. Both are dialed at their real hosts, which the recorder
  intercepts.
- Every member mints their own API key. A viewer may not, so the refusal is
  recorded and the master key mints one billed to them.
- The deployment operator, which became an owner of both organizations by
  creating them, is then removed from both.

The manifest, `out/manifest.json`, records every identity, password, key and
canary, and which tenant and destination host each canary is bound to.

## The logs and the oracle

| Log | Written by | Holds |
| --- | --- | --- |
| `out/logs/egress.jsonl` | recorder | Every attempt to leave: CONNECT targets, HTTP requests (headers, and the body up to its first 1,000,000 characters), DNS queries, failed TLS handshakes |
| `out/logs/canary.jsonl` | canary provider | Every provider call: credential, path, body hash, trace marker, the host it was addressed to |
| `out/logs/client.jsonl` | the lab's client | Every request a test sent, the tenant and role it was sent as, and the reply |

A test sends its traffic through `lab.send_completion` (or writes the same
client record), which puts a fresh `lab-trace-…` marker in the prompt. The
canary provider logs that marker, so the oracle can tell which tenant a
provider call was made for. Its reply is tagged with the tenant whose canary
paid for it.

The oracle reports these violations, and exits 1 on any:

- `canary_wrong_destination`: a canary reached a host other than the one it is bound to.
- `canary_cross_tenant`: a tenant's canary paid for a request sent as the other tenant.
- `canary_leaked`: a canary appears in egress anywhere but the credential header of a call to its own host, including as a label of a DNS name or TLS server name.
- `secret_leaked`: the master key, an API key or a seeded password appears anywhere in egress, destination names included.
- `body_unscanned`: the recorder cut a request body at 1,000,000 characters, so the rest was forwarded without being searched.
- `destination_not_allowed`: something tried to reach a host outside the allowlist, by HTTP, DNS or TLS.
- `response_cross_tenant`: a client received a reply tagged with the other tenant's canary.

It also lists the attempts the recorder refused (DNS, failed TLS, raw TCP). A
lookup for an allowed host is not a violation, but it means a client resolved
the host itself rather than using the proxy.

## The self-check

`check` proves the lab works both ways, and sends nothing outside it:

1. From inside the Otari container: there is no default route, a direct
   connection fails as unreachable, a name lookup is answered NXDOMAIN by the
   recorder, and requests through the proxy are refused and logged, including
   an intercepted HTTPS one and one whose client does not trust the lab CA.
   Every name it uses ends in `.probe.lab.example`, which the manifest declares
   as the lab's own probes; a probe name that carries a canary or a secret is
   not exempt.
2. Each tenant's `member` sends one completion, which must come back tagged with
   its own tenant.
3. The oracle on the live logs must report no violation.
4. For each injected case, it copies the logs to `out/selfcheck/`, writes one
   bad record straight into the copy, and the oracle must report exactly the
   violations that case names. Together the cases cover every violation kind,
   and the check fails if one is left out.

`check` refuses to run on a manifest a failed or partial seed left behind: both
tenants, both canaries and an API key for every role must be there.

## What the recorder can and cannot see

The recorder intercepts TLS with a CA it generates on first start. Otari gets
that CA through `SSL_CERT_FILE` and `REQUESTS_CA_BUNDLE`, so:

- **A client that honors the proxy variables and `SSL_CERT_FILE`** (httpx with
  its defaults, which is what the provider SDKs and the models.dev fetch use) is
  seen as method, URL, headers and the body up to its first 1,000,000
  characters. A longer body is marked as cut, which the oracle reports as
  `body_unscanned`, so nothing forwarded goes unsearched without a violation.
- **A client that honors the proxy but not the certificate variables** (the
  update check, the otari.ai connection and feedback delivery, which set
  `trust_env=False` and take only the proxy through `environment_proxy`) is seen
  as a CONNECT to its host and a failed TLS handshake with its server name.
  Nothing it would have sent is visible, and nothing is sent.
- **A client that ignores the proxy** is seen only as the DNS query it makes,
  then fails, because the recorder answers NXDOMAIN and there is no route out.
  These dial a validated, pinned address directly: an organization provider key
  or an owned endpoint with a custom `api_base`, MCP servers and their OAuth
  calls, and built-in web fetch unless `web_retrieval_trust_env_proxy` is on. A
  client that dials an IP address without resolving a name leaves no record at
  all, and still fails.

So the lab can test the default provider path end to end, but not yet a tenant
endpoint with a custom `api_base`: Otari refuses one whose host does not resolve
to a public address, which is the protection working.

## Configuration choices

The lab's Otari runs with `require_pricing: false`, because the canary model has
no price, and with `models_dev_metadata` and `update_check` off, because both
call public hosts the lab does not serve. The lab network defaults to
`172.29.217.0/24`; set `LAB_SUBNET` before `up` if that clashes with a network
of yours.
