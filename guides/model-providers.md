---
description: Where your models come from, Otari's hosted providers or your own provider keys, and which one each workspace uses.
---

# Model providers

Otari calls LLM providers like OpenAI, Anthropic, or Mistral with the provider access your organization has. They live at the organization level. Workspaces inherit provider access by default and can pin or disable keys per provider.

## Two ways to get provider access

### Otari's hosted providers

These are Otari's pre-provisioned keys you can use without bringing your own key material. Otari handles the upstream credential, and requests on them are paid from your organization's [balance](billing.md). On otari.ai there is nothing to add: create an API key, as in the [Quickstart](https://docs.otari.ai/getting-started/quickstart), and your requests can use them. On a gateway you run, the operator sets them up first; see [Hosted providers and BYO credentials](https://docs.otari.ai/self-hosting/providers/hosted-providers).

### Your own keys

Bring your existing provider API keys and let Otari use them on your behalf. The upstream provider bills you directly, and Otari adds no per-token routing charge. When your organization has a key of its own for a provider, Otari uses it first.

Most organizations use a mix. Hosted providers are convenient for catalog models. Your own keys are for specific accounts, contracts, or providers not in the catalog.

## Add a provider key

1. From the main dashboard, open the account menu in the bottom-left corner and choose **Settings**.
2. Under **Organization**, select **Providers**, then **Inference**.
3. Click **Add provider key** in the top-right corner.
4. Select the **Provider** from the dropdown.
5. Enter a **Name** to easily distinguish multiple keys for the same provider, such as `production`, `staging`, or `backup`.
6. Paste your **API key**.
7. For a compatible endpoint of your own, such as Synthetic or a vLLM server, enter its **API base URL**. Requests then reach this key's models by its **Request prefix**; see [Add a key for your own endpoint](#add-a-key-for-your-own-endpoint).
8. Click **Add provider key** to save it.

![The New provider key dialog, with OpenAI selected and a key named production.](assets/screenshots/manage-provider-keys-add.png)

### Add a key for your own endpoint

A key can point at a compatible endpoint other than the provider's own, such as Synthetic or a vLLM server: enter its **API base URL** when you add the key. Requests then name the key by its **Request prefix** rather than by the provider, for example `synthetic:hf:Qwen/Qwen3.8-27B`.

The prefix is made from the key's name unless you enter one, and never changes once set, because your applications send it. A [routing policy](https://docs.otari.ai/reference/gateway/routing) or an alias can name the key by it too, for example to fall over from one key on the endpoint to another. To cap the key's spend, narrow a spend ceiling to its prefix, not to the provider. A key added without a base URL cannot gain one later: add a new key instead.

The base URL comes from your organization, not from whoever runs the gateway, so it must reach public addresses only:

- A host resolving to a private, loopback, link-local, shared or reserved address is refused when the key is saved, and checked again on every request (Otari connects to the address it checked). Redirects are not followed.
- Only providers that speak the OpenAI or Anthropic API through their own SDK, such as OpenAI, Anthropic, vLLM, Groq or Together, take a base URL.

A model server on a private address is added by the gateway's operator as a [hosted provider](https://docs.otari.ai/self-hosting/providers/hosted-providers) instead.

### Add an endpoint credential

An endpoint of your own often sits behind a CDN or an identity-aware proxy, such as Fastly, Cloudflare Access or Google IAP, that wants a credential of its own before the request reaches your model server. Give the key one as well as its API key. Enter the **Endpoint credential header** the proxy expects, such as `Fastly-Key`, paste the **Endpoint credential** itself, and set the date you expect to rotate it. The field appears once the key has a base URL, since a proxy sits in front of an address you chose. That base URL has to be `https`: the credential is sent on every request to it, so a plain `http` address would put it on the wire in clear, and Otari refuses the pair.

Otari sends the header on every request it makes to that base URL, including the model listing. It is stored encrypted, shown only by its last four characters, and never returned to your applications.

The expiry date is yours to record. Otari shows it on the key and marks the key when the date is within two weeks or already past, but it never refuses a request because the date has passed: only your proxy knows whether the credential still works. Update the date when you rotate the credential.

One stored value sent as one header is the only form supported. A proxy that wants a TLS client certificate instead presents it when the connection is made, not as a header, so it cannot be configured here.

### Client arguments

A key's client arguments are the few settings its provider's SDK needs beyond the key: `timeout` and `max_retries` for every provider, plus `region_name`, `aws_access_key_id`, `aws_secret_access_key` and `aws_session_token` for Bedrock, `bill_to` for Hugging Face, `organization` and `project` for OpenAI, `api_version` for Azure OpenAI, `resource` for Azure Anthropic, `project` and `location` for Vertex AI, and `project_id` and `region` for Vertex AI Anthropic. Any other name is refused when the key is saved, and a key saved with one before is served without it.

A Vertex AI or Vertex AI Anthropic key serves nothing. Both authenticate with the gateway's own Google Cloud credentials rather than with a key, so a key of your organization's would call Google as the gateway. Ask the gateway's operator to add Vertex AI as a [hosted provider](https://docs.otari.ai/self-hosting/providers/hosted-providers) instead.

A place name a provider builds its address from is also held to the shape of a name: `region_name`, Vertex AI's `location` and Vertex AI Anthropic's `region` are lowercase letters and digits separated by single hyphens, and Azure Anthropic's `resource` is letters, digits, `.`, `_` and `-`. A project name is held to its own provider's shape: OpenAI's `project` is an id starting `proj_` and continuing in letters and digits, while Vertex AI's `project` and Vertex AI Anthropic's `project_id` are a GCP project id of 6 to 30 lowercase letters, digits and hyphens starting with a letter, optionally prefixed by a lowercase DNS domain and `:`, or a decimal project number. A value holding `/`, a space or a colon where the shape allows none is refused when the key is saved, because it would read as another host, and a key saved with one before is not served, by inference or by a model refresh.

## Set a default key per provider

If you have multiple keys for the same provider, mark one as the default so workspaces inherit it automatically.

1. On **Inference**, find the keys for the provider.
2. Open the menu at the end of the key you want workspaces to inherit, and choose **Make default provider**.

![Two OpenAI keys on the Inference page, production marked as the default.](assets/screenshots/manage-provider-keys-list.png)

Workspaces inherit the organization default per provider unless you define a different key.

## How workspaces resolve provider keys

When a workspace makes a request, Otari resolves which provider key to use in this order:

1. If the workspace has a key pinned for the provider, use that.
2. Otherwise, use the organization default key for that provider.
3. If there is no default, or the workspace has turned it off, use another of the organization's keys for that provider that the workspace has not turned off.

This means a workspace inherits everything by default but can opt out of specific keys or override defaults per provider. When the organization has no key for the provider, Otari's hosted providers can serve the request; see [The credential ladder](https://docs.otari.ai/self-hosting/providers/hosted-providers#the-credential-ladder).

## Control workspace access

Once a provider key has been added at the organization level, open the account menu and choose **Settings**, then **Workspace** → **Model & provider access** to manage provider access for the workspace selected in the switcher. An organization owner or admin can also open another workspace from **Organization** → **Workspaces** and select its **Model & provider access** tab. The page lists the keys and hosted providers the workspace can use. Click a provider to show its keys. For each key, you can:

* Leave it as it is to follow the organization.
* Turn its switch off to prevent the workspace from using that provider key.
* Select **Always use this key** from the key's **More** menu to ensure the workspace uses a specific provider key. Choose Stop always using this key in the same menu to follow the organization again.
* Use its Models control to restrict access to specific models from that provider.

A row you changed is marked Customized, and Reset in its menu returns it to the organization's settings.

![A workspace's Model & provider access, with the production and backup OpenAI keys each switched on.](assets/screenshots/manage-provider-keys-workspace.png)

**Restriction mode**, at the top of the page, chooses whether the lists below it block providers and model makers for this workspace or allow only the ones you list, on top of the organization's [filters](configure-guardrails.md#limit-model-and-provider-access). A provider blocked at either level is switched off here, with a note saying which level blocked it, and keeps the switch you had set for when it is allowed again.

**Require zero data retention**, under **Provider policy**, limits the workspace to providers declared to keep no prompts or completions; see [Zero data retention](https://docs.otari.ai/self-hosting/providers/hosted-providers#zero-data-retention). Other providers are then refused, and the workspace's model lists show only declared ones.

**Allowed data locations**, beside it, limits the workspace's hosted providers to regions declared to keep data in the countries or zones you choose; see [Data location](https://docs.otari.ai/self-hosting/providers/hosted-providers#data-location). A request is then served by the first enabled region that keeps data there and serves the request's country, and a hosted provider with no such region is refused and left out of the workspace's model lists. It applies to the deployment's hosted providers only, not to your organization's own keys.

## Rotate a provider key

Rotate a provider key by adding its replacement first. Keep the existing key active until requests succeed with the new credential. Provider keys are resolved at request time, so your application's API keys do not need changes during rotation.

Rotate a key when it has been compromised, or you suspect it has; when your organization has a periodic key rotation policy; or when you're migrating traffic to a new provider account.

1. Create a new API key in your provider's dashboard. Do not revoke the existing key yet.
2. In otari.ai, open the account menu and choose **Settings**, then **Organization** → **Providers** → **Inference**.
3. Click **Add provider key**. Select the same provider, enter a distinct **Name**, and paste the new API key.
4. Set the new key as the provider's default: choose **Make default provider** from its row's menu.
5. For each workspace that pins the old key, open its **Model & provider access** (from **Organization** → **Workspaces** for a workspace other than the selected one) and choose **Always use this key** from the new key's **More** menu.
6. Send a test request from each affected workspace. Confirm it completes successfully, and not on a fallback, in the workspace's **Traces**, on its **Requests** view.

### Remove the old key

Once requests are flowing through the new key, revoke the old key in the upstream provider dashboard.

1. Open the account menu and choose **Settings**, then **Organization** → **Providers** → **Inference**.
2. Choose **Archive** from the old provider key's menu, and confirm. An archived key can then be deleted.

Update every workspace that pins the old key before revoking it, and every workspace that has the new key switched off: switch it on or pin it there. A workspace can continue using a pinned key even after you change the organization default.

If you suspect compromise, create and assign the replacement immediately. Then revoke the exposed key with the provider.

### Rotate a key for your own endpoint

A key with its own [request prefix](#add-a-key-for-your-own-endpoint) is rotated in place, since no other key can take its prefix: edit the key on **Inference**, paste the new API key, and save.

Rotate its [endpoint credential](#add-an-endpoint-credential) the same way: paste the new value and set the new expiry date. Leave the field empty to keep the stored credential and change nothing else about the key. Moving the key to a different base URL does ask for it again, since a credential issued for one address must not be sent to another.

A key that carries both credentials sends them on the same request, so a refusal does not say which one was rejected. Otari reports it as a refusal of the key and asks you to check both.

## Provider keys vs API keys

These are two different things, and the naming is unfortunately close:

* **Provider keys** are your upstream credentials, like your OpenAI or Anthropic key, that Otari uses to call providers. They are managed at the organization level.
* **API keys** are the workspace-scoped tokens your application sends to otari.ai. They are managed per workspace.

Your application sends an API key to Otari. Otari uses a provider key to call the upstream provider. The application never sees the provider key.

## How security works

* **Organization scope**. Provider keys are owned by the organization, not copied into each workspace.
* **Workspace controls**. Each workspace decides which organization keys are effective for its workloads.
* **Role gating**. Only admins and owners can add or remove provider key material, or change which keys a workspace can access.
* **Runtime resolution**. Otari resolves the right provider key at request time. The workspace's API key never carries the upstream secret.
* **Endpoint credentials**. A key's [endpoint credential](#add-an-endpoint-credential) is sent only to that key's own base URL, as the one header you named, and only where that address is `https`. It cannot name a header that carries a provider credential, that the connection itself reserves, or that belongs to Otari.

Removing a provider key from Otari does not revoke it with the upstream provider. After deleting a key from Otari, also revoke it in the provider's dashboard.
