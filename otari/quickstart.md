---
icon: bolt
---

# Quickstart

This quickstart gets you to your first LLM request as fast as possible. If you code with Claude Code, Codex, OpenCode or pi, one command connects them. If you call models from your own code, you'll generate a workspace token, choose a model, send one request, and confirm it appears in the workspace's Sessions.

**Estimated time: 5 minutes.** All you need is an otari.ai account with some [balance](https://docs.otari.ai/guides/organize/billing) or your own [provider key](https://docs.otari.ai/guides/organize/model-providers).

To run Otari on your own machine instead, follow the [Self-hosted quickstart](https://docs.otari.ai/self-hosting).

## Connect a coding agent

The quickest way to use Otari is to connect the coding tools you already run.
Install the CLI and run `otari setup`:

```bash
brew install mozilla-ai/tap/otari
otari setup
```

Bare `otari setup` reuses `OTARI_URL` or the last gateway you used. To pick
otari.ai, pass `--url`; see
[Set up coding tools with one command](https://docs.otari.ai/guides/integrations/setup-coding-tools).

Your browser opens. Sign in or sign up, then click **Allow access** to approve a
key. Setup stores the key, writes a settings file for each of Claude Code, Codex
and OpenCode that it finds, adds the pi-otari extension if it finds pi, and
sends one test request. Then start a tool
through Otari:

```bash
otari claude
```

`otari codex`, `otari opencode` and `otari pi` work the same way. Your own
settings for those tools are not changed, so a plain `claude` behaves as before.
The files setup writes are listed in
[Set up coding tools with one command](https://docs.otari.ai/guides/integrations/setup-coding-tools#the-files-it-writes).
On Windows, or without Homebrew, and for every option, see
[Set up coding tools with one command](https://docs.otari.ai/guides/integrations/setup-coding-tools). On the EU region
or your own gateway, add `--url` with its address.

## The first-request page

The first time you sign in to a new otari.ai account, a page opens in place of
the dashboard and takes you to a first request. It goes in this order:

- **Create your workspace** asks for a name.
- If the account has a welcome credit, **Your first requests are on us** shows
  it. **Get my API key** continues.
- **What will you use Otari for?** asks you to choose **Use Otari in my coding
  agent** or **Use Otari in my product**.

**Use Otari in my coding agent** opens **Connect your coding agent**, for Claude
Code, Codex, OpenCode and pi. It has two tabs:

- **Terminal**, the default, shows the command from above. **Copy command**
  copies it, and a browser tab opens when you run it. Click **Allow access** and
  you are done.
- **Agent** shows a prompt that has your coding agent run the same command. **Copy
  prompt** copies it. Your agent shows you a link; open it and click **Allow
  access**.

Once you copy either one, the page shows **Listening for your first request**.
If you use another tool, or have no Homebrew, choose **Set it up by hand**. The
page then asks you to pick your tool and paste the setup it shows, with an API key
that appears once. **Back to the quick setup** returns to the command.

**Use Otari in my product** opens **Make your first call with your API key**. Its
**Code** tab copies one cURL command with your key already in it, and its **Agent**
tab copies a prompt for your own agent to send the request. It listens for the
request the same way.

When the first request arrives, the page says **It worked**, with the model, the
latency and the cost, and the credit left when the request ran on the welcome
credit.

**I'll do this later** leaves the page for the dashboard, and on a computer it
does not open again; the credit offers it too if making the key fails. A window
narrower than 768 pixels, such as a phone, has no terminal, so the page says
**Your next step needs a computer** instead of the two choices. It can send you
the link to open on a computer, where setup picks up, or open the Playground
meanwhile. When the request then arrives from the computer, the phone shows **It
worked on your computer**. Leaving it there only hides the page until you next
sign in. Someone who joins an existing organization is offered the same steps
while their workspace has served no request, after a short joining screen if they
are new there; a viewer is not offered a key.

## Use Otari from your own code

The steps below send a first request from your own code, by hand and at any
time. The coding agent path above does not need them.

## 1. Open a workspace

Use your default workspace for the first request.

1. Log in to [otari.ai](https://otari.ai/dashboard).
2. Open your default workspace in the top-left corner.
3. You will use the **API keys**, Models, and **Traces** pages in this guide.

## 2. Generate an API token

Generate the credential your app will actually send to otari.ai. This token starts with `otk_`.

1. Open the **API keys** page.
2. Click **Create API key**.
3. Give the key a name and, if needed, set an expiration date. By default, the key inherits your existing model access, but you can limit it to specific models. To customize model access, click **More options** and select the models you want the key to use.
4. Click **Create API key**, then copy the token right away. It is only shown once.

![The Create API key dialog, with a name filled in.](assets/screenshots/api-keys-create.png)

**Keep it secret**. Treat the token like a password. Keep it in your shell or secret store, not in source control:

```bash
export OTARI_API_KEY=otk_...
```

## 3. Send your first request

Pick a model your workspace can use.

1. Open the Models page.
2. Choose a model using the available filters, including modality, provider, vendor, capabilities, and more, to quickly find the option that best fits your needs.
3. After selecting a model, click **Use this model**, and copy the model selector from the panel that opens.

otari.ai exposes an OpenAI-compatible endpoint at `https://api.otari.ai/api/v1`, or `https://eu.api.otari.ai/api/v1` for an account in the European Union. The fastest first check is one cURL request that you can copy. The examples use `deepseek/deepseek-v4-pro-0813`; replace it with the selector you copied.

```bash
curl https://api.otari.ai/api/v1/chat/completions \
  -H "Authorization: Bearer $OTARI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek/deepseek-v4-pro-0813",
    "messages": [{"role": "user", "content": "Say hello in one short sentence."}]
  }'
```

Any OpenAI SDK works too. With Python, after `pip install openai`:

```python
import os

from openai import OpenAI

client = OpenAI(base_url="https://api.otari.ai/api/v1", api_key=os.environ["OTARI_API_KEY"])
response = client.chat.completions.create(
    model="deepseek/deepseek-v4-pro-0813",
    messages=[{"role": "user", "content": "Say hello in one short sentence."}],
)
print(response.choices[0].message.content)
```

## 4. Confirm it worked

1. Open **Traces** and its **Requests** view.
2. Look for the request you just sent.
3. If it does not appear, double-check the provider key and workspace token first.

![The Requests view of Sessions, listing requests with their user, model, tokens, cost and status.](assets/screenshots/quickstart-requests.png)

**Success**: Once the request appears in Requests as successful, your hosted path is working. If it shows an error, open it to see why. From there, you can add budgets, more providers, or an editor integration.

## What's next?

You've sent your first LLM request! Now you can:

- [Manage workspaces](https://docs.otari.ai/guides/organize/manage-workspaces)
- [Model providers](https://docs.otari.ai/guides/organize/model-providers)
- [Set a budget and ceiling](https://docs.otari.ai/guides/control/set-a-budget-and-ceiling)
- [Create a multi-provider routing](https://docs.otari.ai/guides/control/create-a-multi-provider-routing)
- [Configure guardrails](https://docs.otari.ai/guides/control/configure-guardrails)
- [Claude Code](https://docs.otari.ai/guides/integrations/claude-code)
