# Migrate from OpenRouter

If your apps call OpenRouter today, Otari can read your OpenRouter account and set up the same keys, spend limits and provider keys for you. You then point each app at Otari by changing two values: the base URL and the API key. Your OpenRouter keys keep working until you revoke them, so nothing breaks while you switch.

Why move: per-key spend limits, your own provider accounts, an OpenAI-compatible API, and an open-source gateway you can run yourself. See [What is Otari?](index.md).

The import runs in one dialog, in three steps: **Connect**, **Review** and **Done**.

## Before you start

You need:

- **An Otari organization.** Sign up at otari.ai, or [run Otari yourself](quickstart.md). An organization **Owner or Admin** runs the import; if you just created the organization, you are its owner.
- **An OpenRouter API key.** Which kind decides how much Otari can see:
  - **A regular API key** lets Otari read that one key: its name and its spend limit.
  - **A management key** lets Otari read every key in your OpenRouter organization, and the provider keys you added there. A provider key is your own account key at OpenAI, Anthropic and so on; Otari calls the provider with it directly. Create a read-only management key at [OpenRouter's management keys page](https://openrouter.ai/settings/management-keys), use it for the import, and revoke it afterwards.

Otari only reads your OpenRouter account, and changes nothing there. It does not keep the key you paste, unless you choose to connect OpenRouter with that same key (see below).

The imported keys go into the Otari workspace you have selected, and the Review step names it before anything is created.

## Read your OpenRouter account

1. Open the account menu, choose **Organization settings**, then **Import**. The page lists each source Otari can import from. You can also go straight to `<your Otari URL>/import`.
2. On the OpenRouter row, click **Import**. The import dialog opens.
3. In **OpenRouter API key**, paste your key.
4. Click **Preview import**. Otari reads your account and shows what it found. Nothing is created in Otari until you confirm.

![The Connect step, ready for an OpenRouter key.](assets/screenshots/import-openrouter-connect.png)

If OpenRouter is rate-limiting requests, the dialog counts down and tries once more on its own. If it is still busy, wait a minute and try again.

If you just created your Otari organization, the first-run setup offers the same dialog: choose "Import from OpenRouter".

## Choose what to create

The Review step opens with one sentence saying what will be created, then asks how Otari reaches models (see below), then sorts everything Otari found into groups, each with its count:

- **Moves as is**: created exactly as it is at OpenRouter.
- **Moves with a change**: created with a difference the row explains, for example a spend limit that restarts at $0. A key and its spend limit share one row.
- **Provider keys**: provider keys you can bring along by pasting their secret. They are optional, and one comes along only when you paste its secret.
- **Stays at OpenRouter**: things Otari cannot move, named even while the group is closed. A key that has already expired at OpenRouter stays there, and so does its spend limit.
- **Already in Otari**: what an earlier import created. Nothing changes for these.

Then:

1. Uncheck anything you don't want. Unchecking a key also unchecks its spend limit.
2. Paste the secret of each provider key you want to bring along. OpenRouter never shows a provider key's secret to anyone, Otari included, so it has to come from you. Otari tests each secret before it stores it, and one that fails its test is not stored.
3. Choose how Otari reaches models (see below).
4. Click the main button at the bottom of the dialog. Its label names what will be created, for example "Create 3 keys", and the line beside it sums up the rest. When the button is off, that line says why.

Spend limits carry over, but each one starts again from $0 on the day you import. A limit that resets daily, weekly or monthly keeps that period.

A limit counts all spend through its key in Otari. At OpenRouter a limit can leave out what you spend on your own provider keys; such a limit can run out sooner in Otari, and its row says so.

Provider keys change in two ways, both shown on the row before you click:

- A provider key that OpenRouter allowed only some models keeps that list in Otari.
- A provider key that OpenRouter limited to some API keys, some members or one workspace serves your whole Otari organization, because Otari keeps no such limit on a provider key. You allow organization-wide access for each such key before it is stored; until you do, or clear its secret, the main button stays off and the row says why.

The new keys belong to you, the person running the import, so your own model restrictions and budget apply to them as well.

## Choose how Otari reaches models

The Review step asks how Otari should reach models once your apps call it:

- **Connect OpenRouter**. Models no other provider in Otari serves go through OpenRouter, billed to your OpenRouter credit, as today. Otari uses an OpenRouter key for this: the one you pasted to read your account, or a separate OpenRouter API key you paste here. If that key is revoked or runs out of credit, those calls fail, so a separate key with its own limit at OpenRouter is the safer choice; the dialog shows that limit once it has checked the key. A management key cannot send calls, so after a management-key import you paste a separate key here.
- **Use providers already connected to Otari**, offered when the workspace you import into can already reach a model. Calls go to those providers, and each provider bills you directly. A model none of them serves fails.
- **Don't connect OpenRouter**. Otari creates the keys and spend limits, but your new keys can't call a model until you add a provider.

A provider key you bring along is separate from this choice: calls Otari sends with it are billed by that provider.

Connecting OpenRouter is preselected when the workspace reaches no model yet; otherwise the providers already connected are. To connect OpenRouter later, import again: once every key is imported, the dialog offers just this choice, with a "Connect OpenRouter" button. Once your own provider keys are in, remove the OpenRouter provider key under **Providers** in your organization's settings to stop sending requests through OpenRouter.

## Switch your apps

When the import finishes, the Done step shows the new Otari keys first and runs a test call while you save them. One line under the keys sums up what the import created; open it to see each step.

1. Save each new API key now. Otari shows each secret once, in this dialog, and a counter says how many you have saved. Copy each key, or click "Copy all" or "Download .env" for all of them. Until every key is saved, leaving the dialog, or the page, asks you to confirm first. The downloaded `.env` file sets `OTARI_BASE_URL` and `OTARI_API_KEY`, the two variables the code examples read, and one more variable per key, named after it.
2. Check the test call at the bottom of the dialog. Otari sends one short request through a new key, with a model your keys can reach, so you see a call go through before you change any code. If the deployment only serves priced models and that model has no price, the dialog says so and links to where you set one instead of sending the call. If the call fails, your keys are still created; the dialog says why and offers to test again.
3. In each app, replace OpenRouter's base URL with your Otari base URL, and the OpenRouter key with the new Otari key. Open "Code examples" for the base URL to copy and code for Python, TypeScript, an `.env` file and `curl`, plus a prompt you can give a coding agent. Model names stay the same; if the test call used a name your app does not send as is, the examples show that name too.
4. Keep your old OpenRouter key until you've checked the app on Otari. Then revoke the old keys at OpenRouter once nothing calls them any more, and the management key if you used one. If you connected OpenRouter, keep the key Otari uses for that active. "Finish moving" lists what is left, such as provider keys to add. When part of the import failed, it opens on its own and says on each item's row what went wrong.

## What does not move

- Your OpenRouter keys themselves. Otari creates new keys with the same names.
- Provider key secrets. You paste each one again.
- Presets. System prompts and temperature stay in your code.
- Guardrails and members. Set them up again in Otari.
- Credits and usage history. Otari does not move or refund money.
- `:nitro`, `:free` and `openrouter/auto` have no exact match in Otari. The Review step shows what each becomes.

Whoever runs the deployment can turn the import off; see [Import from OpenRouter](configuration.md#import-from-openrouter) in the configuration reference. When it is off, **Import** is missing from **Organization settings**.

## Good to know

- **Your pasted key is not kept.** Otari uses it to read your account, then discards it, unless you connect OpenRouter with it: then Otari stores it as an OpenRouter provider key, so it can make those calls.
- **A very large account is read in part.** One import reads at most 2,000 API keys and 500 provider keys, the first ones OpenRouter lists, and the Review step says when it stopped short. Reading again starts from the same first ones, so it does not reach the rest: create any key past that in Otari yourself.
- **A review does not wait forever.** It expires after 30 minutes, and an organization keeps only its 10 newest reviews not yet applied, so reading accounts again in another tab, or another admin doing so, can replace yours. Read your account again to get a fresh one.
- **Your apps keep working while you switch.** The import creates new Otari keys and changes nothing at OpenRouter, so your apps keep calling OpenRouter with their old keys until you change them.
- **Undoing the import is deleting what you don't want in Otari**: the imported keys under API keys, and any provider key under **Providers**. Nothing at OpenRouter needs undoing.
- **Importing again is safe.** Anything already imported is marked so and is not created twice. If the import finishes with some items failed, the Done step names each one under "Finish moving", with what to do. That import is then used up: to try a failed item again, read your account again, and only what is still missing is offered. If the Review step reports an error instead of finishing, or the dialog loses its answer, for example to a timeout, read your account again before you try again: what the import created is listed under **Already in Otari**, and you rotate any imported key whose secret you didn't see. A provider key, or the OpenRouter connection, may be stored already too, so check **Providers** with archived keys shown: an imported provider key left archived did not get its model limits, so delete it rather than restore it before you try again. An imported key you delete in Otari is offered again on the next read.
