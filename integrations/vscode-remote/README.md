# Otari Remote for VS Code

Start an Otari Remote session from VS Code, follow it as the agent works, approve or deny its tool calls, and review what it changed. The same session stays open in the dashboard and in `otari remote attach`, so you can carry on from another device.

The extension is a Remote client like the others. It talks only to the gateway's Remote API with your own key, and the agent runs on your runner, not in VS Code. It does not read or continue other extensions' chat sessions.

## Install

The extension is not on the Marketplace yet. Build the package and install it:

```bash
cd integrations/vscode-remote
pnpm install
pnpm package
code --install-extension build/otari-remote.vsix
```

## Connect

Run **Otari Remote: Connect to Gateway**, from the Otari view or the Command Palette. It asks for:

1. the gateway's URL, for example `https://otari.example.com` (the default is `http://localhost:8000`);
2. an API key with the `remote:control` scope, which VS Code keeps in its secret storage.

The extension checks both against the gateway before it keeps them. The Otari view shows the gateway it is connected to; run **Connect to Gateway** again from the view's `...` menu to change it, or **Disconnect** to forget the key.

The key goes over plain HTTP only to this machine. For a gateway elsewhere on plain HTTP, such as one on your own Wi-Fi, Connect to Gateway asks first and then turns on **Otari Remote: Allow Http**. Prefer https.

## Use it

- The Otari icon in the activity bar lists your sessions, most recently active first.
- **Start Session** asks for the runner, the project, the agent, the mode and, optionally, the model. A project named like the open folder comes first.
- A session opens in an editor tab: the transcript, the tool calls waiting for you, a composer, the mode, **Review changes**, **Interrupt** and **Close session**.
- **Review changes** asks the runner for the project's Git status and diff. **Open diff** shows the diff in a read-only editor.
- When a session is waiting for your approval, the status bar says so and a notification offers to open it.

## Security

- Everything the agent and the project write is shown as text, never as HTML, and control and bidirectional characters show as `�`.
- The session tab runs under a Content Security Policy that loads only the extension's own script and stylesheet.
- An approval is sent only for a request the session is still waiting on, and the gateway takes each decision once.
- The key never leaves VS Code's secret storage except as the `Authorization` header to the configured gateway.

## Develop

```bash
pnpm install
pnpm test        # vitest: the event stream, the transcript and the client
pnpm typecheck
pnpm build       # dist/extension.js
```

To try a change without installing it, run `code --extensionDevelopmentPath="$PWD"` after `pnpm build`.
