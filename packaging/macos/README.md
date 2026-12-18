# Otari Runner for macOS

A menu bar app that sets up and runs the [Otari Remote](../../docs/remote.md)
runner on a Mac:

- **Runner:** start and stop it as a background service that also starts at login.
- **Settings:** the gateway, the runner's name and the runner's `remote:run` key, kept in the Keychain.
- **Projects:** add or remove the folders agents may work in.
- **Agents:** see which are installed and connected to Otari, install a missing one, and connect it with `otari setup`.
- **Shortcuts:** open Remote in the browser, where sessions are started and followed, and open the runner's log.

The app holds no logic of its own. Every action runs the `otari` command it
bundles (`otari runner status --json`, `configure`, `projects`, `agents`,
`service`), so it behaves exactly as the CLI does, and an agent added to the
runner's catalog shows up in the app without changing it.

## Build

Needs Apple silicon, macOS 14 or later, Xcode's command line tools
(`xcode-select --install`) and [uv](https://docs.astral.sh/uv/).

```bash
packaging/macos/build.sh
```

The script:

1. Freezes the `otari` CLI from `cli/` with PyInstaller, so the app needs no Python.
2. Compiles the Swift sources.
3. Draws the app icon from the dashboard's icon, with a relay badge (⇆) that sets it apart from Otari's own app.
4. Signs the app ad hoc and writes `packaging/macos/build/OtariRunner-<version>-arm64.dmg`.

## Install

Open the `.dmg` and drag **Otari Runner** to **Applications**. The app is not
signed with a Developer ID, so macOS blocks a copy that was downloaded. Open it
once from **System Settings > Privacy & Security > Open Anyway**. A copy built on
the same Mac opens directly.

The app lives in the menu bar, not the Dock. Its icon is the Otari mark with a
relay badge:

- **Whole:** the runner is running.
- **Dimmed:** the runner is stopped.
- **Dimmed, with `!` in the badge:** something the runner needs is missing.

## Advanced settings

**Otari folder** points the app at another `otari setup` state than your home
folder, as `OTARI_SETUP_HOME` does for the CLI. **Extra PATH** adds folders
searched before your login shell's `PATH`, for agents installed somewhere else.
Both are under **Settings**. An agent the app cannot find shows as **Not found**
until you install it or add its folder.
