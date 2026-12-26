---
icon: computer
---

# Integrations

Otari integrates with popular AI development frameworks and coding tools. Explore the integration guides to learn how to configure each tool to work with Otari, with minimal changes to your existing workflows.

## Connect your coding tools with one command

For Claude Code, Codex, OpenCode and pi, `otari setup` is the quickest way. It
asks you to approve a key in the browser, stores it, writes each tool's settings
and sends a test request:

```bash
brew install mozilla-ai/tap/otari
otari setup
```

Then start a tool through Otari with `otari claude`, `otari codex`,
`otari opencode` or `otari pi`. Setup does not change your own settings for
those tools, except two files it owns: `~/.claude/otari.json` (or `$CLAUDE_CONFIG_DIR/otari.json` when set) and Codex's
`otari.config.toml`, which it replaces and `otari logout` removes. pi gets no
settings file; setup adds the pi-otari extension to pi. [Set up coding tools with one command](setup-coding-tools.md) covers
Windows, every option, and how to undo it. Each tool's guide below has a
**Set it up by hand** section for doing the same without the CLI.

## Supported integrations

- [Set up coding tools with one command](setup-coding-tools.md)
- [Anthropic SDK](anthropic-sdk.md)
- [Claude Code](claude-code.md)
- [Codex](codex.md)
- [Cursor](cursor.md)
- [Junie](junie.md)
- [OpenCode](opencode.md)
- [pi](pi.md)
- [oh-my-pi](oh-my-pi.md)
- [Hermes Agent](hermes.md)
- [Mistral Vibe](vibe.md)
- [DeepSeek Harness](deepseek-harness.md)
- [Pydantic AI](pydantic-ai.md)
- [LangChain](langchain.md)
- [LangGraph](langgraph.md)

Missing one? [Open an issue](https://github.com/mozilla-ai/otari/issues/new/choose).
