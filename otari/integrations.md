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
settings file; setup adds the pi-otari extension to pi. [Set up coding tools with one command](https://docs.otari.ai/guides/integrations/setup-coding-tools) covers
Windows, every option, and how to undo it. Each tool's guide below has a
**Set it up by hand** section for doing the same without the CLI.

## Supported integrations

- [Set up coding tools with one command](https://docs.otari.ai/guides/integrations/setup-coding-tools)
- [Claude Code](https://docs.otari.ai/guides/integrations/claude-code)
- [Codex](https://docs.otari.ai/guides/integrations/codex)
- [Cursor](https://docs.otari.ai/guides/integrations/cursor)
- [Junie](https://docs.otari.ai/guides/integrations/junie)
- [OpenCode](https://docs.otari.ai/guides/integrations/opencode)
- [pi](https://docs.otari.ai/guides/integrations/pi)
- [oh-my-pi](https://docs.otari.ai/guides/integrations/oh-my-pi)
- [Hermes Agent](https://docs.otari.ai/guides/integrations/hermes)
- [Mistral Vibe](https://docs.otari.ai/guides/integrations/vibe)
- [DeepSeek Harness](https://docs.otari.ai/guides/integrations/deepseek-harness)
- [Pydantic AI](https://docs.otari.ai/guides/integrations/pydantic-ai)
- [LangChain](https://docs.otari.ai/guides/integrations/langchain)
- [LangGraph](https://docs.otari.ai/guides/integrations/langgraph)

Missing one? [Open an issue](https://github.com/mozilla-ai/otari/issues/new/choose).
