"""Entry point PyInstaller freezes into the `otari` command bundled in Otari Runner.app."""

from otari_agent.cli import cli

if __name__ == "__main__":
    cli()
