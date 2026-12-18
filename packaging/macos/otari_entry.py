"""Entry point PyInstaller freezes into the `otari` command bundled in Otari Runner.app.

Frozen, `sys.executable` is this command, not a Python interpreter, yet the CLI starts helpers
as `sys.executable -m module` or `sys.executable -c code` (the setup waiter, the report sender,
the fake agent). Those arguments are taken here the way Python takes them.
"""

import runpy
import sys

# Interpreter flags that change nothing in a frozen build.
_IGNORED_FLAGS = {"-I", "-E", "-s", "-S", "-B", "-u"}


def main() -> None:
    args = sys.argv[1:]
    while args and args[0] in _IGNORED_FLAGS:
        args = args[1:]
    if len(args) >= 2 and args[0] == "-m":
        sys.argv = [args[1], *args[2:]]
        runpy.run_module(args[1], run_name="__main__", alter_sys=True)
    elif len(args) >= 2 and args[0] == "-c":
        sys.argv = ["-c", *args[2:]]
        exec(compile(args[1], "<string>", "exec"), {"__name__": "__main__"})
    else:
        from otari_agent.cli import cli

        cli()


if __name__ == "__main__":
    main()
