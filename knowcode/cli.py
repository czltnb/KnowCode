"""命令行入口。"""

from __future__ import annotations

import argparse
import asyncio
import select
import sys
from pathlib import Path

from knowcode import __version__
from knowcode.config import EFFORTS, ConfigError, home_dir, is_trusted, load_config, project_resources, trust
from knowcode.permissions import MODES
from knowcode.providers import ProviderError
from knowcode.runtime import Agent
from knowcode.session import Session, list_sessions


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="knowcode", description="A coding agent that remembers your project, with evidence.")
    p.add_argument("prompt", nargs="*", help="first message")
    p.add_argument("-p", "--print", action="store_true", help="answer once and exit (also reads piped stdin)")
    p.add_argument("--json", action="store_true", help="with -p: print every event as JSON lines")
    p.add_argument("--rpc", action="store_true", help="speak JSON lines on stdin/stdout")
    p.add_argument("-m", "--model", help="provider/model-id, e.g. anthropic/claude-opus-5-6; faux/demo works offline")
    p.add_argument("--effort", choices=EFFORTS, help="reasoning effort (models that support it)")
    p.add_argument("--mode", choices=MODES, help="permission mode (default: ask)")
    p.add_argument("--verify", metavar="CMD", help="command to run after code changes, e.g. 'pytest -q'")
    p.add_argument("-c", "--continue", dest="resume_last", action="store_true", help="continue the latest session here")
    p.add_argument("--session", type=Path, metavar="FILE", help="open a session file")
    p.add_argument("--no-session", action="store_true", help="keep the session in memory only")
    p.add_argument("--trust", action="store_true", help="trust this folder's instructions, skills, extensions and config")
    p.add_argument("--version", action="version", version=f"knowcode {__version__}")
    return p


def open_session(args: argparse.Namespace, home: Path, cwd: Path) -> Session:
    if args.session:
        session = Session.open(args.session.expanduser().resolve())
        if session.cwd != cwd:
            raise ValueError(f"That session belongs to {session.cwd}; run knowcode from there")
        return session
    if args.resume_last and (known := list_sessions(home, cwd)):
        return Session.open(known[0].path)
    return Session.create(home, cwd, persist=not args.no_session)


def read_stdin(patience: float = 3) -> str:
    """读完管道输入。上游可能只是慢，所以不会超时放弃，但要让人知道程序在等什么。"""
    if not select.select([sys.stdin], [], [], patience)[0]:
        print("Waiting for piped input on stdin (add </dev/null if there is none)...", file=sys.stderr, flush=True)
    return sys.stdin.read()


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    home, cwd = home_dir(), Path.cwd().resolve()
    interactive = not (args.print or args.rpc or args.json)
    text = " ".join(args.prompt)
    try:
        if interactive and not (sys.stdin.isatty() and sys.stdout.isatty()):
            sys.exit("knowcode needs a terminal. Use -p for one-shot runs or --rpc to embed it.")
        if not interactive and not args.rpc:
            if not sys.stdin.isatty():
                text = f"{text}\n\n{read_stdin()}".strip()
            if not text:
                sys.exit("Nothing to do: pass a prompt or pipe one in.")
        if args.trust:
            trust(home, cwd)
        trusted = is_trusted(home, cwd)
        if found := [] if trusted else project_resources(cwd):
            if interactive:
                print(f"This folder contains files that can instruct or run code in KnowCode:\n  {', '.join(found)}")
                trusted = input("Trust this folder? [y/N] ").strip().lower() in ("y", "yes")
                if trusted:
                    trust(home, cwd)
            else:
                print(f"Ignoring untrusted {', '.join(found)} (use --trust to load)", file=sys.stderr)
        config = load_config(home, cwd, trusted)
        for key in ("model", "effort", "mode", "verify"):
            if value := getattr(args, key):
                setattr(config, key, value)
        agent = Agent(cwd, home, config, open_session(args, home, cwd), trusted=trusted)
    except (ConfigError, ProviderError, ValueError, OSError) as error:
        sys.exit(f"knowcode: {error}")
    except (KeyboardInterrupt, EOFError):
        sys.exit(130)

    if args.rpc:
        from knowcode.modes.rpc import RpcServer

        code = asyncio.run(RpcServer(agent).serve())
    elif not interactive:
        from knowcode.modes.print_mode import run_print

        code = asyncio.run(run_print(agent, text, args.json))
    else:
        from knowcode.tui.app import App

        code = asyncio.run(App(agent).run(text))
    sys.exit(code)
