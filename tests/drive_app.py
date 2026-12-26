"""用脚本化的假模型启动真实界面，供 test_tui.py 使用。"""

import asyncio
import sys
from pathlib import Path

from knowcode.config import Config
from knowcode.providers.faux import FauxProvider, call, say
from knowcode.runtime import Agent
from knowcode.session import Session
from knowcode.tui.app import App

EDIT = ("edit", {"path": "a.py", "edits": [{"old": "x = 1", "new": "x = 2"}]})
SCRIPTS = {
    "edit": [call(EDIT, text="Changing it."), say("Edited.")],
    "bash": [call(("bash", {"command": "echo one; sleep 1.2; echo two"})), say("First done."), say("Second done.")],
    "stream": [say("word " * 4000), say("Recovered.")],
    "long": [say("\n".join(f"row {i}  " for i in range(120)))],
    "verify": [call(("write", {"path": "b", "content": "bad"})), say("Done?"), call(("write", {"path": "b", "content": "good"})), say("Fixed.")],
    "chat": [say(f"Answer {i}.") for i in range(9)],
}


async def main() -> None:
    name, mode = sys.argv[1], sys.argv[2]
    home, cwd = Path(sys.argv[3]), Path.cwd()
    config = Config(model="faux/demo", mode=mode, verify="grep good b" if name == "verify" else "")
    provider = FauxProvider(SCRIPTS[name], delay=0.002)
    await App(Agent(cwd, home, config, Session.create(home, cwd), provider=provider)).run()


asyncio.run(main())
