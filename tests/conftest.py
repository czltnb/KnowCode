from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from knowcode.config import Config
from knowcode.providers.faux import FauxProvider
from knowcode.runtime import Agent
from knowcode.session import Session


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "home"
    path.mkdir()
    return path


@pytest.fixture
def project(tmp_path: Path) -> Path:
    path = (tmp_path / "project").resolve()
    path.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=path, check=True)
    return path


@pytest.fixture
def make_agent(home: Path, project: Path):
    def build(steps: list, approve=None, persist: bool = True, trusted: bool = False, **config) -> Agent:
        settings = Config(model="faux/demo", mode=config.pop("mode", "auto"), **config)
        agent = Agent(
            project, home, settings, Session.create(home, project, persist),
            provider=FauxProvider(steps), trusted=trusted, approve=approve,
        )  # fmt: skip
        agent.events = []
        agent.listeners.append(agent.events.append)
        return agent

    return build
