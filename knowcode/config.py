"""配置与信任。

全局配置在 ~/.knowcode/config.json（可用 KNOWCODE_HOME 换位置），项目配置在 <项目>/.knowcode/config.json。
项目里的说明文件、技能、扩展和验证命令都来自仓库作者，可能是恶意的，所以只有用户明确信任过的
目录才会加载它们。项目配置也只能设置下面白名单里的键：仓库不应有权放宽权限或改写接口地址。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path

from knowcode.permissions import MODES
from knowcode.providers.registry import DEFAULT_MODEL

EFFORTS = ("low", "medium", "high", "xhigh", "max")
PROJECT_KEYS = {"model", "effort", "verify", "verify_rounds"}


class ConfigError(Exception):
    pass


@dataclass
class Config:
    model: str = DEFAULT_MODEL
    effort: str = "medium"
    mode: str = "ask"
    verify: str = ""  # 改完代码后自动运行的命令，例如 "pytest -q"
    verify_rounds: int = 3
    auto_compact: bool = True
    providers: dict = field(default_factory=dict)

    def merge(self, data: dict, source: Path, allowed: set[str] | None = None) -> None:
        known = {f.name: f.type for f in fields(self)}
        for key, value in data.items():
            if key not in known:
                raise ConfigError(f"{source}: unknown setting {key!r}")
            if allowed is not None and key not in allowed:
                raise ConfigError(f"{source}: {key!r} can only be set in the global config")
            if type(value) is not type(getattr(self, key)):
                raise ConfigError(f"{source}: {key!r} should be {known[key]}")
            setattr(self, key, value)
        if self.effort not in EFFORTS:
            raise ConfigError(f"{source}: effort must be one of {', '.join(EFFORTS)}")
        if self.mode not in MODES:
            raise ConfigError(f"{source}: mode must be one of {', '.join(MODES)}")


def home_dir() -> Path:
    return Path(os.environ.get("KNOWCODE_HOME") or Path.home() / ".knowcode").expanduser()


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text("utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        raise ConfigError(f"{path}: {error}") from None
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a JSON object")
    return data


def load_config(home: Path, cwd: Path, trusted: bool) -> Config:
    config = Config()
    config.merge(_read_json(home / "config.json"), home / "config.json")
    project = cwd / ".knowcode" / "config.json"
    if trusted and project.resolve() != (home / "config.json").resolve():
        config.merge(_read_json(project), project, PROJECT_KEYS)
    return config


def project_resources(cwd: Path) -> list[str]:
    """需要用户先信任才会加载的项目文件。"""
    names = ["AGENTS.md", "CLAUDE.md", ".knowcode/config.json", ".knowcode/extensions", ".knowcode/skills", ".knowcode/prompts"]
    return [n for n in names if (cwd / n).exists()]


def is_trusted(home: Path, cwd: Path) -> bool:
    return str(cwd) in _read_json(home / "trust.json").get("trusted", [])


def trust(home: Path, cwd: Path) -> None:
    data = _read_json(home / "trust.json")
    data["trusted"] = sorted({*data.get("trusted", []), str(cwd)})
    home.mkdir(parents=True, exist_ok=True)
    temporary = home / "trust.json.tmp"
    temporary.write_text(json.dumps(data, indent=2), "utf-8")
    temporary.replace(home / "trust.json")
