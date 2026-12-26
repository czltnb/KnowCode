"""配色。取自 Pi 的 dark / light 主题并换算成近似的十六进制值（见 THIRD_PARTY_NOTICES.md）。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Theme:
    text: str
    muted: str
    dim: str
    accent: str
    border: str
    success: str
    error: str
    warning: str
    user_bg: str
    pending_bg: str
    success_bg: str
    error_bg: str
    code_theme: str


DARK = Theme(
    text="#e0e1e5", muted="#a2a4aa", dim="#85878f", accent="#c78fe0", border="#5fa3e6", success="#5fbf95",
    error="#ee8370", warning="#c9a227", user_bg="#1c3a55", pending_bg="#37393d", success_bg="#1b4031",
    error_bg="#5c2a1e", code_theme="ansi_dark",
)  # fmt: skip
LIGHT = Theme(
    text="#26272b", muted="#5c5e66", dim="#74767e", accent="#8a3fb0", border="#2f6fb3", success="#1f7a52",
    error="#b8402a", warning="#80640c", user_bg="#dcebfa", pending_bg="#ececef", success_bg="#dcf3e7",
    error_bg="#fbe3dd", code_theme="ansi_light",
)  # fmt: skip
THEMES = {"dark": DARK, "light": LIGHT}

# 与 Pi 一样，用输入框边框颜色表示思考强度
EFFORT_COLORS = {"low": "#4f8fd0", "medium": "#8f7ae0", "high": "#c264dd", "xhigh": "#ee5f98", "max": "#ff7a3d"}
