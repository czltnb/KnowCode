"""内置工具。顺序固定：工具列表是提示词前缀的一部分，变化会让缓存失效。"""

from knowcode.tools.base import Tool, ToolContext, ToolError, ToolOutput
from knowcode.tools.codemap import codemap
from knowcode.tools.files import edit, read, write
from knowcode.tools.search import find, grep, ls
from knowcode.tools.shell import bash


def core_tools() -> list[Tool]:
    return [read, write, edit, bash, grep, find, ls, codemap]


READ_ONLY = ("read", "grep", "find", "ls", "codemap")

__all__ = ["READ_ONLY", "Tool", "ToolContext", "ToolError", "ToolOutput", "core_tools"]
