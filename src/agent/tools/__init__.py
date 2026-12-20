"""Agent-facing tool environment.  Only page content enters this package; gold
answers, programs and gold evidence indices never do."""
from .environment import TOOL_SPECS, TOOL_VERSION, ToolEnvironment

__all__ = ["TOOL_SPECS", "TOOL_VERSION", "ToolEnvironment"]
