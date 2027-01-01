from tools import WORKDIR
import re
from contextvars import ContextVar




RESET = "\033[0m"
CYAN = "\033[36m"
PURPLE = "\033[35m"
GREEN = "\033[32m"
RED = "\033[31m"
GRAY = "\033[90m"

current_agent = ContextVar("current_agent", default="MAIN")
HOOKS = {"UserPromptSubmit": [], "PreToolUse": [], "PostToolUse": [], "Stop": []}

DENY_LIST = ["rm -rf /", "sudo", "shutdown", "reboot", "mkfs", "dd if="]
DESTRUCTIVE_COMMAND_WORD = re.compile(
    r"(?i)(?:^|[;&|()\n])\s*(?:rm|del)(?=\s|$|[;&|()])"
)
DESTRUCTIVE = ["rm ", "> /etc/", "chmod 777"]





def agent_label():
    name = current_agent.get()
    if name == "MAIN":
        return f"{CYAN}[MAIN]{RESET}"
    return f"{PURPLE}[{name}{RESET}]"

def register_hook(event: str, callback):
    HOOKS[event].append(callback)

def trigger_hooks(event: str, *args):
    for callback in HOOKS[event]:
        result = callback(*args)
        if event == "PreToolUse" and result is not None:
            return result
    return None

def context_inject_hook(query: str):
    # UserPromptSubmit hook: log user input before it reaches the LLM
    print(f"\033[90m[HOOK] UserPromptSubmit: working in {WORKDIR}\033[0m")
    print(f"\033[90m[HOOK] UserPromptSubmit: {query}\033[0m")
    return None

def log_hook(block):
    label = agent_label()

    print(f"{label} {GRAY}→{RESET} {block.name}")
    print(f"        {GRAY}Input: {str(block.input)[:300]}{RESET}")

def result_hook(block, output):
    label = agent_label()

    if output.is_error:
        print(f"{label} {RED}✗{RESET} {block.name}")
    else:
        print(f"{label} {GREEN}✓{RESET} {block.name}")

    print(f"        {GRAY}Output: {output.content[:300]}{RESET}")

def summary_hook(messages: list):
    """Stop: print summary when loop is about to exit """
    tool_count = sum(1 for m in messages
                     for b in m.get("content", [])
                     if isinstance(b, dict) and b.get("type") == "tool_result")
    print(f"\033[90m[HOOK] Stop: session used {tool_count} tool calls\033[0m")
    return None

def contains_destructive_command(command: str) -> bool:
    return bool(DESTRUCTIVE_COMMAND_WORD.search(command))

def permission_hook(block):
    """PreToolUse: permission check"""
    if block.name == "run_bash":
        command = block.input.get("command", "")
        for pattern in DENY_LIST:
            if pattern in command:
                print(f"\n\033[31m[blocked] '{pattern}'\033[0m")
                return "Permission denied by deny list"
        if contains_destructive_command(command) or any(
            kw in command for kw in DESTRUCTIVE
        ):
            print(f"\n\033[33m[permission] Potentially destructive command\033[0m")
            print(f"   Tool: {block.name}({block.input})")
            choice = input("   Allow? [y/N] ").strip().lower()
            if choice not in ("y", "yes"):
                return "Permission denied by user"
    return None

def large_output_hook(block, output):
    """PostToolUse: warn on large output."""
    if len(str(output)) > 100000:
        print(f"\033[33m[HOOK] Large output from {block.name}: {len(str(output))} chars\033[0m")
    return None

register_hook("UserPromptSubmit", context_inject_hook)
register_hook("PreToolUse", permission_hook)
register_hook("PreToolUse", log_hook)
register_hook("PostToolUse", large_output_hook)
register_hook("Stop", summary_hook)
register_hook("PostToolUse", result_hook)