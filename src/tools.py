from pathlib import Path
from collections.abc import Callable
import subprocess
from dataclasses import dataclass




WORKDIR = Path.cwd()

# ------------------ Classes ------------------

@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    handler: Callable[..., str]


@dataclass
class ToolResult:
    content: str
    is_error: bool = False

# ------------------ tools ------------------

def safe_path(p: str) -> Path:
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path

def read_file(path: str, limit: int | None = None) -> str:
    if limit is not None and limit <= 0:
        raise ValueError("limit must be greater than 0")
    lines = safe_path(path).read_text(encoding="utf-8").splitlines()
    if limit and limit < len(lines):
        lines =  lines[: limit] + [f"... ({len(lines) - limit} more lines)"]
    return "\n".join(lines)

def write_file(path: str, content: str) -> str:
    file_path = safe_path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with file_path.open("x", encoding="utf-8") as file:
        file.write(content)

    return f"Wrote {len(content)} characters to {path}"



def run_glob(pattern: str) -> str:
    import glob
    matches = sorted({
        match for match in glob.glob(
            pattern, root_dir=WORKDIR, recursive=True)
        if (WORKDIR / match).resolve().is_relative_to(WORKDIR)
    })
    shown = matches[:200]
    if len(matches) > 200:
        shown.append("... (more matches omitted; narrow the pattern)")
    return "\n".join(shown) if shown else "(no matches)"



def run_bash(command: str) -> str:
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", ">/dev/"]
    if any(d in command for d in dangerous):
        raise PermissionError("Dangerous command blocked")
    r = subprocess.run(
        command,
        cwd=WORKDIR,
        shell=True,
        capture_output=True,
        errors="replace",
        text=True,
        timeout=120
        )
    out = (r.stdout + r.stderr).strip()
    return (
        f"Exit code: {r.returncode}\n"
        f"{out[: 50000] if out else 'no output'}"
    )


def create_subagent_tool(handler: Callable[[str], str]) -> Tool:
    return Tool(
        name="run_agent",
        description="Delegate a task to a subagent",
        input_schema={
            "type": "object",
            "properties": {
                "content": {
                    "type": "string"
                }
            }
        },
        handler=handler,
    )



# ------------------ register tools ------------------

read_tool = Tool(
    name="Read",
    description="read the content of file.",
    input_schema={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string"
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1
                }
            },
            "required": ["path"]
        },
    handler=read_file,
)

write_tool = Tool(
    name="write_file",
    description="Create a new file with the specified content. Fails if the file already exists.Does not overwrite existing files.",
    input_schema={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string"
                },
                "content": {
                    "type": "string"
                }
            },
            "required": ["path", "content"]
        },
    handler=write_file
)

bash_tool = Tool(
    name="run_bash",
    description="Run a shell command.",
    input_schema={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string"
                }
            },
            "required": ["command"]
        },
    handler=run_bash
)

glob_tool = Tool(
    name="run_glob",
    description="Find files matching a glob pattern; ** matches recursively.",
    input_schema={
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string"
            }
        },
        "required": ["pattern"]
    },
    handler=run_glob
)


BASE_TOOLS = [write_tool, read_tool, bash_tool, glob_tool]



class ToolRegistry:
    def __init__(self, tools: list[Tool]):
        self.register = {
            tool.name: tool
            for tool in tools
        }

    @property
    def tool_spaces(self) -> list[dict]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            }
            for tool in self.register.values()
        ]

    def execute_tool(self, name: str, arguments: dict) -> ToolResult:
        tool = self.register.get(name)
        if tool is None:
            return ToolResult(
                content=f"Unknow tool: {name}. Available tools: {', '.join(self.register)}",
                is_error=True
            )
        try:
            output = tool.handler(**arguments)
            return ToolResult(
                content=output,
                is_error=False
            )
        except Exception as e:
            return ToolResult(
                content=str(e),
                is_error=True
            )
