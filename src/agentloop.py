from tools import ToolResult, ToolRegistry
from hook import trigger_hooks
from tools import ToolResult
from compact import ContextCompactor




def agent_loop(messages: list, client, model_id: str, system: str, tools: ToolRegistry, active_request: str, compactor: ContextCompactor | None):
    while True:

        if compactor is not None:
            messages[:] = compactor.prepare(messages, active_request)

        response = client.messages.create(
            model=model_id, system=system,
            messages=messages, tools=tools.tool_spaces,
            max_tokens=10000,
        )
        messages.append({
            "role": "assistant",
            "content": response.content
        })

        tool_calls = [
            block for block in response.content if block.type == "tool_use"
        ]
        if not tool_calls:
            return response

        results = []
        for block in tool_calls:
            trigger_result = trigger_hooks("PreToolUse", block)
            if trigger_result is not None:
                output = ToolResult(
                    content=str(trigger_result),
                    is_error=True
                )
            else:
                output = tools.execute_tool(block.name, block.input)
                trigger_hooks("PostToolUse", block, output)
                
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": output.content,
                    "is_error": output.is_error,
                }
            )
        messages.append({
            "role": "user",
            "content": results,
        })
