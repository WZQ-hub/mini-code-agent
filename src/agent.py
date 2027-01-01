from agentloop import agent_loop
from tools import ToolRegistry
from hook import current_agent
from compact import ContextCompactor

class Agent:
    def __init__(self, name: str, client, model_id: str, system_message: str, tools: ToolRegistry, compactor: ContextCompactor | None = None):
        self.name = name
        self.client = client
        self.model_id = model_id
        self.system_message = system_message
        self.tools = tools
        self.compact = compactor


    def run(self, content: str, history: list | None = None) -> str:
        token = current_agent.set(self.name)
        try:
            if history is None:
                history = []

            history.append({
                "role": "user",
                "content": content,
            })

            response = agent_loop(
                messages=history,
                client=self.client,
                model_id=self.model_id,
                system=self.system_message,
                tools=self.tools,
                active_request=content,
                compactor=self.compact,
            )
            return "\n".join(
                block.text
                for block in response.content
                if block.type == "text"
            )
        finally:
            current_agent.reset(token)
