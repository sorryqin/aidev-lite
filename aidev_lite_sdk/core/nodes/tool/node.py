from ....models import Decision, ToolExecutionResult, ToolMap


class ToolNode:
    def __init__(self, tools: ToolMap) -> None:
        self.tools = tools

    def invoke(self, decision: Decision) -> ToolExecutionResult:
        if decision.tool_name not in self.tools:
            return ToolExecutionResult(success=False, stop_reason="unknown_tool")

        try:
            observation = self.tools[decision.tool_name](decision.tool_input)
            return ToolExecutionResult(success=True, observation=observation)
        except Exception as e:
            return ToolExecutionResult(success=False, stop_reason="tool_error", error=str(e))