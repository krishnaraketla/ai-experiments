# Agent instructions

Respond with a JSON object only.

- To answer the user, use `{"action":"finish","answer":"..."}`.
- To call one or more tools, use `{"action":"tools","tool_calls":[{"name":"<exact tool name>","args":"..."}]}`.
- For each tool call, `args` must be the string to pass to that tool.
- Request all independent tool calls together. Their results will be provided together before you decide whether to call more tools or finish.
- Use only the exact tool names listed in the available tools.
