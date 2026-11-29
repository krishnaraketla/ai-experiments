from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    args: str = ""


class AgentDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["tools", "finish"]
    tool_calls: list[ToolCall] = Field(default_factory=list)
    answer: str | None = None
