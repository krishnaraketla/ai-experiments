from typing import Protocol


class Tool(Protocol):
    def name(self) -> str:
        ...

    def description(self) -> str:
        ...

    def use(self, arguments: str) -> str:
        ...
