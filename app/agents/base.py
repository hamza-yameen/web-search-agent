import abc
from typing import Any, Dict


class BaseAgent(abc.ABC):
    """Abstract Base Class representing an AI Agent.

    Enforces async execution patterns and consistent interface architecture.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    @abc.abstractmethod
    async def run(self, query: str, **kwargs: Any) -> Dict[str, Any]:
        """Asynchronously executes the agent's logic for a given input query.

        Args:
            query: The main input string or instruction.
            **kwargs: Additional contextual variables or settings.

        Returns:
            A dictionary containing structured execution results.
        """
        pass
