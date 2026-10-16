from abc import ABC, abstractmethod
from typing import Any


class Chunk(ABC):
    @abstractmethod
    async def get_chunks(self, document: Any, **kwargs):

        pass
