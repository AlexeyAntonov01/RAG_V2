from abc import ABC, abstractmethod


class Chank(ABC):

    @abstractmethod
    async def get_chunks(self,text: str):

        pass

