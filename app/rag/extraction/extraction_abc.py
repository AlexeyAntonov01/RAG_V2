from abc import ABC, abstractmethod


class Extraction(ABC):
    @abstractmethod
    def extract(self, file_name, file_bytes):

        pass
