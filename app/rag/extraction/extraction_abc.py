from abc import ABC, abstractmethod

from fastapi import UploadFile


class Extraction(ABC):
    @abstractmethod
    def extract(self, file: UploadFile):

        pass
