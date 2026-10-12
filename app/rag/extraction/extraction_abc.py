from abc import ABC, abstractmethod
from pathlib import Path
from fastapi import UploadFile

class Extraction(ABC):

    @abstractmethod
    def extract(self,file: UploadFile):

        pass