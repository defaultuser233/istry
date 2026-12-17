from abc import ABC, abstractmethod


class DatasetConnector(ABC):
    @abstractmethod
    def download(self):
        raise NotImplementedError

    @abstractmethod
    def verify(self):
        raise NotImplementedError

    @abstractmethod
    def parse(self, output):
        raise NotImplementedError

    @abstractmethod
    def manifest(self):
        raise NotImplementedError
