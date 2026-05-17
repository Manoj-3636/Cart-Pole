from abc import ABC, abstractmethod, abstractproperty


class Encoder(ABC):
    @abstractmethod
    def encode(self,state):
        pass

