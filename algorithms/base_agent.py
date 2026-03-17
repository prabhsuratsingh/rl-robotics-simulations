import abc

class BaseAgent(abc.ABC):
    def __init__(self):
        self.is_off_policy = True

    @abc.abstractmethod
    def select_action(self, state):
        pass

    @abc.abstractmethod
    def train(self, buffer):
        pass

    @abc.abstractmethod
    def save(self, path):
        pass

    @abc.abstractmethod
    def load(self, path):
        pass