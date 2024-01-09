import numpy as np
from abc import abstractmethod


class AIPredictor:
    @abstractmethod
    def predict(self, image_matrix: np.array) -> dict:
        pass
