import numpy as np
from abc import abstractmethod


class AIPredictor:
    """
    Abstract class for AI models (predictors)
    as an object-oriented schema for Trapper AI
    """

    @abstractmethod
    def predict(self, image_matrix: np.array) -> dict:
        pass
