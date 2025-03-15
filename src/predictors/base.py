import numpy as np
from abc import abstractmethod
from typing import List, Optional


class AIPredictor:
    @abstractmethod
    def predict(self, image_matrix: np.array) -> dict:
        """
        Predict without existing objects
        """
        raise NotImplementedError(
            "This predictor does not support prediction without existing objects"
        )

    @abstractmethod
    def predict_with_existing_objects(
        self, image_matrix: np.array, detected_objects: Optional[List[float]] = None
    ) -> dict:
        """
        Predict with existing objects
        """

        # if predictor does not support prediction with existing objects,
        # we will use the default predict method
        return self.predict(image_matrix)
