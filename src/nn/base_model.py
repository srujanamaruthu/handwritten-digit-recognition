import numpy as np
from abc import ABC, abstractmethod

class BaseModel(ABC):
    """
    Abstract base class for all digit recognition models in the project.
    Provides a standardized interface for training, evaluation, prediction, and serialization.
    """
    
    @abstractmethod
    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=10, batch_size=64, lr=0.01):
        """
        Train the neural network model on the provided dataset.
        """
        pass
        
    @abstractmethod
    def predict(self, X):
        """
        Predict class labels and probabilities for the input samples X.
        
        Args:
            X (np.ndarray): Input images of shape (N, 784) or (N, 1, 28, 28)
            
        Returns:
            predictions (np.ndarray): Predicted digit labels (N,)
            probabilities (np.ndarray): Softmax probabilities (N, 10)
        """
        pass
        
    @abstractmethod
    def save(self, filepath):
        """
        Serialize and save the model weights/parameters to disk.
        """
        pass
        
    @abstractmethod
    def load(self, filepath):
        """
        Load model weights/parameters from disk.
        """
        pass
