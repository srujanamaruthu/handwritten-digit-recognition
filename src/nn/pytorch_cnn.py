import numpy as np
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from src.nn.base_model import BaseModel

class PyTorchCNN(BaseModel):
    """
    Convolutional Neural Network (CNN) digit classifier implemented using PyTorch.
    Architecture:
        Input (1x28x28)
        -> Conv2D(32, 3x3, pad=1) -> ReLU -> MaxPool(2x2)
        -> Conv2D(64, 3x3, pad=1) -> ReLU -> MaxPool(2x2) -> Dropout(0.25)
        -> Flatten -> Dense(128) -> ReLU -> Dropout(0.5)
        -> Dense(10) -> Softmax (via log_softmax/softmax)
    """
    
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            # Conv block 1
            self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
            # Conv block 2
            self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
            # Pooling and regularization
            self.pool = nn.MaxPool2d(2, 2)
            self.dropout1 = nn.Dropout(0.25)
            self.dropout2 = nn.Dropout(0.5)
            # Fully connected layers
            self.fc1 = nn.Linear(64 * 7 * 7, 128)
            self.fc2 = nn.Linear(128, 10)
            
        def forward(self, x):
            # Input shape: (N, 1, 28, 28)
            x = self.pool(F.relu(self.conv1(x))) # Output: (N, 32, 14, 14)
            x = self.pool(F.relu(self.conv2(x))) # Output: (N, 64, 7, 7)
            x = self.dropout1(x)
            x = x.view(-1, 64 * 7 * 7)           # Output: (N, 3136)
            x = F.relu(self.fc1(x))              # Output: (N, 128)
            x = self.dropout2(x)
            x = self.fc2(x)                      # Output: (N, 10) (logits)
            return x

    def __init__(self):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.Net().to(self.device)
        
    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=10, batch_size=64, lr=0.001):
        """
        Train the CNN using the PyTorch model.
        
        Args:
            X_train (np.ndarray): Shape (N, 784) or (N, 1, 28, 28)
            y_train (np.ndarray): Shape (N,)
            X_val (np.ndarray, optional): Shape (M, 784) or (M, 1, 28, 28)
            y_val (np.ndarray, optional): Shape (M,)
        """
        # Reshape inputs to (N, 1, 28, 28) if flat
        if X_train.ndim == 2:
            X_train_tensor = torch.tensor(X_train.reshape(-1, 1, 28, 28), dtype=torch.float32)
        else:
            X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
            
        y_train_tensor = torch.tensor(y_train, dtype=torch.long)
        
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        val_loader = None
        if X_val is not None and y_val is not None:
            if X_val.ndim == 2:
                X_val_tensor = torch.tensor(X_val.reshape(-1, 1, 28, 28), dtype=torch.float32)
            else:
                X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
            y_val_tensor = torch.tensor(y_val, dtype=torch.long)
            val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
            
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        print(f"Training PyTorch CNN on {self.device}. Train size: {X_train.shape[0]}")
        
        for epoch in range(epochs):
            self.model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
                
            epoch_loss = running_loss / total
            epoch_acc = correct / total
            
            history['train_loss'].append(epoch_loss)
            history['train_acc'].append(epoch_acc)
            
            eval_str = f"Epoch {epoch+1:02d}/{epochs:02d} | Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc*100:.2f}%"
            
            if val_loader is not None:
                self.model.eval()
                val_loss = 0.0
                val_correct = 0
                val_total = 0
                
                with torch.no_grad():
                    for inputs, targets in val_loader:
                        inputs, targets = inputs.to(self.device), targets.to(self.device)
                        outputs = self.model(inputs)
                        loss = criterion(outputs, targets)
                        
                        val_loss += loss.item() * inputs.size(0)
                        _, predicted = outputs.max(1)
                        val_total += targets.size(0)
                        val_correct += predicted.eq(targets).sum().item()
                        
                epoch_val_loss = val_loss / val_total
                epoch_val_acc = val_correct / val_total
                
                history['val_loss'].append(epoch_val_loss)
                history['val_acc'].append(epoch_val_acc)
                eval_str += f" | Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc*100:.2f}%"
                
            print(eval_str)
            
        return history
        
    def predict(self, X):
        """
        Perform inference on input samples X.
        
        Args:
            X (np.ndarray): Shape (N, 784) or (N, 1, 28, 28)
        """
        self.model.eval()
        
        # Reshape if flat
        if X.ndim == 1:
            X_tensor = torch.tensor(X.reshape(1, 1, 28, 28), dtype=torch.float32)
        elif X.ndim == 2:
            X_tensor = torch.tensor(X.reshape(-1, 1, 28, 28), dtype=torch.float32)
        else:
            X_tensor = torch.tensor(X, dtype=torch.float32)
            
        X_tensor = X_tensor.to(self.device)
        
        with torch.no_grad():
            logits = self.model(X_tensor)
            probabilities = F.softmax(logits, dim=1)
            predictions = torch.argmax(probabilities, dim=1)
            
        return predictions.cpu().numpy(), probabilities.cpu().numpy()
        
    def save(self, filepath):
        """
        Save the model state dict to disk.
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(self.model.state_dict(), filepath)
        print(f"Model state dict successfully saved to {filepath}")
        
    def load(self, filepath):
        """
        Load the model state dict from disk.
        """
        self.model.load_state_dict(torch.load(filepath, map_location=self.device))
        self.model.eval()
        print(f"Model state dict successfully loaded from {filepath}")
