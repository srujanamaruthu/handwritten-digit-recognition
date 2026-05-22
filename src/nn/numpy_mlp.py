import numpy as np
import json
import os
from src.nn.base_model import BaseModel

class NumPyMLP(BaseModel):
    """
    Multi-Layer Perceptron (MLP) digit classifier implemented from scratch using NumPy.
    Architecture: Input (784) -> Dense (128) -> ReLU -> Dense (64) -> ReLU -> Dense (10) -> Softmax
    Optimizers: SGD with Momentum or Adam.
    """
    
    def __init__(self, input_dim=784, hidden_dims=[128, 64], output_dim=10):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        
        # Initialize network structure and weights
        self.weights = {}
        self.biases = {}
        self.layer_sizes = [input_dim] + hidden_dims + [output_dim]
        self.num_layers = len(self.layer_sizes) - 1
        
        self._initialize_weights()
        
    def _initialize_weights(self):
        """
        Initialize weights using He (Kaiming) initialization for layers with ReLU,
        and Xavier (Glorot) initialization for the output layer.
        Biases are initialized to zero.
        """
        np.random.seed(42) # For reproducibility
        
        for i in range(self.num_layers):
            n_in = self.layer_sizes[i]
            n_out = self.layer_sizes[i+1]
            
            # He Initialization for ReLU layers, Xavier for output layer
            if i == self.num_layers - 1:
                # Xavier initialization: Var(W) = 2 / (n_in + n_out)
                limit = np.sqrt(6.0 / (n_in + n_out))
                self.weights[f'W{i+1}'] = np.random.uniform(-limit, limit, size=(n_in, n_out))
            else:
                # He initialization: Var(W) = 2 / n_in
                std = np.sqrt(2.0 / n_in)
                self.weights[f'W{i+1}'] = np.random.randn(n_in, n_out) * std
                
            self.biases[f'b{i+1}'] = np.zeros((1, n_out))
            
    def _relu(self, Z):
        return np.maximum(0, Z)
        
    def _relu_derivative(self, A):
        # A is activation (ReLU(Z)), gradient is 1 where A > 0, else 0
        return (A > 0).astype(float)
        
    def _softmax(self, Z):
        # Numerical stability trick: subtract max(Z)
        exp_Z = np.exp(Z - np.max(Z, axis=1, keepdims=True))
        return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)
        
    def _forward(self, X):
        """
        Perform forward propagation.
        Returns:
            activations (dict): Activations for each layer (A0 = X, A1, A2, etc.)
            zs (dict): Pre-activation values for each layer (Z1, Z2, etc.)
        """
        activations = {'A0': X}
        zs = {}
        
        curr_activation = X
        for i in range(self.num_layers):
            W = self.weights[f'W{i+1}']
            b = self.biases[f'b{i+1}']
            
            Z = np.dot(curr_activation, W) + b
            zs[f'Z{i+1}'] = Z
            
            if i == self.num_layers - 1:
                curr_activation = self._softmax(Z)
            else:
                curr_activation = self._relu(Z)
                
            activations[f'A{i+1}'] = curr_activation
            
        return activations, zs
        
    def _one_hot(self, y):
        one_hot = np.zeros((y.size, self.output_dim))
        one_hot[np.arange(y.size), y] = 1
        return one_hot
        
    def _compute_loss(self, A_out, Y_one_hot, l2_reg=0.0):
        """
        Compute cross-entropy loss with optional L2 regularization.
        """
        m = A_out.shape[0]
        # Add epsilon to prevent log(0)
        loss = -np.sum(Y_one_hot * np.log(A_out + 1e-15)) / m
        
        # Add L2 Regularization penalty
        if l2_reg > 0:
            l2_sum = sum(np.sum(np.square(W)) for W in self.weights.values())
            loss += (l2_reg / (2 * m)) * l2_sum
            
        return loss
        
    def _backward(self, activations, zs, Y_one_hot, l2_reg=0.0):
        """
        Perform backpropagation.
        Returns:
            grads_w (dict): Gradients for weights.
            grads_b (dict): Gradients for biases.
        """
        m = Y_one_hot.shape[0]
        grads_w = {}
        grads_b = {}
        
        # Output layer error: dZ = (A_out - Y)
        # Note: True for Cross-Entropy loss combined with Softmax activation
        dZ = activations[f'A{self.num_layers}'] - Y_one_hot
        
        for i in reversed(range(self.num_layers)):
            A_prev = activations[f'A{i}']
            W = self.weights[f'W{i+1}']
            
            # Gradients for layer i+1
            grads_w[f'dW{i+1}'] = np.dot(A_prev.T, dZ) / m
            if l2_reg > 0:
                grads_w[f'dW{i+1}'] += (l2_reg / m) * W
                
            grads_b[f'db{i+1}'] = np.sum(dZ, axis=0, keepdims=True) / m
            
            # Error for next backward layer (if any)
            if i > 0:
                dA = np.dot(dZ, W.T)
                dZ = dA * self._relu_derivative(activations[f'A{i}'])
                
        return grads_w, grads_b
        
    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=20, batch_size=64, lr=0.01, l2_reg=0.0001, optimizer='adam'):
        """
        Train the MLP on the input training dataset.
        """
        m = X_train.shape[0]
        y_train_one_hot = self._one_hot(y_train)
        
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        # Optimization parameter initializations
        if optimizer == 'adam':
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            m_w = {k: np.zeros_like(v) for k, v in self.weights.items()}
            v_w = {k: np.zeros_like(v) for k, v in self.weights.items()}
            m_b = {k: np.zeros_like(v) for k, v in self.biases.items()}
            v_b = {k: np.zeros_like(v) for k, v in self.biases.items()}
            t = 0
        elif optimizer == 'sgd_momentum':
            beta = 0.9
            v_w = {k: np.zeros_like(v) for k, v in self.weights.items()}
            v_b = {k: np.zeros_like(v) for k, v in self.biases.items()}
            
        print(f"Training NumPy MLP with {optimizer} optimizer. Train size: {m}")
        
        for epoch in range(epochs):
            # Shuffle the data
            shuffled_indices = np.random.permutation(m)
            X_shuffled = X_train[shuffled_indices]
            y_shuffled = y_train[shuffled_indices]
            y_shuffled_one_hot = y_train_one_hot[shuffled_indices]
            
            # Mini-batch loop
            for b_start in range(0, m, batch_size):
                b_end = min(b_start + batch_size, m)
                X_batch = X_shuffled[b_start:b_end]
                y_batch_one_hot = y_shuffled_one_hot[b_start:b_end]
                
                # Forward Pass
                activations, zs = self._forward(X_batch)
                
                # Backward Pass
                grads_w, grads_b = self._backward(activations, zs, y_batch_one_hot, l2_reg)
                
                # Update Parameters
                if optimizer == 'adam':
                    t += 1
                    for i in range(self.num_layers):
                        w_key, b_key = f'W{i+1}', f'b{i+1}'
                        dw_key, db_key = f'dW{i+1}', f'db{i+1}'
                        
                        # Update biased first moment estimate
                        m_w[w_key] = beta1 * m_w[w_key] + (1 - beta1) * grads_w[dw_key]
                        m_b[b_key] = beta1 * m_b[b_key] + (1 - beta1) * grads_b[db_key]
                        
                        # Update biased second raw moment estimate
                        v_w[w_key] = beta2 * v_w[w_key] + (1 - beta2) * np.square(grads_w[dw_key])
                        v_b[b_key] = beta2 * v_b[b_key] + (1 - beta2) * np.square(grads_b[db_key])
                        
                        # Compute bias-corrected first moment estimate
                        m_w_corrected = m_w[w_key] / (1 - beta1 ** t)
                        m_b_corrected = m_b[b_key] / (1 - beta1 ** t)
                        
                        # Compute bias-corrected second raw moment estimate
                        v_w_corrected = v_w[w_key] / (1 - beta2 ** t)
                        v_b_corrected = v_b[b_key] / (1 - beta2 ** t)
                        
                        # Update parameters
                        self.weights[w_key] -= lr * m_w_corrected / (np.sqrt(v_w_corrected) + eps)
                        self.biases[b_key] -= lr * m_b_corrected / (np.sqrt(v_b_corrected) + eps)
                        
                elif optimizer == 'sgd_momentum':
                    for i in range(self.num_layers):
                        w_key, b_key = f'W{i+1}', f'b{i+1}'
                        dw_key, db_key = f'dW{i+1}', f'db{i+1}'
                        
                        # Update momentum velocities
                        v_w[w_key] = beta * v_w[w_key] + (1 - beta) * grads_w[dw_key]
                        v_b[b_key] = beta * v_b[b_key] + (1 - beta) * grads_b[db_key]
                        
                        # Update parameters
                        self.weights[w_key] -= lr * v_w[w_key]
                        self.biases[b_key] -= lr * v_b[b_key]
                else: # Vanilla SGD
                    for i in range(self.num_layers):
                        w_key, b_key = f'W{i+1}', f'b{i+1}'
                        dw_key, db_key = f'dW{i+1}', f'db{i+1}'
                        self.weights[w_key] -= lr * grads_w[dw_key]
                        self.biases[b_key] -= lr * grads_b[db_key]
                        
            # Evaluate performance at the end of the epoch
            # Training metrics
            train_activations, _ = self._forward(X_train)
            train_loss = self._compute_loss(train_activations[f'A{self.num_layers}'], y_train_one_hot, l2_reg)
            train_preds = np.argmax(train_activations[f'A{self.num_layers}'], axis=1)
            train_acc = np.mean(train_preds == y_train)
            
            history['train_loss'].append(float(train_loss))
            history['train_acc'].append(float(train_acc))
            
            eval_str = f"Epoch {epoch+1:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%"
            
            # Validation metrics (if provided)
            if X_val is not None and y_val is not None:
                val_one_hot = self._one_hot(y_val)
                val_activations, _ = self._forward(X_val)
                val_loss = self._compute_loss(val_activations[f'A{self.num_layers}'], val_one_hot, l2_reg)
                val_preds = np.argmax(val_activations[f'A{self.num_layers}'], axis=1)
                val_acc = np.mean(val_preds == y_val)
                
                history['val_loss'].append(float(val_loss))
                history['val_acc'].append(float(val_acc))
                eval_str += f" | Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%"
                
            print(eval_str)
            
        return history
        
    def predict(self, X):
        """
        Inference on input sample X of shape (N, 784).
        """
        # Ensure correct shape
        if X.ndim == 1:
            X = X.reshape(1, -1)
            
        activations, _ = self._forward(X)
        probabilities = activations[f'A{self.num_layers}']
        predictions = np.argmax(probabilities, axis=1)
        
        return predictions, probabilities
        
    def save(self, filepath):
        """
        Save the model structure and weights/biases to a JSON file.
        This enables super-easy weight inspection and JavaScript imports.
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Convert NumPy arrays to lists for JSON serialization
        model_data = {
            'input_dim': self.input_dim,
            'hidden_dims': self.hidden_dims,
            'output_dim': self.output_dim,
            'weights': {k: v.tolist() for k, v in self.weights.items()},
            'biases': {k: v.tolist() for k, v in self.biases.items()}
        }
        
        with open(filepath, 'w') as f:
            json.dump(model_data, f, indent=4)
        print(f"Model successfully saved to {filepath}")
        
    def load(self, filepath):
        """
        Load model parameters from a JSON file.
        """
        with open(filepath, 'r') as f:
            model_data = json.load(f)
            
        self.input_dim = model_data['input_dim']
        self.hidden_dims = model_data['hidden_dims']
        self.output_dim = model_data['output_dim']
        self.layer_sizes = [self.input_dim] + self.hidden_dims + [self.output_dim]
        self.num_layers = len(self.layer_sizes) - 1
        
        # Load weights and biases, converting lists back to NumPy arrays
        self.weights = {k: np.array(v) for k, v in model_data['weights'].items()}
        self.biases = {k: np.array(v) for k, v in model_data['biases'].items()}
        print(f"Model successfully loaded from {filepath}")
