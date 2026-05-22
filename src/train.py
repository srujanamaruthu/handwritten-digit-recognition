import argparse
import os
import matplotlib.pyplot as plt
import numpy as np
from src.data_loader import load_mnist

def parse_args():
    parser = argparse.ArgumentParser(description="Train a Neural Network for Handwritten Digit Recognition.")
    parser.add_argument(
        "--model",
        type=str,
        choices=["mlp", "cnn"],
        default="mlp",
        help="Type of neural network model to train: 'mlp' (custom NumPy) or 'cnn' (PyTorch CNN). Default: mlp"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Number of training epochs. Default: 15"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for training. Default: 64"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Learning rate. Default: 0.001"
    )
    parser.add_argument(
        "--l2",
        type=float,
        default=0.0001,
        help="L2 regularization rate (only for MLP). Default: 0.0001"
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        choices=["adam", "sgd_momentum", "sgd"],
        default="adam",
        help="Optimizer type (only for MLP). Default: adam"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data",
        help="Directory to save/load MNIST dataset. Default: ./data"
    )
    parser.add_argument(
        "--models_dir",
        type=str,
        default="./models",
        help="Directory to save trained weights and training curves. Default: ./models"
    )
    return parser.parse_args()

def plot_training_history(history, model_name, save_path):
    """
    Plots a beautiful training and validation loss and accuracy curve.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(14, 5))
    
    # Loss plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'o-', color='#3b82f6', label='Training Loss')
    if 'val_loss' in history and len(history['val_loss']) > 0:
        plt.plot(epochs, history['val_loss'], 's-', color='#ef4444', label='Validation Loss')
    plt.title(f'{model_name.upper()} Loss over Epochs', fontsize=12, fontweight='bold', pad=10)
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    
    # Accuracy plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, [a * 100 for a in history['train_acc']], 'o-', color='#10b981', label='Training Accuracy')
    if 'val_acc' in history and len(history['val_acc']) > 0:
        plt.plot(epochs, [a * 100 for a in history['val_acc']], 's-', color='#f59e0b', label='Validation Accuracy')
    plt.title(f'{model_name.upper()} Accuracy over Epochs', fontsize=12, fontweight='bold', pad=10)
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Training curves saved successfully to {save_path}")

def main():
    args = parse_args()
    
    # 1. Load MNIST dataset
    print("--- Loading MNIST dataset ---")
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_mnist(data_dir=args.data_dir)
    
    # 2. Select and initialize model
    print(f"\n--- Initializing {args.model.upper()} Model ---")
    if args.model == "mlp":
        from src.nn.numpy_mlp import NumPyMLP
        model = NumPyMLP(input_dim=784, hidden_dims=[128, 64], output_dim=10)
        
        # Train model
        history = model.train(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            l2_reg=args.l2,
            optimizer=args.optimizer
        )
        weights_filename = "mlp_weights.json"
        
    elif args.model == "cnn":
        try:
            from src.nn.pytorch_cnn import PyTorchCNN
            model = PyTorchCNN()
        except ImportError as e:
            print("Error: PyTorch is required for running the CNN model but could not be imported.")
            print("Make sure PyTorch and torchvision are installed correctly.")
            return
            
        # Train model
        history = model.train(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr
        )
        weights_filename = "cnn_model.pth"
        
    # 3. Save model weights
    weights_path = os.path.join(args.models_dir, weights_filename)
    print(f"\n--- Saving Trained Weights ---")
    model.save(weights_path)
    
    # 4. Plot and save history curves
    plot_path = os.path.join(args.models_dir, f"{args.model}_training_curves.png")
    plot_training_history(history, args.model, plot_path)
    
    # 5. Final evaluation summary
    print(f"\n--- Training Complete! ---")
    final_train_acc = history['train_acc'][-1] * 100
    print(f"Final Training Accuracy: {final_train_acc:.2f}%")
    if 'val_acc' in history and len(history['val_acc']) > 0:
        final_val_acc = history['val_acc'][-1] * 100
        print(f"Final Validation Accuracy: {final_val_acc:.2f}%")

if __name__ == "__main__":
    main()
