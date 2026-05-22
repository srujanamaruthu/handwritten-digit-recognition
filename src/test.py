import argparse
import os
import matplotlib.pyplot as plt
import numpy as np
from src.data_loader import load_mnist

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained Digit Recognition model on the MNIST test set.")
    parser.add_argument(
        "--model",
        type=str,
        choices=["mlp", "cnn"],
        default="mlp",
        help="Type of model to test: 'mlp' (custom NumPy) or 'cnn' (PyTorch CNN). Default: mlp"
    )
    parser.add_argument(
        "--weights_path",
        type=str,
        default="",
        help="Path to the saved model weights. Defaults: models/mlp_weights.json or models/cnn_model.pth"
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
        help="Directory where models and results are stored. Default: ./models"
    )
    return parser.parse_args()

def calculate_confusion_matrix(y_true, y_pred, num_classes=10):
    """
    Computes a confusion matrix.
    """
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm

def print_classification_report(cm):
    """
    Computes and prints a beautiful classification report with precision, recall, and F1-score.
    """
    print("\n" + "="*65)
    print(f"{'Digit':<6} | {'Precision':<12} | {'Recall':<12} | {'F1-Score':<12} | {'Support':<10}")
    print("="*65)
    
    total_support = 0
    total_tp = 0
    precisions = []
    recalls = []
    f1s = []
    
    for i in range(10):
        tp = cm[i, i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp
        support = np.sum(cm[i, :])
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0.0 else 0.0
        
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        total_support += support
        total_tp += tp
        
        print(f"{i:<6} | {precision:<12.4f} | {recall:<12.4f} | {f1:<12.4f} | {support:<10d}")
        
    print("-"*65)
    
    # Macro averages
    macro_precision = np.mean(precisions)
    macro_recall = np.mean(recalls)
    macro_f1 = np.mean(f1s)
    
    # Weighted averages
    supports = np.sum(cm, axis=1)
    weights = supports / np.sum(supports)
    weighted_precision = np.sum(np.array(precisions) * weights)
    weighted_recall = np.sum(np.array(recalls) * weights)
    weighted_f1 = np.sum(np.array(f1s) * weights)
    
    accuracy = total_tp / total_support
    
    print(f"{'Accuracy':<6} | {'':<12} | {'':<12} | {accuracy:<12.4f} | {total_support:<10d}")
    print(f"{'Macro Avg':<6} | {macro_precision:<12.4f} | {macro_recall:<12.4f} | {macro_f1:<12.4f} | {total_support:<10d}")
    print(f"{'Weighted':<6} | {weighted_precision:<12.4f} | {weighted_recall:<12.4f} | {weighted_f1:<12.4f} | {total_support:<10d}")
    print("="*65 + "\n")

def plot_confusion_matrix(cm, model_name, save_path):
    """
    Saves a beautifully stylized visual confusion matrix to disk.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f'Confusion Matrix - {model_name.upper()} Model', fontsize=14, fontweight='bold', pad=15)
    plt.colorbar()
    
    tick_marks = np.arange(10)
    plt.xticks(tick_marks, tick_marks)
    plt.yticks(tick_marks, tick_marks)
    
    # Normalize matrix for display percentage
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Add values on cells
    thresh = cm.max() / 2.
    for i in range(10):
        for j in range(10):
            # Print integer and percentage
            text_color = "white" if cm[i, j] > thresh else "black"
            plt.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)",
                     horizontalalignment="center",
                     verticalalignment="center",
                     color=text_color,
                     fontsize=8)
            
    plt.tight_layout()
    plt.ylabel('True Class', fontsize=11, fontweight='bold')
    plt.xlabel('Predicted Class', fontsize=11, fontweight='bold')
    plt.grid(False)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Confusion matrix plot saved successfully to {save_path}")

def main():
    args = parse_args()
    
    # 1. Load MNIST dataset
    print("--- Loading MNIST Test Dataset ---")
    _, _, (X_test, y_test) = load_mnist(data_dir=args.data_dir)
    
    # 2. Setup path
    weights_path = args.weights_path
    if not weights_path:
        if args.model == "mlp":
            weights_path = os.path.join(args.models_dir, "mlp_weights.json")
        else:
            weights_path = os.path.join(args.models_dir, "cnn_model.pth")
            
    if not os.path.exists(weights_path):
        print(f"Error: Model weights not found at {weights_path}")
        print("Please train the model first using train.py.")
        return
        
    # 3. Select and load model
    print(f"\n--- Loading {args.model.upper()} Model ---")
    if args.model == "mlp":
        from src.nn.numpy_mlp import NumPyMLP
        model = NumPyMLP()
        model.load(weights_path)
    elif args.model == "cnn":
        from src.nn.pytorch_cnn import PyTorchCNN
        model = PyTorchCNN()
        model.load(weights_path)
        
    # 4. Predict on Test Set
    print("\n--- Running Evaluation on 10,000 Test Images ---")
    preds, _ = model.predict(X_test)
    
    # 5. Compute Metrics
    accuracy = np.mean(preds == y_test)
    print(f"\nOverall Test Accuracy: {accuracy * 100:.2f}%")
    
    cm = calculate_confusion_matrix(y_test, preds)
    print_classification_report(cm)
    
    # 6. Save Confusion Matrix
    cm_path = os.path.join(args.models_dir, f"{args.model}_confusion_matrix.png")
    plot_confusion_matrix(cm, args.model, cm_path)

if __name__ == "__main__":
    main()
