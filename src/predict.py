import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def parse_args():
    parser = argparse.ArgumentParser(description="Predict the digit in a custom handwritten image.")
    parser.add_argument(
        "image_path",
        type=str,
        help="Path to the custom image file."
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["mlp", "cnn"],
        default="mlp",
        help="Type of model to use: 'mlp' (NumPy) or 'cnn' (PyTorch). Default: mlp"
    )
    parser.add_argument(
        "--weights_path",
        type=str,
        default="",
        help="Path to the saved model weights. Default: models/mlp_weights.json or models/cnn_model.pth"
    )
    parser.add_argument(
        "--models_dir",
        type=str,
        default="./models",
        help="Directory where models are saved. Default: ./models"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./models",
        help="Directory to save the preprocessed image. Default: ./models"
    )
    return parser.parse_args()

def preprocess_image(image_input, output_preview_path=None):
    """
    Applies the exact MNIST preprocessing to a custom image:
    1. Load image and convert to grayscale (supports both file paths and PIL Image objects).
    2. Dynamically determine if the background is light or dark, binarize,
       and ensure the digit is white (values > 0) on a black background (0).
    3. Crop the image tightly around the binarized digit.
    4. Resize the cropped digit to fit within a 20x20 grid while maintaining aspect ratio.
    5. Center the 20x20 digit inside a 28x28 frame based on its Center of Mass.
    6. Normalize values to [0, 1].
    """
    # 1. Load image and convert to grayscale
    try:
        if isinstance(image_input, Image.Image):
            img = image_input.convert('L')
        else:
            img = Image.open(image_input).convert('L')
    except Exception as e:
        raise Exception(f"Failed to open image input: {e}")
        
    img_np = np.array(img, dtype=np.float32)
    
    # 2. Threshold and Auto-Invert
    # Calculate average pixel value along the edges to estimate background color
    h, w = img_np.shape
    edge_pixels = np.concatenate([
        img_np[0, :],      # Top edge
        img_np[-1, :],     # Bottom edge
        img_np[:, 0],      # Left edge
        img_np[:, -1]      # Right edge
    ])
    avg_edge = np.mean(edge_pixels)
    
    # If the edge background is bright (white paper), invert the image so the digit is white on black
    if avg_edge > 127:
        img_np = 255.0 - img_np
        
    # Binarize using a simple threshold (can be adjusted or made adaptive)
    # Clear out noise below a threshold
    thresh = np.max(img_np) * 0.4
    binary_img = (img_np > thresh).astype(np.uint8) * 255
    
    # 3. Crop tightly to bounding box
    rows = np.any(binary_img, axis=1)
    cols = np.any(binary_img, axis=0)
    
    if not np.any(rows) or not np.any(cols):
        # Empty image, return black 28x28
        return np.zeros(784, dtype=np.float32), np.zeros((28, 28), dtype=np.float32)
        
    ymin, ymax = np.where(rows)[0][[0, -1]]
    xmin, xmax = np.where(cols)[0][[0, -1]]
    
    cropped_binary = binary_img[ymin:ymax+1, xmin:xmax+1]
    
    # 4. Resize to fit inside a 20x20 box, keeping aspect ratio
    cropped_pil = Image.fromarray(cropped_binary)
    cw, ch = cropped_pil.size
    
    if cw > ch:
        new_w = 20
        new_h = int(round(ch * (20.0 / cw)))
        new_h = max(1, new_h)
    else:
        new_h = 20
        new_w = int(round(cw * (20.0 / ch)))
        new_w = max(1, new_w)
        
    resized_digit = cropped_pil.resize((new_w, new_h), Image.Resampling.BICUBIC)
    resized_np = np.array(resized_digit, dtype=np.float32)
    
    # 5. Center by Center of Mass (Centroid) inside 28x28 frame
    # Create an empty 28x28 canvas
    canvas = np.zeros((28, 28), dtype=np.float32)
    
    # Place the resized digit roughly in the middle of a 28x28 canvas first
    start_y = (28 - new_h) // 2
    start_x = (28 - new_w) // 2
    canvas[start_y:start_y+new_h, start_x:start_x+new_w] = resized_np
    
    # Find Center of Mass of the canvas
    y_coords, x_coords = np.where(canvas > 0)
    if len(x_coords) > 0:
        cy, cx = np.mean(y_coords), np.mean(x_coords)
        
        # Calculate shifts to move Center of Mass to exact center (14, 14)
        shift_y = int(round(14.0 - cy))
        shift_x = int(round(14.0 - cx))
        
        # Apply the shifts using np.roll, padding with zeros
        # We roll the indices but must make sure we don't wrap around
        shifted_canvas = np.zeros_like(canvas)
        for y in range(28):
            for x in range(28):
                ny, nx = y + shift_y, x + shift_x
                if 0 <= ny < 28 and 0 <= nx < 28:
                    shifted_canvas[ny, nx] = canvas[y, x]
        canvas = shifted_canvas
        
    # Normalize to [0, 1]
    final_img = canvas / 255.0
    
    # Save preview image if path is given
    if output_preview_path:
        os.makedirs(os.path.dirname(output_preview_path), exist_ok=True)
        # Scale to 0-255 uint8 and save
        preview = (final_img * 255.0).astype(np.uint8)
        Image.fromarray(preview).save(output_preview_path)
        print(f"Preprocessed preview image saved to {output_preview_path}")
        
    # Return flat 784 array and 2D 28x28 matrix
    return final_img.flatten(), final_img

def plot_prediction_result(orig_image_path, preprocessed_img, probabilities, predicted_label, save_path):
    """
    Plots a high-quality visualization of the prediction:
    Shows original image, preprocessed 28x28 matrix, and the prediction confidence chart.
    """
    plt.figure(figsize=(15, 5))
    
    # 1. Original image
    plt.subplot(1, 3, 1)
    orig_img = Image.open(orig_image_path)
    plt.imshow(orig_img, cmap='gray' if orig_img.mode == 'L' else None)
    plt.title("Original Input Image", fontsize=11, fontweight='bold')
    plt.axis('off')
    
    # 2. Preprocessed image (28x28 grid)
    plt.subplot(1, 3, 2)
    plt.imshow(preprocessed_img, cmap='gray', vmin=0, vmax=1)
    plt.title("Preprocessed MNIST Input (28x28)", fontsize=11, fontweight='bold')
    plt.axis('off')
    # Add light grid overlay
    plt.gca().set_xticks(np.arange(-.5, 28, 1), minor=True)
    plt.gca().set_yticks(np.arange(-.5, 28, 1), minor=True)
    plt.grid(which='minor', color='red', linestyle='-', linewidth=0.25, alpha=0.3)
    
    # 3. Confidence Bars
    plt.subplot(1, 3, 3)
    digits = np.arange(10)
    bars = plt.bar(digits, probabilities * 100, color='#60a5fa', edgecolor='#2563eb', alpha=0.8)
    # Highlight the predicted digit in green
    bars[predicted_label].set_color('#34d399')
    bars[predicted_label].set_edgecolor('#059669')
    
    plt.title(f"Prediction: {predicted_label} (Confidence: {probabilities[predicted_label]*100:.1f}%)",
              fontsize=12, fontweight='bold')
    plt.xlabel("Digit")
    plt.ylabel("Confidence (%)")
    plt.xticks(digits)
    plt.ylim(0, 105)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    
    # Add values on top of bars
    for bar in bars:
        height = bar.get_height()
        if height > 1:
            plt.text(bar.get_x() + bar.get_width()/2.0, height + 1.5, f"{height:.1f}%",
                     ha='center', va='bottom', fontsize=8, fontweight='bold')
            
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Prediction visualization chart saved to {save_path}")

def main():
    args = parse_args()
    
    # Validate image path
    if not os.path.exists(args.image_path):
        print(f"Error: Custom image file not found at {args.image_path}")
        return
        
    # Resolve weights path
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
        
    # Load model
    print(f"--- Loading {args.model.upper()} Model ---")
    if args.model == "mlp":
        from src.nn.numpy_mlp import NumPyMLP
        model = NumPyMLP()
        model.load(weights_path)
    elif args.model == "cnn":
        from src.nn.pytorch_cnn import PyTorchCNN
        model = PyTorchCNN()
        model.load(weights_path)
        
    # Preprocess image
    preview_filename = f"preprocessed_{os.path.basename(args.image_path)}"
    preview_path = os.path.join(args.output_dir, preview_filename)
    
    print("\n--- Preprocessing Custom Image ---")
    flat_img, img_2d = preprocess_image(args.image_path, output_preview_path=preview_path)
    
    # Predict
    print("\n--- Running Prediction ---")
    preds, probabilities = model.predict(flat_img)
    predicted_label = preds[0]
    conf = probabilities[0][predicted_label]
    
    print(f"\nResult:")
    print(f"  Predicted Digit: {predicted_label}")
    print(f"  Confidence:      {conf * 100:.2f}%")
    print(f"  All Probabilities:")
    for digit, prob in enumerate(probabilities[0]):
        indicator = " <-- (PREDICTED)" if digit == predicted_label else ""
        print(f"    Digit {digit}: {prob * 100:6.2f}%{indicator}")
        
    # Plot and save
    chart_filename = f"prediction_chart_{os.path.splitext(os.path.basename(args.image_path))[0]}.png"
    chart_path = os.path.join(args.output_dir, chart_filename)
    plot_prediction_result(args.image_path, img_2d, probabilities[0], predicted_label, chart_path)

if __name__ == "__main__":
    main()
