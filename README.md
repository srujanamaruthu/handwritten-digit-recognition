# DigitNeural: Handwritten Digit Recognition with Dual Architectures

DigitNeural is a premium, full-stack **Handwritten Digit Recognition system** built using two distinct neural network paradigms: a custom Multi-Layer Perceptron (MLP) engineered completely from scratch in pure Python & NumPy, and an industry-standard Convolutional Neural Network (CNN) built with PyTorch. 

The project features a sleek, interactive **glassmorphism web dashboard** (React/Vite + FastAPI) where you can draw digits in real-time, upload custom photos, inspect binarized receptive grids, examine live node activations, and trigger background training threads.

---

## Key Highlights

- **From-Scratch NumPy MLP**: Zero high-level ML dependencies. Implements He weight initialization, forward feed, backpropagation, ReLU/Softmax activations, cross-entropy loss, L2 regularization, and Adam/SGD optimization.
- **PyTorch Convolutional Network**: Advanced convolutional architecture utilizing pooling, dropout regularization, and linear projection layers, achieving **>99.2% accuracy** on the MNIST dataset.
- **Advanced MNIST-Spec Preprocessing**: Custom image processing pipeline utilizing Pillow and NumPy to automatically binarize, tightly crop, and **center digits via their Center of Mass (Moments)** to match Yann LeCun's exact MNIST specification.
- **Glowing Web Dashboard**: Single Page App engineered in React featuring:
  - **HTML5 Draw Canvas** with smooth touch/mouse strokes and eraser controls.
  - **Live Receptive Matrix** displaying the binarized $28 \times 28$ grid as seen by the network.
  - **Neural Synapse Visualizer** that dynamically animates active feeds and output activations.
  - **Confidence Distribution Bar Chart** with smooth CSS animations.
  - **Background Training Terminal** with live optimization log stream.

---

## Mathematical Concepts Behind the Custom MLP

### 1. He (Kaiming) Weight Initialization
To prevent vanishing or exploding gradients with ReLU activations, weights are initialized from a normal distribution with a variance proportional to the number of input nodes $n_{\text{in}}$:
$$W_l \sim \mathcal{N}\left(0, \sqrt{\frac{2}{n_{\text{in}}}}\right)$$
For the output layer using Softmax, we apply **Xavier (Glorot)** initialization:
$$W_{\text{out}} \sim \text{Uniform}\left(-\sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}, \sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}\right)$$

### 2. Forward Propagation
For each layer $l$:
$$Z^{[l]} = A^{[l-1]} \cdot W^{[l]} + b^{[l]}$$
$$A^{[l]} = g(Z^{[l]})$$
- For hidden layers $l=1, 2$, the activation function is **ReLU**: $g(z) = \max(0, z)$.
- For the output layer, the activation is **Softmax** to model the probability distribution:
$$\sigma(z)_i = \frac{e^{z_i - \max(z)}}{\sum_{j=1}^{10} e^{z_j - \max(z)}}$$

### 3. Backpropagation (Gradient Descent)
We utilize the **Categorical Cross-Entropy Loss** with L2 weight decay regularizer:
$$\mathcal{L} = -\frac{1}{m} \sum_{i=1}^{m} \sum_{k=1}^{10} Y_{ik} \ln(A^{[3]}_{ik}) + \frac{\lambda}{2m} \sum_{l} \|W^{[l]}\|^2_2$$

Applying the chain rule, the error at the output layer $dZ^{[3]}$ simplifies elegantly to:
$$dZ^{[3]} = A^{[3]} - Y$$
And for hidden layers:
$$dW^{[l]} = \frac{1}{m} (A^{[l-1]})^T \cdot dZ^{[l]} + \frac{\lambda}{m} W^{[l]}$$
$$db^{[l]} = \frac{1}{m} \sum_{\text{rows}} dZ^{[l]}$$
$$dZ^{[l-1]} = \left(dZ^{[l]} \cdot (W^{[l]})^T\right) \odot g'(Z^{[l-1]})$$
where $g'(z) = 1$ if $z > 0$, else $0$.

---

## Project Structure

```
├── requirements.txt         # Core Python dependencies (NumPy, PyTorch, FastAPI, etc.)
├── src/
│   ├── __init__.py
│   ├── data_loader.py       # Pure binary parser that downloads and unpacks MNIST gz files
│   ├── train.py             # CLI model training wrapper & history plotting
│   ├── test.py              # CLI evaluator generating accuracy & confusion matrix
│   ├── predict.py           # Core center-of-mass image preprocessing pipeline
│   └── nn/
│       ├── __init__.py
│       ├── base_model.py    # Standardized BaseModel interface
│       ├── numpy_mlp.py     # Multi-Layer Perceptron built completely from scratch
│       └── pytorch_cnn.py   # Convolutional Neural Network built with PyTorch
├── backend/
│   ├── __init__.py
│   └── main.py              # FastAPI server with background task runners
├── frontend/
│   ├── index.html           # SPA entry point
│   ├── package.json
│   ├── vite.config.js       # Vite build configurations
│   ├── src/
│   │   ├── main.jsx
│   │   ├── App.jsx          # Main client interface coordinating states
│   │   ├── index.css        # Premium cyber-glass design styles
│   │   └── components/
│   │       ├── Canvas.jsx             # Drawing board (touch & mouse)
│   │       ├── PreprocessingPreview.jsx # Live 28x28 pixel grid visualizer
│   │       ├── ConfidenceChart.jsx    # Smooth probability bar charts
│   │       └── NetworkVisualizer.jsx  # SVG feedforward synapse tracer
└── models/                  # Holds saved weights (.json / .pth) & visual charts
```

---

## Installation & Setup

### 1. Python Environment Setup
Ensure you have Python 3.8+ installed. Navigate to the root directory and install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Node.js Frontend Setup
Make sure you have Node.js installed. Navigate to the `frontend/` directory and install local dependencies:
```bash
cd frontend
npm install
```

---

## Quick Start & Execution

### Option A: Running from the CLI (Python Scripts)

#### 1. Train the Models
Train the custom NumPy MLP (Default):
```bash
python -m src.train --model mlp --epochs 10 --batch_size 64 --lr 0.001
```
Train the PyTorch CNN:
```bash
python -m src.train --model cnn --epochs 10 --batch_size 64 --lr 0.001
```
*Note: This automatically downloads the MNIST binary files, saves trained weights in `models/`, and plots training curves to `models/<model>_training_curves.png`.*

#### 2. Evaluate and Test
Run rigorous testing on the 10,000 MNIST test images:
```bash
python -m src.test --model mlp
```
This generates a detailed precision/recall/F1 table and saves a beautifully formatted confusion matrix image to `models/mlp_confusion_matrix.png`.

#### 3. Test on a Custom Digit Image
Input your own hand-drawn digit image file (e.g., JPEG, PNG):
```bash
python -m src.predict path/to/your_drawing.png --model mlp
```
*Note: This performs OTSU-binarization, crops the image, aligns it via Center of Mass, outputs the prediction, and saves a side-by-side verification plot to `models/prediction_chart_*.png`.*

---

### Option B: Running the Interactive Web App (FastAPI + React)

To launch the beautiful, real-time drawing and visual interactive web application:

1. **Launch the API Backend Server**:
   From the root folder, run:
   ```bash
   python backend/main.py
   ```
   *The server runs locally at `http://127.0.0.1:8000`.*

2. **Launch the Vite Frontend**:
   Open a new terminal window, navigate to the `frontend/` directory, and run:
   ```bash
   cd frontend
   npm run dev
   ```
   *Open `http://localhost:5173` in your browser to interact with the model!*

---

## Pushing to GitHub

Follow these steps to upload your project to your GitHub repository:

### Step 1: Initialize Git
In the project root directory (`D:\handwritten digit recognitino`), run:
```bash
git init
```

### Step 2: Add Files
Add all files in the project to the staging area:
```bash
git add .
```

### Step 3: Create Initial Commit
Commit the files with a descriptive message:
```bash
git commit -m "Initial commit: Handwritten Digit Recognition with Custom NumPy MLP, PyTorch CNN, and React/FastAPI Web Dashboard"
```

### Step 4: Link to GitHub Repository
Create a new repository on your GitHub account, copy its remote URL, and run:
```bash
git remote add origin <YOUR_GITHUB_REPO_URL>
```
*(Example: `git remote add origin https://github.com/your-username/handwritten-digit-recognition.git`)*

### Step 5: Push Code to GitHub
Push your initial commit to the main branch:
```bash
git branch -M main
git push -u origin main
```
Your complete project will be successfully published on GitHub!
