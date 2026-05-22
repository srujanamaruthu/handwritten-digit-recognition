import os
import gzip
import struct
import requests
import numpy as np

# A very stable mirror for MNIST dataset
MNIST_MIRROR = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz"
}

def download_file(url, filepath):
    """
    Download a file from url with a progress printout.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    print(f"Downloading {url} ...")
    response = requests.get(url, stream=True)
    if response.status_code == 200:
        with open(filepath, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"Saved to {filepath}")
    else:
        raise Exception(f"Failed to download {url}. Status code: {response.status_code}")

def parse_images(filepath):
    """
    Parse an MNIST images idx3-ubyte.gz file.
    Returns:
        np.ndarray of shape (N, 784), values in [0, 1]
    """
    with gzip.open(filepath, 'rb') as f:
        # Read header: magic number (4 bytes), num_images (4 bytes), rows (4 bytes), cols (4 bytes)
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid magic number {magic} in images file {filepath}")
            
        print(f"Parsing {num_images} images of size {rows}x{cols} from {os.path.basename(filepath)}...")
        # Read the raw byte data and convert to numpy array
        image_data = np.frombuffer(f.read(), dtype=np.uint8)
        # Reshape and normalize to [0, 1]
        images = image_data.reshape(num_images, rows * cols).astype(np.float32) / 255.0
        return images

def parse_labels(filepath):
    """
    Parse an MNIST labels idx1-ubyte.gz file.
    Returns:
        np.ndarray of shape (N,) with integer label indices
    """
    with gzip.open(filepath, 'rb') as f:
        # Read header: magic number (4 bytes), num_items (4 bytes)
        magic, num_items = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid magic number {magic} in labels file {filepath}")
            
        print(f"Parsing {num_items} labels from {os.path.basename(filepath)}...")
        labels = np.frombuffer(f.read(), dtype=np.uint8)
        return labels.astype(np.int64)

def load_mnist(data_dir='./data', val_split=10000):
    """
    Downloads (if necessary) and loads the MNIST dataset into memory.
    Splits the 60,000 training samples into training and validation sets.
    
    Args:
        data_dir (str): Directory where dataset will be stored.
        val_split (int): Number of samples from training set to use for validation.
        
    Returns:
        (X_train, y_train), (X_val, y_val), (X_test, y_test)
    """
    downloaded_paths = {}
    
    # Download files if they do not exist
    for key, filename in FILES.items():
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            url = MNIST_MIRROR + filename
            try:
                download_file(url, filepath)
            except Exception as e:
                # Fallback to secondary source
                backup_mirror = "https://raw.githubusercontent.com/gskielian/JPG-PNG-to-MNIST-NN-Format/master/"
                print(f"Primary mirror failed, trying backup mirror: {backup_mirror}...")
                download_file(backup_mirror + filename, filepath)
                
        downloaded_paths[key] = filepath
        
    # Parse images and labels
    X_train_full = parse_images(downloaded_paths["train_images"])
    y_train_full = parse_labels(downloaded_paths["train_labels"])
    X_test = parse_images(downloaded_paths["test_images"])
    y_test = parse_labels(downloaded_paths["test_labels"])
    
    # Create validation split
    if val_split > 0:
        # Shuffle training set before splitting
        np.random.seed(42)
        shuffled_indices = np.random.permutation(len(X_train_full))
        X_train_full = X_train_full[shuffled_indices]
        y_train_full = y_train_full[shuffled_indices]
        
        X_val = X_train_full[:val_split]
        y_val = y_train_full[:val_split]
        
        X_train = X_train_full[val_split:]
        y_train = y_train_full[val_split:]
    else:
        X_train = X_train_full
        y_train = y_train_full
        X_val, y_val = None, None
        
    print(f"Dataset successfully loaded!")
    print(f"  Training set size: {X_train.shape[0]}")
    if X_val is not None:
        print(f"  Validation set size: {X_val.shape[0]}")
    print(f"  Test set size: {X_test.shape[0]}")
    
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

if __name__ == "__main__":
    # Test data loader
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = load_mnist(data_dir='../data')
    print("Testing data loader successful!")
