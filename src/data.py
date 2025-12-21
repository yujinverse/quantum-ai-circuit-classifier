import torch
import numpy as np

def load_data():
    """
    Loads the training data.
    
    Returns:
        X (torch.Tensor): Shape (16, 8) - Input features (padded to 8 if necessary)
        y (torch.Tensor): Shape (16,) - Labels (0 or 1)
    """
    # TODO: Replace with actual data loading from the starter kit
    # Simulating 16 samples with 8 features (random for now)
    np.random.seed(42)
    X_np = np.random.rand(16, 8) * 2 * np.pi # Normalized to 0-2pi for angle embedding
    y_np = np.random.randint(0, 2, size=(16,))
    
    X = torch.tensor(X_np, dtype=torch.float32)
    y = torch.tensor(y_np, dtype=torch.long)
    
    return X, y

def preprocess(X):
    """
    Preprocesses data for quantum embedding.
    For Angle Embedding, data should be normalized to [0, 2pi] or [-pi, pi].
    """
    # Assuming data is already normalized or doing simple min-max scaling
    min_val = X.min()
    max_val = X.max()
    X_norm = (X - min_val) / (max_val - min_val) * 2 * np.pi
    return X_norm
