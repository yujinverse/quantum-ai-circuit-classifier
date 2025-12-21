import torch
import matplotlib.pyplot as plt
from data import load_data, preprocess
from circuit import QuantumContrastiveModel
import os

def visualize():
    # 1. Load Data & Model
    X, y = load_data()
    X = preprocess(X)
    
    model = QuantumContrastiveModel(n_layers_encoder=2, n_layers_classifier=2)
    try:
        model.load_state_dict(torch.load("models/qcl_model.pth"))
        print("Loaded trained model.")
    except FileNotFoundError:
        print("Model not found. Run train.py first.")
        return

    # 2. Inference
    with torch.no_grad():
        embeddings = model(X) # Shape (16, 2)
        
    # 3. Plot
    emb_np = embeddings.numpy()
    y_np = y.numpy()
    
    plt.figure(figsize=(8, 6))
    plt.scatter(emb_np[y_np==0, 0], emb_np[y_np==0, 1], c='blue', label='Class 0', s=100, alpha=0.7)
    plt.scatter(emb_np[y_np==1, 0], emb_np[y_np==1, 1], c='red', label='Class 1', s=100, alpha=0.7)
    
    plt.title("Quantum Contrastive Embeddings (2 Qubits)")
    plt.xlabel("Expectation <Z0>")
    plt.ylabel("Expectation <Z1>")
    plt.xlim([-1.1, 1.1])
    plt.ylim([-1.1, 1.1])
    plt.grid(True)
    plt.legend()
    
    # Draw unit square/circle for reference
    rect = plt.Rectangle((-1, -1), 2, 2, fill=False, color='gray', linestyle='--')
    plt.gca().add_patch(rect)
    
    output_path = "embedding_plot.png"
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")

if __name__ == "__main__":
    visualize()
