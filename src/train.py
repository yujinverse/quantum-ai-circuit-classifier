import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from data import load_data, preprocess
from circuit import QuantumContrastiveModel
import numpy as np
import os

class SiameseDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y
        
    def __len__(self):
        # We will sample pairs randomly on the fly, but let's define length as N*N for iteration
        return len(self.X) * 5 # 5 pairs per sample per epoch
        
    def __getitem__(self, idx):
        # Randomly select two indices
        idx1 = np.random.randint(0, len(self.X))
        idx2 = np.random.randint(0, len(self.X))
        
        x1 = self.X[idx1]
        x2 = self.X[idx2]
        y1 = self.y[idx1]
        y2 = self.y[idx2]
        
        # Label: 0 if same class, 1 if different class (for ContrastiveLoss convention)
        label = 0.0 if y1 == y2 else 1.0
        
        return x1, x2, torch.tensor(label, dtype=torch.float32)

class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin
        
    def forward(self, output1, output2, label):
        # Euclidean distance
        euclidean_distance = torch.nn.functional.pairwise_distance(output1, output2)
        # Loss
        loss_contrastive = torch.mean((1-label) * torch.pow(euclidean_distance, 2) +
                                      (label) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2))
        return loss_contrastive

def train():
    # 1. Load Data
    X, y = load_data()
    X = preprocess(X)
    
    # 2. Dataset & Loader
    dataset = SiameseDataset(X, y)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    # 3. Model
    model = QuantumContrastiveModel(n_layers_encoder=2, n_layers_classifier=2)
    
    # 4. Setup
    criterion = ContrastiveLoss(margin=1.0) # Margin 1.0 in [-1, 1] space is reasonable
    optimizer = optim.Adam(model.parameters(), lr=0.05)
    
    n_epochs = 50
    print(f"Starting Contrastive Training for {n_epochs} epochs...")
    
    for epoch in range(n_epochs):
        total_loss = 0
        for x1, x2, label in dataloader:
            optimizer.zero_grad()
            out1 = model(x1)
            out2 = model(x2)
            loss = criterion(out1, out2, label)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{n_epochs}], Loss: {total_loss/len(dataloader):.4f}")
            
    print("Training finished.")
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/qcl_model.pth")
    print("Model saved to models/qcl_model.pth")

if __name__ == "__main__":
    train()
