import pennylane as qml
import torch
import torch.nn as nn

# Define the device
n_qubits = 8
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch")
def quantum_circuit(inputs, weights_encoder, weights_classifier):
    """
    Quantum Siamese Network Circuit.
    Returns coordinates in 2D space (Expectation of Z0, Z1).
    """
    # 1. Data Embedding
    qml.AngleEmbedding(inputs, wires=range(n_qubits))
    
    # 2. Encoder (Compression)
    qml.StronglyEntanglingLayers(weights_encoder, wires=range(n_qubits))
    
    # 3. Latent Space Projection
    qml.StronglyEntanglingLayers(weights_classifier, wires=[0, 1])
    
    # 4. Measurement (Embedding Coordinates)
    # We measure PauliZ on the first two qubits to get values in [-1, 1]
    return [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliZ(1))]

class QuantumContrastiveModel(nn.Module):
    def __init__(self, n_layers_encoder=2, n_layers_classifier=2):
        super().__init__()
        self.n_layers_encoder = n_layers_encoder
        self.n_layers_classifier = n_layers_classifier
        
        weight_shapes = {
            "weights_encoder": (n_layers_encoder, n_qubits, 3),
            "weights_classifier": (n_layers_classifier, 2, 3)
        }
        
        self.q_layer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)
        
    def forward(self, x):
        # x shape: (batch_size, 8)
        # coords is already a tensor of shape (batch_size, 2) because TorchLayer handles stacking
        coords = self.q_layer(x)
        return coords
