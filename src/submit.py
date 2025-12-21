import torch
import json
import pennylane as qml
from circuit import QuantumAutoencoderClassifier, n_qubits
import os

def generate_submission():
    # 1. Load Model
    model = QuantumAutoencoderClassifier(n_layers_encoder=2, n_layers_classifier=2)
    try:
        model.load_state_dict(torch.load("models/qae_classifier.pth"))
        print("Loaded trained model.")
    except FileNotFoundError:
        print("Model not found. Please run train.py first.")
        return

    # 2. Extract Weights
    # We need to reconstruct the circuit with the trained weights to get the QASM.
    # The QASM should NOT contain the data embedding part, as the grading system
    # will likely inject the data itself or we need to provide the full circuit?
    # Re-reading the challenge overview:
    # "The grading function: ... Builds the quantum circuit from the qasm string. Applies the circuit to the entire hidden test set (using the defined data-encoding and measurement scheme)."
    # This implies the QASM should define the PROCESSING circuit, and the grading system handles data encoding.
    # HOWEVER, the prompt says "Applies the circuit... using the defined data-encoding".
    # Usually, this means we submit the ansatz.
    # Let's assume we submit the full circuit structure, but without specific data values hardcoded?
    # Or does "defined data-encoding" mean the organizers have a fixed encoding?
    # "Participants start from tutorials... How to encode data into quantum circuits"
    # This suggests WE define the encoding in our circuit.
    # So the QASM should include the input gates (e.g. RX(theta)).
    # But QASM is static. How does it accept input data?
    # OpenQASM 3.0 supports input variables.
    # OR, maybe we just submit the ansatz and the organizers prepend the encoding?
    # "Task: Build a quantum model... Data: A training set... Hidden test set... Constraints... Allowed measurement scheme..."
    # "Submission Format... qasm: A string containing the quantum circuit... measurements: A pair of integers..."
    
    # Let's look at the standard PennyLane QASM export.
    # If we export a circuit with parameters, they are usually hardcoded.
    # BUT, if we use OpenQASM 3.0, we might be able to declare inputs.
    
    # CRITICAL: The challenge description says "using the defined data-encoding and measurement scheme".
    # This might mean the encoding is FIXED by the organizers?
    # "How to encode data into quantum circuits" in tutorials suggests we choose it.
    
    # Let's assume for now we export the circuit with PLACEHOLDER parameters for data, or we export the full circuit with "0" as input and the organizers replace it?
    # Actually, usually in these challenges, you submit a QASM that acts on qubits initialized to |0>.
    # If the grading system "Applies the circuit... using the defined data-encoding", it implies:
    # 1. Encoding (Organizer defined OR User defined but separate?)
    # 2. User Circuit (The QASM we submit)
    # 3. Measurement
    
    # Wait, "How to encode data into quantum circuits" is a tutorial topic. This implies WE do the encoding.
    # So our QASM must include the encoding gates.
    # But QASM is a string. If we hardcode the training data, it won't work for test data.
    # The grading system likely parses the QASM and replaces the parameters of the first few gates?
    # OR, OpenQASM 3.0 `input` declaration.
    
    # Let's generate the QASM for the full circuit with dummy input data.
    # We will use a dummy input of zeros.
    
    dummy_input = torch.zeros(8)
    weights_encoder = model.q_layer.weights_encoder
    weights_classifier = model.q_layer.weights_classifier
    
    # Create a QNode just for exporting QASM
    dev_export = qml.device("default.qubit", wires=n_qubits)
    
    @qml.qnode(dev_export)
    def export_circuit(inputs, w_enc, w_cls):
        # We must include the embedding if we want to control it.
        # If we use AngleEmbedding, it's RX gates.
        qml.AngleEmbedding(inputs, wires=range(n_qubits))
        qml.StronglyEntanglingLayers(w_enc, wires=range(n_qubits))
        qml.StronglyEntanglingLayers(w_cls, wires=[0, 1])
        # Measurements are specified separately in JSON, so we don't need to return them here?
        # "measurements": [m0, m1]
        # The QASM should probably just end with the gates.
        return qml.probs(wires=[0, 1])

    # Get the QASM string using qml.qasm
    qasm_str = qml.qasm(export_circuit)(dummy_input, weights_encoder, weights_classifier)
    
    # 3. Create JSON
    submission = {
        "measurements": [0, 1],
        "qasm": qasm_str
    }
    
    with open("submission.json", "w") as f:
        json.dump(submission, f, indent=2)
        
    print("Submission file generated: submission.json")
    print("QASM Preview (first 10 lines):")
    print("\n".join(qasm_str.split("\n")[:10]))

if __name__ == "__main__":
    generate_submission()
