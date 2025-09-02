from sklearn.base import BaseEstimator, ClassifierMixin
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit import QuantumCircuit
from qiskit.primitives import Sampler
from qiskit.utils import algorithm_globals  # ✅ Fixed import
from qiskit_machine_learning.neural_networks import SamplerQNN
from qiskit_machine_learning.connectors import TorchConnector
import torch
import torch.nn as nn

# Helper to interpret QNN output using parity
def parity(x: int) -> int:
    return bin(x).count("1") % 2

class QuantumDRClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, num_qubits: int = 4, lr: float = 0.01, epochs: int = 30):
        self.num_qubits = num_qubits
        self.lr = lr
        self.epochs = epochs
        self._build_model()

    def _build_model(self):
        algorithm_globals.random_seed = 42

        # Quantum circuit with feature map + ansatz
        feature_map = ZZFeatureMap(feature_dimension=self.num_qubits, reps=1)
        ansatz = RealAmplitudes(num_qubits=self.num_qubits, reps=1)

        qc = QuantumCircuit(self.num_qubits)
        qc.compose(feature_map, inplace=True)
        qc.compose(ansatz, inplace=True)

        self.qnn = SamplerQNN(
            circuit=qc,
            input_params=feature_map.parameters,
            weight_params=ansatz.parameters,
            interpret=parity,
            output_shape=2,  # Binary output: 0 or 1
            sampler=Sampler(),
            input_gradients=True
        )

        self.model = TorchConnector(self.qnn)
        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

    def fit(self, X, y):
        X_t = torch.tensor(X).float()
        y_t = torch.tensor(y).long()

        self.model.train()
        for _ in range(self.epochs):
            self.optimizer.zero_grad()
            logits = self.model(X_t)
            loss = self.loss_fn(logits, y_t)
            loss.backward()
            self.optimizer.step()
        return self

    def predict(self, X):
        X_t = torch.tensor(X).float()
        self.model.eval()
        with torch.no_grad():
            logits = self.model(X_t)
        preds = torch.argmax(logits, dim=1).numpy()
        return preds
