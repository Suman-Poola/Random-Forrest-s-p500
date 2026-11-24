import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from qiskit import QuantumCircuit as QC
from qiskit import transpile
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import z_feature_map
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.algorithms import NeuralNetworkRegressor
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.optimizers import COBYLA
from qiskit_machine_learning.utils import algorithm_globals
from sklearn.preprocessing import MinMaxScaler
from torch.nn.utils import parameters_to_vector, vector_to_parameters

FEATURES = ['return', 'Lag 1', 'Lag 2', 'Lag 3', 'Lag 5',
            'volatility 5', 'volatility 10', 'volatility 20', 'volatility 30',
            'SMA 10', 'SMA 20', 'SMA 30', 'SMA 50', 'id', 'volume']
NUM_QUBITS = 16            # 15 features + 1 empty qubit


def conv_circuit(params):
    target = QC(2)
    target.rz(-np.pi / 2, 1)
    target.cx(1, 0)
    target.rz(params[0], 0)
    target.ry(params[1], 1)
    target.cx(0, 1)
    target.ry(params[2], 1)
    target.cx(1, 0)
    target.rz(np.pi / 2, 0)
    return target


def conv_layer(num_qubits, param_prefix):
    qc = QC(num_qubits, name="Convolutional Layer")
    qubits = list(range(num_qubits))
    param_index = 0
    params = ParameterVector(param_prefix, length=num_qubits * 3)
    for q1, q2 in zip(qubits[0::2], qubits[1::2]):
        qc = qc.compose(conv_circuit(params[param_index:param_index + 3]), [q1, q2])
        qc.barrier()
        param_index += 3
    for q1, q2 in zip(qubits[1::2], qubits[2::2] + [0]):
        qc = qc.compose(conv_circuit(params[param_index:param_index + 3]), [q1, q2])
        qc.barrier()
        param_index += 3
    qc_inst = qc.to_instruction()
    qc = QC(num_qubits)
    qc.append(qc_inst, qubits)
    return qc


def pool_circuit(params):
    target = QC(2)
    target.rz(-np.pi / 2, 1)
    target.cx(1, 0)
    target.rz(params[0], 0)
    target.ry(params[1], 1)
    target.cx(0, 1)
    target.ry(params[2], 1)
    return target


def pool_layer(sources, sinks, param_prefix):
    num_qubits = len(sources) + len(sinks)
    qc = QC(num_qubits, name="Pooling Layer")
    param_index = 0
    params = ParameterVector(param_prefix, length=num_qubits // 2 * 3)
    for source, sink in zip(sources, sinks):
        qc = qc.compose(pool_circuit(params[param_index:param_index + 3]), [source, sink])
        qc.barrier()
        param_index += 3
    qc_inst = qc.to_instruction()
    qc = QC(num_qubits)
    qc.append(qc_inst, range(num_qubits))
    return qc


def qcnn_circuit():
    feature_map = z_feature_map(NUM_QUBITS)

    ansatz = QC(NUM_QUBITS, name="QCNN")
    ansatz.compose(conv_layer(16, "c1"), list(range(16)), inplace=True)
    ansatz.compose(pool_layer(list(range(0, 8)), list(range(8, 16)), "p1"), list(range(16)), inplace=True)
    ansatz.compose(conv_layer(8, "c2"), list(range(8, 16)), inplace=True)
    ansatz.compose(pool_layer(list(range(0, 4)), list(range(4, 8)), "p2"), list(range(8, 16)), inplace=True)
    ansatz.compose(conv_layer(4, "c3"), list(range(12, 16)), inplace=True)
    ansatz.compose(pool_layer(list(range(0, 2)), list(range(2, 4)), "p3"), list(range(12, 16)), inplace=True)
    ansatz.compose(conv_layer(2, "c4"), list(range(14, 16)), inplace=True)
    ansatz.compose(pool_layer(list(range(0, 1)), list(range(1, 2)), "p4"), list(range(14, 16)), inplace=True)

    circuit = QC(NUM_QUBITS)
    circuit.compose(feature_map, range(NUM_QUBITS), inplace=True)
    circuit.compose(ansatz, range(NUM_QUBITS), inplace=True)
    return circuit, feature_map, ansatz


class History:
    # every evaluation of the training loss, with its weights and the time it finished
    def __init__(self, log_every=None):
        self.losses, self.weights, self.times = [], [], []
        self.log_every = log_every

    def record(self, weights, loss):
        self.losses.append(float(loss))
        self.weights.append(np.array(weights, dtype=np.float64))
        self.times.append(time.time())
        if self.log_every and len(self.losses) % self.log_every == 0:
            print(f"  evaluation {len(self.losses)}  loss {loss:.5f}  best {min(self.losses):.5f}", flush=True)

    def best_up_to(self, i):
        return int(np.argmin(self.losses[:i + 1]))

    def compute_seconds(self, start):
        # a step far longer than a normal one is the laptop sleeping
        steps = np.diff([start] + self.times)
        return float(np.minimum(steps, 5 * np.median(steps)).sum())

    def frame(self):
        return pd.DataFrame({'evaluation': np.arange(1, len(self.losses) + 1), 'loss': self.losses,
                             'best loss': np.minimum.accumulate(self.losses),
                             'seconds': np.array(self.times) - self.times[0]})


class AngleRegressor:
    # features min-max scaled to [0, pi] on the training rows and padded to 16, target divided by its max |value|
    def prepare(self, X, y):
        self.scaler = MinMaxScaler(feature_range=(0, np.pi)).fit(np.asarray(X, dtype=np.float32))
        self.scale = float(np.abs(y).max())
        target = np.asarray(y, dtype=np.float32) / self.scale
        self.train_zero_loss = float(np.mean(target.astype(np.float64) ** 2))
        return self.angles(X), target

    def angles(self, X):
        x = np.clip(self.scaler.transform(np.asarray(X, dtype=np.float32)), 0, np.pi)
        return np.hstack([x, np.zeros((len(x), NUM_QUBITS - x.shape[1]))]).astype(np.float32)

    def predict(self, X):
        return self.forward(self.angles(X), self.weights) * self.scale

    def loss_curve(self, X, y, points=20):
        # training loss and test MSE of the best weights so far, both relative to predicting 0
        x, y = self.angles(X), np.asarray(y, dtype=np.float64)
        zero = np.mean(y ** 2)
        n = len(self.history.losses)
        checkpoints = np.unique(np.linspace(0, n - 1, points + 1).round().astype(int)[1:])
        tested, rows = {}, []
        for i in checkpoints:
            best = self.history.best_up_to(i)
            if best not in tested:
                tested[best] = np.mean((self.forward(x, self.history.weights[best]) * self.scale - y) ** 2)
            rows.append({'evaluation': i + 1, 'train loss / zero': self.history.losses[i] / self.train_zero_loss,
                         'best train loss / zero': self.history.losses[best] / self.train_zero_loss,
                         'test MSE / zero': tested[best] / zero})
        return pd.DataFrame(rows)


class QCNN(AngleRegressor):
    # batches the size of a training set; 5,000 ran at half the speed and used 4 GB
    def __init__(self, maxiter=400, seed=12345, precision='single', batch=1000):
        self.maxiter, self.seed, self.precision, self.batch = maxiter, seed, precision, batch

    def build(self):
        from qiskit_aer.primitives import EstimatorV2 as AerEstimator

        circuit, feature_map, ansatz = qcnn_circuit()
        # rows run in parallel instead of splitting up each one, ~3x faster
        estimator = AerEstimator(options={'backend_options': {'precision': self.precision,
                                                              'statevector_parallel_threshold': NUM_QUBITS + 1,
                                                              'max_parallel_experiments': 0}})
        # 0 = exact expectation values
        self.qnn = EstimatorQNN(
            circuit=transpile(circuit, basis_gates=["h", "p", "rz", "ry", "cx"], optimization_level=1),
            observables=SparsePauliOp.from_list([("Z" + "I" * (NUM_QUBITS - 1), 1)]),
            input_params=feature_map.parameters,
            weight_params=ansatz.parameters,
            estimator=estimator,
            default_precision=0.0,
        )

    def fit(self, X, y):
        x, target = self.prepare(X, y)
        algorithm_globals.random_seed = self.seed
        self.build()
        self.history = History(log_every=20)
        start = time.time()
        regressor = NeuralNetworkRegressor(neural_network=self.qnn, optimizer=COBYLA(maxiter=self.maxiter),
                                           loss="squared_error", callback=self.history.record)
        regressor.fit(x, target)
        self.weights = np.asarray(regressor.weights)
        self.seconds = self.history.compute_seconds(start)
        return self

    def forward(self, x, weights):
        return np.concatenate([self.qnn.forward(x[s:s + self.batch], weights).ravel()
                               for s in range(0, len(x), self.batch)])


class TinyCNN(nn.Module):
    # 16 inputs halved four times like the QCNN's pooling, 16 -> 8 -> 4 -> 2 -> 1, 129 weights
    def __init__(self, channels=4):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(1, channels, 3, padding=1, padding_mode='circular'),
            nn.Conv1d(channels, channels, 3, padding=1, padding_mode='circular'),
            nn.Conv1d(channels, channels, 3, padding=1, padding_mode='circular'),
        ])
        self.out = nn.Conv1d(channels, 1, 2)

    def forward(self, x):
        h = x.unsqueeze(1)
        for conv in self.convs:
            h = F.avg_pool1d(torch.tanh(conv(h)), 2)
        # tanh keeps the output in [-1, 1] like the QCNN's <Z>
        return torch.tanh(self.out(h)).flatten()


class ClassicalCNN(AngleRegressor):
    def __init__(self, optimizer='cobyla', maxiter=400, seed=12345, epochs=500, patience=25, lr=1e-3, bs=64):
        self.optimizer, self.maxiter, self.seed = optimizer, maxiter, seed
        self.epochs, self.patience, self.lr, self.bs = epochs, patience, lr, bs

    def forward(self, x, weights):
        vector_to_parameters(torch.as_tensor(np.asarray(weights), dtype=torch.float32), self.net.parameters())
        with torch.no_grad():
            return self.net(torch.as_tensor(x)).numpy().astype(np.float64)

    def fit(self, X, y):
        x, target = self.prepare(X, y)
        torch.manual_seed(self.seed)
        self.net = TinyCNN()
        start_weights = parameters_to_vector(self.net.parameters()).detach().numpy().astype(np.float64)
        self.history = History()
        start = time.time()
        if self.optimizer == 'cobyla':
            def objective(weights):
                loss = float(np.mean((self.forward(x, weights) - target) ** 2))
                self.history.record(weights, loss)
                return loss

            self.weights = COBYLA(maxiter=self.maxiter).minimize(objective, start_weights).x
        else:
            self.fit_adam(x, target)
        self.seconds = self.history.compute_seconds(start)
        return self

    def fit_adam(self, x, target):
        # early stopping on a random 10% of the training rows
        rng = np.random.default_rng(self.seed)
        valid = rng.choice(len(x), size=len(x) // 10, replace=False)
        train = np.setdiff1d(np.arange(len(x)), valid)
        xt, yt = torch.from_numpy(x), torch.from_numpy(target)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        best, waited = np.inf, 0
        for epoch in range(self.epochs):
            order = rng.permutation(train)
            for s in range(0, len(order), self.bs):
                b = order[s:s + self.bs]
                optimizer.zero_grad()
                F.mse_loss(self.net(xt[b]), yt[b]).backward()
                optimizer.step()
            weights = parameters_to_vector(self.net.parameters()).detach().numpy().astype(np.float64)
            self.history.record(weights, np.mean((self.forward(x[train], weights) - target[train]) ** 2))
            valid_loss = np.mean((self.forward(x[valid], weights) - target[valid]) ** 2)
            if valid_loss < best:
                best, self.weights, waited = valid_loss, weights, 0
            else:
                waited += 1
                if waited >= self.patience:
                    break
