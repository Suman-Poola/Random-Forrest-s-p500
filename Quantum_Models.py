import contextlib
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
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from Validation import score

FEATURES = ['return', 'Lag 1', 'Lag 2', 'Lag 3', 'Lag 5',
            'volatility 5', 'volatility 10', 'volatility 20', 'volatility 30',
            'SMA 10', 'SMA 20', 'SMA 30', 'SMA 50', 'id', 'volume']
NUM_QUBITS = 16            # 15 features + 1 empty qubit
NUM_WEIGHTS = 135
# largest angle of each encoding: the Z feature map applies a phase of 2x, so x = 0 and x = pi give the same state
ENCODINGS = {'rank': np.pi / 2, 'minmax': np.pi}
# torch's default; Quantum_Comparison.py drops it to 1 for the tiny classical CNN
THREADS = torch.get_num_threads()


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


# Exact statevector simulation of qcnn_circuit() in PyTorch. The same weights give the same <Z> as the Aer
# EstimatorQNN (python Quantum_Models.py compares them), but it is differentiable and about twice as fast: qubits
# 0-7 and 8-15 are built separately, and the 21 gates after the first pooling layer are one 256x256 matrix.
LOW, HIGH = list(range(7, -1, -1)), list(range(15, 7, -1))   # most significant qubit first
# the gates between the halves in groups of 4 qubits: c1 7-8 and 15-0 with pools 0-8 and 7-15, then pools 1-9 and
# 2-10, 3-11 and 4-12, 5-13 and 6-14
CROSS = [15, 7, 8, 0, 9, 1, 10, 2, 11, 3, 12, 4, 13, 5, 14, 6]
I2 = torch.eye(2, dtype=torch.complex128)
CX_ON_0 = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=torch.complex128)
CX_ON_1 = torch.tensor([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=torch.complex128)


@contextlib.contextmanager
def torch_threads(n):
    old = torch.get_num_threads()
    torch.set_num_threads(n)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def ansatz_blocks():
    # (convolution?, qubit of local 0, qubit of local 1, first of its 3 weights) in circuit order; Qiskit orders the
    # weights by name, c1 ... c4 then p1 ... p4
    first = dict(zip(['c1', 'c2', 'c3', 'c4', 'p1', 'p2', 'p3', 'p4'], [0, 48, 72, 84, 90, 114, 126, 132]))
    blocks = []
    for layer, n in enumerate([16, 8, 4, 2], start=1):
        q = list(range(16 - n, 16))
        conv = list(zip(q[0::2], q[1::2])) + list(zip(q[1::2], q[2::2] + q[:1]))
        pool = list(zip(q[:n // 2], q[n // 2:]))
        for is_conv, name, pairs in [(True, f'c{layer}', conv), (False, f'p{layer}', pool)]:
            blocks += [(is_conv, a, b, first[name] + 3 * j) for j, (a, b) in enumerate(pairs)]
    return blocks


def rz(t):
    return torch.diag(torch.stack([torch.exp(-0.5j * t), torch.exp(0.5j * t)]))


def ry(t):
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    return torch.stack([torch.stack([c, -s]), torch.stack([s, c])]).to(torch.complex128)


def block_unitary(is_conv, p):
    # conv_circuit or pool_circuit as a 4x4 matrix; row 2 * (bit of local 1) + (bit of local 0), as in Qiskit
    half_pi = torch.tensor(np.pi / 2, dtype=torch.float64)
    u = CX_ON_0 @ torch.kron(rz(-half_pi), I2)
    u = CX_ON_1 @ torch.kron(ry(p[1]), rz(p[0])) @ u
    u = torch.kron(ry(p[2]), I2) @ u
    if is_conv:
        u = torch.kron(I2, rz(half_pi)) @ CX_ON_0 @ u
    return u


def embed(gates, qubits):
    # one matrix for (4x4 matrix, qubit of local 0, qubit of local 1) gates on `qubits`, the first most significant
    k, d = len(qubits), 2 ** len(qubits)
    m = torch.eye(d, dtype=torch.complex64)
    for u, a, b in gates:
        axes = (qubits.index(b) + 1, qubits.index(a) + 1)
        x = m.T.reshape(d, *[2] * k).movedim(axes, (-2, -1))
        m = (x.reshape(-1, 4) @ u.T).view(x.shape).movedim((-2, -1), axes).reshape(d, d).T
    return m


def qcnn_unitaries(weights):
    w = torch.as_tensor(weights, dtype=torch.float64)
    g = [(block_unitary(is_conv, w[i:i + 3]).to(torch.complex64), a, b) for is_conv, a, b, i in ansatz_blocks()]
    c1a, c1b, p1 = g[0:8], g[8:16], g[16:24]
    return {'pairs': [u for u, a, b in c1a],
            'low': embed(c1b[0:3], LOW), 'high': embed(c1b[4:7], HIGH),
            'cross': [embed([c1b[3], c1b[7], p1[0], p1[7]], CROSS[0:4]), embed(p1[1:3], CROSS[4:8]),
                      embed(p1[3:5], CROSS[8:12]), embed(p1[5:7], CROSS[12:16])],
            'last': embed(g[24:], HIGH)}


def pair_states(v, pairs, top):
    # qubits top ... top - 7 after the first half of c1, which only joins neighbours: still a product of pairs
    s = None
    for j in range(top // 2, top // 2 - 4, -1):
        t = (v[:, 2 * j + 1, :, None] * v[:, 2 * j, None, :]).reshape(len(v), 4) @ pairs[j].T
        s = t if s is None else (s[:, :, None] * t[:, None, :]).reshape(len(v), -1)
    return s


def qcnn_forward(x, u):
    # <Z> of qubit 15 for each row of angles
    n = len(x)
    e = torch.exp(2j * torch.as_tensor(x, dtype=torch.float64)).to(torch.complex64)
    # z_feature_map on each qubit: P(2x) H P(2x) H |0>
    v = torch.stack([(1 + e) / 2, e * (1 - e) / 2], dim=-1)
    low = pair_states(v, u['pairs'], 7) @ u['low'].T
    high = pair_states(v, u['pairs'], 15) @ u['high'].T
    s = (high[:, :, None] * low[:, None, :]).view(n, *[2] * 16)
    s = s.permute(0, *[1 + (HIGH + LOW).index(q) for q in CROSS]).reshape(n, 16, 4096)
    s = (u['cross'][0] @ s).view(n * 16, 16, 256)
    s = (u['cross'][1] @ s).view(n * 256, 16, 16)
    s = (u['cross'][2] @ s).view(n * 4096, 16)
    s = (s @ u['cross'][3].T).view(n, *[2] * 16)
    s = s.permute(0, *[1 + CROSS.index(q) for q in HIGH + LOW]).reshape(n, 256, 256)
    p = ((u['last'] @ s).abs() ** 2).sum(-1)
    return p[:, :128].sum(-1) - p[:, 128:].sum(-1)


def check_simulator(rows=200, seed=0):
    rng = np.random.default_rng(seed)
    model = QCNN(simulator='aer')
    model.build()
    x = rng.uniform(0, np.pi, size=(rows, NUM_QUBITS)).astype(np.float32)
    w = rng.uniform(-np.pi, np.pi, size=NUM_WEIGHTS)
    with torch.no_grad():
        ours = qcnn_forward(x, qcnn_unitaries(w)).numpy()
    print(f'largest |difference| from Aer in <Z> over {rows} rows: {np.abs(model.qnn.forward(x, w).ravel() - ours).max():.1e}')
    y = rng.normal(0, 0.1, size=rows)
    wt = torch.tensor(w, requires_grad=True)
    ((qcnn_forward(x, qcnn_unitaries(wt)) - torch.as_tensor(y)) ** 2).mean().backward()

    def loss(weights):
        return np.mean((model.qnn.forward(x, weights).ravel() - y) ** 2)

    for i in rng.choice(NUM_WEIGHTS, size=5, replace=False):
        step = 1e-2 * np.eye(NUM_WEIGHTS)[i]
        print(f'weight {i:3d}: gradient {wt.grad[i].item():+.6f}, '
              f'Aer central difference {(loss(w + step) - loss(w - step)) / 2e-2:+.6f}')


class History:
    # every pass over the training rows: a COBYLA loss evaluation, or an Adam epoch (0 = the starting weights)
    def __init__(self, log_every=None):
        self.epochs, self.losses, self.weights, self.times = [], [], [], []
        self.log_every = log_every

    def record(self, weights, loss, epoch=None):
        self.epochs.append(len(self.epochs) + 1 if epoch is None else epoch)
        self.losses.append(float(loss))
        self.weights.append(np.array(weights, dtype=np.float64))
        self.times.append(time.time())
        if self.log_every and len(self.losses) % self.log_every == 0:
            print(f"  epoch {self.epochs[-1]}  loss {loss:.5f}  best {min(self.losses):.5f}", flush=True)

    def best_up_to(self, i):
        return int(np.argmin(self.losses[:i + 1]))

    def compute_seconds(self, start):
        # a step far longer than a normal one is the laptop sleeping
        steps = np.diff([start] + self.times)
        return float(np.minimum(steps, 5 * np.median(steps)).sum())

    def frame(self):
        return pd.DataFrame({'evaluation': np.arange(1, len(self.losses) + 1), 'epoch': self.epochs,
                             'loss': self.losses, 'best loss': np.minimum.accumulate(self.losses),
                             'seconds': np.array(self.times) - self.times[0]})


class AngleRegressor:
    # features scaled to angles on the training rows and padded to 16, target divided by its max |value|
    def prepare(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        if self.encoding == 'rank':
            # each feature's percentile among the training rows, so the rows spread over the whole angle range
            self.scaler = QuantileTransformer(n_quantiles=min(1000, len(X))).fit(X)
        else:
            self.scaler = MinMaxScaler().fit(X)
        self.scale = float(np.abs(y).max())
        self.target = np.asarray(y, dtype=np.float32) / self.scale
        self.train_zero_loss = float(np.mean(self.target.astype(np.float64) ** 2))
        self.x = self.angles(X)
        return self.x, self.target

    def angles(self, X):
        x = np.clip(self.scaler.transform(np.asarray(X, dtype=np.float32)), 0, 1) * ENCODINGS[self.encoding]
        return np.hstack([x, np.zeros((len(x), NUM_QUBITS - x.shape[1]))]).astype(np.float32)

    def predict(self, X):
        return self.forward(self.angles(X), self.weights) * self.scale

    def fit_cobyla(self, x, target, start_weights):
        def objective(weights):
            loss = float(np.mean((self.forward(x, weights) - target) ** 2))
            self.history.record(weights, loss)
            return loss

        self.weights = COBYLA(maxiter=self.maxiter).minimize(objective, start_weights).x
        self.kept_epoch = self.history.epochs[self.history.best_up_to(len(self.history.losses) - 1)]

    def fit_adam(self, x, target, start_weights):
        # early stopping on a random 10% of the training rows
        rng = np.random.default_rng(self.seed)
        valid = rng.choice(len(x), size=len(x) // 10, replace=False)
        train = np.setdiff1d(np.arange(len(x)), valid)
        xt, yt = torch.from_numpy(x), torch.from_numpy(target)
        optimizer = torch.optim.Adam(self.params(), lr=self.lr)

        def loss(weights, rows):
            return np.mean((self.forward(x[rows], weights) - target[rows]) ** 2)

        self.history.record(start_weights, loss(start_weights, train), epoch=0)
        best, waited = np.inf, 0
        for epoch in range(1, self.epochs + 1):
            order = rng.permutation(train)
            for s in range(0, len(order), self.bs):
                b = order[s:s + self.bs]
                optimizer.zero_grad()
                F.mse_loss(self.output(xt[b]), yt[b]).backward()
                optimizer.step()
            weights = self.current_weights()
            self.history.record(weights, loss(weights, train), epoch=epoch)
            valid_loss = loss(weights, valid)
            if valid_loss < best:
                best, self.weights, self.kept_epoch, waited = valid_loss, weights, epoch, 0
            else:
                waited += 1
                if waited >= self.patience:
                    break

    def test_curve(self, X, y, dates, points=20):
        # the model at evenly spaced epochs (COBYLA's best weights so far, or Adam's weights after that epoch),
        # scored on the given test rows and on the training rows
        x = self.angles(X)
        rows = pd.DataFrame({'date': np.asarray(dates), 'future return': np.asarray(y, dtype=np.float64)})
        naive = {'test naive accuracy': max((rows['future return'] > 0).mean(), (rows['future return'] <= 0).mean()),
                 'train naive accuracy': max((self.target > 0).mean(), (self.target <= 0).mean())}
        n = len(self.history.losses)
        scored, out = {}, []
        for i in np.unique(np.linspace(0, n - 1, points + 1).round().astype(int)):
            best = self.history.best_up_to(i)
            k = best if self.optimizer == 'cobyla' else i
            if k not in scored:
                weights = self.history.weights[k]
                s = score(rows.assign(prediction=self.forward(x, weights) * self.scale))
                scored[k] = {'test MSE / zero': s['MSE'] / s['mean squared return'],
                             'test directional accuracy': s['directional accuracy'],
                             'test cross-sectional accuracy': s['cross-sectional accuracy'],
                             'test rank IC': s['IC mean'],
                             'train directional accuracy': np.mean((self.forward(self.x, weights) > 0) == (self.target > 0))}
            out.append({'evaluation': i + 1, 'epoch': self.history.epochs[i],
                        'train loss / zero': self.history.losses[i] / self.train_zero_loss,
                        'best train loss / zero': self.history.losses[best] / self.train_zero_loss,
                        **scored[k], **naive})
        return pd.DataFrame(out)


class QCNN(AngleRegressor):
    # the PyTorch simulator by default; simulator='aer' runs the Qiskit EstimatorQNN (COBYLA only)
    def __init__(self, optimizer='cobyla', maxiter=400, seed=12345, epochs=100, patience=10, lr=0.01, bs=64,
                 encoding='rank', simulator='torch', precision='single'):
        self.optimizer, self.maxiter, self.seed, self.encoding = optimizer, maxiter, seed, encoding
        self.epochs, self.patience, self.lr, self.bs = epochs, patience, lr, bs
        self.simulator, self.precision = simulator, precision
        # Aer: batches the size of a training set; 5,000 ran at half the speed and used 4 GB
        self.batch = 1000 if simulator == 'aer' else 250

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
        # Qiskit's own starting point, uniform on [0, 1)
        start_weights = np.random.default_rng(self.seed).random(NUM_WEIGHTS)
        self.history = History(log_every=20 if self.optimizer == 'cobyla' else 1)
        start = time.time()
        with torch_threads(THREADS):
            if self.optimizer == 'adam':
                self.w = torch.tensor(start_weights, requires_grad=True)
                self.fit_adam(x, target, start_weights)
            elif self.simulator == 'torch':
                self.fit_cobyla(x, target, start_weights)
            else:
                self.build()
                regressor = NeuralNetworkRegressor(neural_network=self.qnn, optimizer=COBYLA(maxiter=self.maxiter),
                                                   loss="squared_error", initial_point=start_weights,
                                                   callback=self.history.record)
                regressor.fit(x, target)
                self.weights = np.asarray(regressor.weights)
                self.kept_epoch = self.history.epochs[self.history.best_up_to(len(self.history.losses) - 1)]
        self.seconds = self.history.compute_seconds(start)
        return self

    def forward(self, x, weights):
        if self.simulator == 'aer':
            return np.concatenate([self.qnn.forward(x[s:s + self.batch], weights).ravel()
                                   for s in range(0, len(x), self.batch)])
        with torch.no_grad(), torch_threads(THREADS):
            u = qcnn_unitaries(np.asarray(weights, dtype=np.float64))
            return np.concatenate([qcnn_forward(x[s:s + self.batch], u).numpy()
                                   for s in range(0, len(x), self.batch)]).astype(np.float64)

    def params(self):
        return [self.w]

    def output(self, x):
        return qcnn_forward(x, qcnn_unitaries(self.w))

    def current_weights(self):
        return self.w.detach().numpy().copy()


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
    def __init__(self, optimizer='cobyla', maxiter=400, seed=12345, epochs=500, patience=25, lr=1e-3, bs=64,
                 encoding='rank'):
        self.optimizer, self.maxiter, self.seed, self.encoding = optimizer, maxiter, seed, encoding
        self.epochs, self.patience, self.lr, self.bs = epochs, patience, lr, bs

    def forward(self, x, weights):
        vector_to_parameters(torch.as_tensor(np.asarray(weights), dtype=torch.float32), self.net.parameters())
        with torch.no_grad():
            return self.net(torch.as_tensor(x)).numpy().astype(np.float64)

    def fit(self, X, y):
        x, target = self.prepare(X, y)
        torch.manual_seed(self.seed)
        self.net = TinyCNN()
        start_weights = self.current_weights()
        self.history = History()
        start = time.time()
        if self.optimizer == 'cobyla':
            self.fit_cobyla(x, target, start_weights)
        else:
            self.fit_adam(x, target, start_weights)
        self.seconds = self.history.compute_seconds(start)
        return self

    def params(self):
        return self.net.parameters()

    def output(self, x):
        return self.net(x)

    def current_weights(self):
        return parameters_to_vector(self.net.parameters()).detach().numpy().astype(np.float64)


if __name__ == '__main__':
    check_simulator()
