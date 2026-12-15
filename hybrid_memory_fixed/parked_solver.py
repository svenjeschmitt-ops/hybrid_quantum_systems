"""Exact constant Lindblad propagation using independent sparse-generator blocks.

Larger Hilbert spaces make dense diagonalization of the entire Liouvillian
expensive. Connected components give exact invariant blocks, without discarding
small populations or normalizing away loss/leakage.
"""
from types import SimpleNamespace
import numpy as np
import qutip as qt
import simulation_stop as stopping
from scipy.linalg import expm
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import expm_multiply


class ParkedSolver:
    def __init__(self, hamiltonian, collapse):
        self.generator = qt.liouvillian(hamiltonian, collapse).to("CSR").data.as_scipy()
        count, labels = connected_components(self.generator, directed=False)
        self.blocks = []
        for label in range(count):
            indices = np.flatnonzero(labels == label)
            matrix = self.generator[indices][:, indices]
            self.blocks.append((indices, matrix.toarray() if len(indices) <= 256 else matrix))

    def run(self, initial, times):
        times = np.asarray(times, dtype=float)
        if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) < 0):
            raise ValueError("Storage times must be finite, nonempty and ordered.")
        rho = initial.proj() if initial.isket else initial
        vector = qt.operator_to_vector(rho)
        values = vector.full().ravel()
        active = [(indices, matrix) for indices, matrix in self.blocks
                  if np.any(values[indices] != 0)]
        stopping.begin()
        stopping.sample(times[0], rho)
        states = [rho.copy()]
        # Cache repeated step sizes only within one run, bounding retained memory.
        propagators = {}
        for dt in np.diff(times):
            for index, (indices, matrix) in enumerate(active):
                if len(indices) == 1:
                    values[indices] *= np.exp(matrix[0, 0]*dt)
                elif isinstance(matrix, np.ndarray):
                    key = (index, float(dt))
                    if key not in propagators:
                        propagators[key] = expm(matrix*dt)
                    values[indices] = propagators[key] @ values[indices]
                else:
                    values[indices] = expm_multiply(matrix*dt, values[indices])
            state_vector = qt.Qobj(values[:, None], dims=vector.dims)
            states.append(qt.vector_to_operator(state_vector))
            stopping.sample(times[len(states)-1], states[-1])
        return SimpleNamespace(states=states, times=times)


def _storage_times(times):
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() \
            or np.any(times < 0) or np.any(np.diff(times) < 0):
        raise ValueError("Storage times must be finite, nonnegative, nonempty and ordered.")
    return times


class RotatingFrameSolver:
    """Exact storage under a drive oscillating at the detuning `detuning`.

    The Hamiltonian is static + c(t) drive + h.c. with c(t) proportional to
    exp(-i detuning t). If `number` is diagonal, commutes with `static` and is
    raised by one by `drive`, the frame R(t) = exp(i detuning number t) makes the
    generator constant: hamiltonian - detuning * number, where `hamiltonian` is
    the full Hamiltonian at storage start (t = 0). Collapse operators must
    change `number` by a fixed amount, so the dissipator is frame invariant.
    `times` are storage durations; `initial` is the state at duration 0.
    """

    def __init__(self, hamiltonian, static, drive, number, detuning, collapse, tol=1e-9):
        matrix = number.full()
        diagonal = np.real(np.diag(matrix))
        if not np.allclose(matrix, np.diag(diagonal), atol=tol):
            raise ValueError("excitation number is not diagonal")
        scale = max(1.0, np.abs(static.full()).max())
        if (static * number - number * static).norm("max") > tol * scale:
            raise ValueError("static Hamiltonian does not conserve excitation number")
        if (number * drive - drive * number - drive).norm("max") > tol * max(1.0, drive.norm("max")):
            raise ValueError("drive does not raise excitation number by one")
        for op in collapse:
            rows, cols = np.nonzero(np.abs(op.full()) > tol * max(1.0, op.norm("max")))
            if len(rows) and np.ptp(diagonal[rows] - diagonal[cols]) > tol:
                raise ValueError("a collapse operator mixes excitation-number sectors")
        self.diagonal = diagonal
        self.detuning = detuning
        self.inner = ParkedSolver(hamiltonian - detuning * number, collapse)

    def run(self, initial, times):
        times = _storage_times(times)
        rho = initial.proj() if initial.isket else initial
        prepend = times[0] != 0
        grid = np.r_[0.0, times] if prepend else times
        result = self.inner.run(rho, grid)
        states = result.states[1:] if prepend else result.states
        gap = self.diagonal[:, None] - self.diagonal[None, :]
        lab = [qt.Qobj(state.full() * np.exp(-1j * self.detuning * gap * t), dims=rho.dims)
               for state, t in zip(states, times)]
        return SimpleNamespace(states=lab, times=times)


class PeriodicSolver:
    """Storage under static + amplitude exp(-i detuning (t0 + t)) drive + h.c.,
    integrated directly with the time-dependent master equation (slow fallback
    when no rotating frame makes the generator constant)."""

    def __init__(self, static, drive, amplitude, detuning, collapse, t0):
        self.static = static
        self.drive = drive
        self.amplitude = amplitude
        self.detuning = detuning
        self.collapse = list(collapse)
        self.t0 = t0

    def run(self, initial, times):
        times = _storage_times(times)
        rho = initial.proj() if initial.isket else initial
        prepend = times[0] != 0
        grid = np.r_[0.0, times] if prepend else times
        amplitude, detuning, t0 = self.amplitude, self.detuning, self.t0

        def forward(t):
            return amplitude * np.exp(-1j * detuning * (t0 + t))

        def backward(t):
            return np.conj(forward(t))

        hamiltonian = [self.static, [self.drive, forward], [self.drive.dag(), backward]]
        step = 2 * np.pi / abs(detuning) / 40 if detuning else None
        options = {"max_step": step, "nsteps": 10**7, "atol": 1e-10, "rtol": 1e-8}
        stopping.begin()
        result = qt.mesolve(hamiltonian, rho, grid, self.collapse, options=options)
        states = result.states[1:] if prepend else result.states
        for t, state in zip(times, states):
            stopping.sample(t, state)
        return SimpleNamespace(states=list(states), times=times)
