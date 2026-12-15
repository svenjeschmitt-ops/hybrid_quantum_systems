"""Quadratic atomic Stark energies, constant cavity couplings and microwave dressing.

Optional microwave dressing: a continuous microwave field (frequency
DRESS_FREQ_MHZ, Rabi frequency DRESS_RABI_MHZ = Omega/2pi) couples the dressed
Rydberg level (r0, or r1 with DRESS_UPPER) to an auxiliary Rydberg level
"dress", DRESS_SPLIT_MHZ above it at zero field. In the microwave rotating
frame the auxiliary level sits at the dressing detuning

    Delta(E) = DRESS_SPLIT_MHZ - sign(DRESS_SPLIT_MHZ)*DRESS_FREQ_MHZ
               + (K_DRESS - K_target)*E^2

relative to the target, and the coupling (Omega/2)(|dress><target| + h.c.) is
time independent. energy() stays the bare diagonal energy used in the
Hamiltonian; dressed_energy() and transition() include the exact two-level
dressing shift (Delta - sign(Delta)*sqrt(Delta^2 + Omega^2))/2.

With DRESS_DIRECT the microwave instead drives the memory transition
r0 <-> r1 itself, with detuning Delta(E) = f_A(E) - DRESS_FREQ_MHZ and no
auxiliary level. r0 and r1 then mix into dressed states; the r1-like state
moves by +s and the r0-like state by -s, with
s = sign(Delta)*(sqrt(Delta^2 + Omega^2) - |Delta|)/2, so the dressed
(Autler-Townes) transition is f_A + 2s. Near Delta = 0 the two dressed
transitions sit at f_mw -+ Omega and the cavity resonance becomes ambiguous.
"""
import math
import numpy as np

DIPOLE_TO_MHZ = 1.602176634e-19 * 5.29177210544e-11 / 6.62607015e-34 / 1e6


def dressing_enabled(config):
    return bool(config.get('DRESS_ENABLED', 0))


def direct_dressing_enabled(config):
    """Microwave drives r0 <-> r1 directly (no auxiliary level)."""
    return dressing_enabled(config) and bool(config.get('DRESS_DIRECT', 0))


def dressing_target(config):
    return 'r1' if config.get('DRESS_UPPER', 0) else 'r0'


def atomic_levels(config):
    levels = {'r0': (0, 0., config['K_R0']),
              'r1': (1, config['F_A_ZERO'], config['K_R1']),
              'wrong': (0, config['F_WRONG_SPLIT'], config['K_WRONG'])}
    if dressing_enabled(config) and not direct_dressing_enabled(config):
        branch, offset, _ = levels[dressing_target(config)]
        split = config['DRESS_SPLIT_MHZ']
        # One microwave photon absorbed (auxiliary above) or emitted (below).
        levels['dress'] = (branch, offset + split - math.copysign(config['DRESS_FREQ_MHZ'], split),
                           config['K_DRESS'])
    return levels


class AtomicModel:
    def __init__(self, config):
        self.config = config
        self.levels = atomic_levels(config)
        self.links = {'r1<-r0': 1.}
        self.dressed = 'dress' in self.levels
        self.direct = direct_dressing_enabled(config)
        self.microwave = self.dressed or self.direct
        self.target = dressing_target(config) if self.dressed else None

    def energy(self, name, field, derivative=False):
        field = np.asarray(field)
        _, offset, stark = self.levels[name]
        return 2*stark*field if derivative else offset+stark*field**2

    def bare_transition(self, field):
        return self.energy('r1', field)-self.energy('r0', field)

    def dressing_detuning(self, field):
        """Microwave-frame detuning (MHz): auxiliary minus target energy, or
        with DRESS_DIRECT the bare r0 -> r1 transition minus f_mw."""
        if self.direct:
            return self.bare_transition(field)-self.config['DRESS_FREQ_MHZ']
        return self.energy('dress', field)-self.energy(self.target, field)

    def dressing_shift(self, field):
        """Exact light shift (MHz) of the target-like dressed state, or with
        DRESS_DIRECT of the r1-like state (r0-like moves the opposite way)."""
        field = np.asarray(field, dtype=float)
        if not self.microwave:
            return np.zeros_like(field)
        delta = self.dressing_detuning(field)
        rabi = self.config['DRESS_RABI_MHZ']
        sign = np.where(delta >= 0, 1.0, -1.0)
        shift = (delta - sign*np.sqrt(delta**2 + rabi**2))/2
        return -shift if self.direct else shift

    def dressing_admixture(self, field):
        """Population of the other bare level in the target-like dressed state
        (auxiliary level, or with DRESS_DIRECT the r0/r1 mixing)."""
        field = np.asarray(field, dtype=float)
        if not self.microwave or self.config['DRESS_RABI_MHZ'] == 0:
            return np.zeros_like(field)
        delta = self.dressing_detuning(field)
        return (1 - np.abs(delta)/np.hypot(delta, self.config['DRESS_RABI_MHZ']))/2

    def dressed_energy(self, name, field):
        value = self.energy(name, field)
        if self.direct:
            sign = {'r1': 1, 'r0': -1}.get(name, 0)
            return value + sign*self.dressing_shift(field) if sign else value
        return value + self.dressing_shift(field) if name == self.target else value

    def transition(self, field):
        return self.dressed_energy('r1', field)-self.dressed_energy('r0', field)

    def coupling(self, link, field, derivative=False):
        field = np.asarray(field)
        if derivative:
            return np.zeros_like(field, dtype=float)
        c = self.config
        base = (c['G_AC_MHZ'] if c['DIRECT_COUPLING'] else
                DIPOLE_TO_MHZ*c['D_01_EA0']*c['E_ZPF_V_PER_M']*abs(c['DIPOLE_ALIGNMENT']))
        return base*self.links[link]+np.zeros_like(field, dtype=float)

    def resonance(self, reference):
        if self.microwave:
            return self._dressed_resonance(reference)
        stark = self.config['K_R1']-self.config['K_R0']
        if stark == 0:
            if not math.isclose(self.config['F_A_ZERO'], self.config['FC'], abs_tol=1e-9, rel_tol=0):
                raise ValueError('Equal Stark coefficients cannot tune the atom to cavity resonance.')
            return 0.
        square = (self.config['FC']-self.config['F_A_ZERO'])/stark
        if square < 0:
            raise ValueError('The atomic Stark model cannot reach cavity resonance.')
        return math.sqrt(square)

    def _dressed_resonance(self, reference):
        """Smallest positive dressed-resonance field, nearest the reference if several."""
        fc = self.config['FC']
        stark = abs(self.config['K_R1']-self.config['K_R0'])
        if abs(float(self.transition(0.))-fc) < 1e-9:
            return 0.
        top = max(4*abs(reference), 2*math.sqrt(abs(float(self.transition(0.))-fc)/stark) if stark else 0., 1e-3)
        fields = np.linspace(0., top, 4001)
        values = self.transition(fields)-fc
        roots = []
        for k in np.flatnonzero(np.sign(values[:-1]) != np.sign(values[1:])):
            a, b = fields[k], fields[k+1]
            for _ in range(60):
                m = (a+b)/2
                if np.sign(float(self.transition(m))-fc) == np.sign(values[k]):
                    a = m
                else:
                    b = m
            root = (a+b)/2
            # Direct dressing jumps by 2*Omega where Delta changes sign; that
            # discontinuity is a sign change but not a resonance.
            if abs(float(self.transition(root))-fc) < 1e-6*max(1., abs(fc)):
                roots.append(root)
        if not roots:
            raise ValueError('The dressed atomic model cannot reach cavity resonance.')
        return min(roots, key=lambda r: abs(r-abs(reference)))
