"""Quadratic atomic Stark energies, constant cavity couplings and microwave dressing.

Optional microwave dressing: a continuous microwave field (frequency
DRESS_FREQ_MHZ, Rabi frequency DRESS_RABI_MHZ = Omega/2pi) drives the memory
transition r0 <-> r1, with detuning Delta(E) = f_A(E) - DRESS_FREQ_MHZ.
Optional DRESS_EXTRA_R0/R1 coefficients add diagonal shifts
c_i*(Omega/2pi)^2 before this mixing, so f_A includes their difference.
The two states then mix into dressed states; the r1-like state
moves by +s and the r0-like state by -s, with
s = sign(Delta)*(sqrt(Delta^2 + Omega^2) - |Delta|)/2, so the dressed
(Autler-Townes) transition is f_A + 2s. Near Delta = 0 the two dressed
transitions sit at f_mw -+ Omega and the cavity resonance becomes ambiguous.
energy() stays the bare diagonal energy used in the Hamiltonian;
dressed_energy() and transition() include the shift s.
"""
import math
import numpy as np

DIPOLE_TO_MHZ = 1.602176634e-19 * 5.29177210544e-11 / 6.62607015e-34 / 1e6


def dressing_enabled(config):
    return bool(config.get('DRESS_ENABLED', 0))


def atomic_levels(config):
    levels = {'r0': (0, 0., config['K_R0']),
              'r1': (1, config['F_A_ZERO'], config['K_R1']),
              'wrong': (0, config['F_WRONG_SPLIT'], config['K_WRONG'])}
    if dressing_enabled(config):
        # Effective diagonal corrections from levels outside the driven pair.
        # The explicit r0-r1 drive is still applied once by the Hamiltonian.
        # Coefficients are local to the calibrated carrier and atomic pair.
        for name in ('r0', 'r1'):
            branch, offset, stark = levels[name]
            extra = config.get('DRESS_EXTRA_' + name.upper(), 0.) * config['DRESS_RABI_MHZ']**2
            levels[name] = branch, offset + extra, stark
    return levels


class AtomicModel:
    def __init__(self, config):
        self.config = config
        self.levels = atomic_levels(config)
        self.links = {'r1<-r0': 1.}
        self.microwave = dressing_enabled(config)

    def energy(self, name, field, derivative=False):
        field = np.asarray(field)
        _, offset, stark = self.levels[name]
        return 2*stark*field if derivative else offset+stark*field**2

    def bare_transition(self, field):
        return self.energy('r1', field)-self.energy('r0', field)

    def dressing_detuning(self, field):
        """Bare r0 -> r1 transition minus the microwave frequency (MHz)."""
        return self.bare_transition(field)-self.config['DRESS_FREQ_MHZ']

    def dressing_shift(self, field):
        """Exact light shift (MHz) of the r1-like dressed state (the r0-like
        state moves the opposite way)."""
        field = np.asarray(field, dtype=float)
        if not self.microwave:
            return np.zeros_like(field)
        delta = self.dressing_detuning(field)
        rabi = self.config['DRESS_RABI_MHZ']
        sign = np.where(delta >= 0, 1.0, -1.0)
        return (sign*np.sqrt(delta**2 + rabi**2) - delta)/2

    def dressing_admixture(self, field):
        """Population of the other bare level in each dressed state."""
        field = np.asarray(field, dtype=float)
        if not self.microwave or self.config['DRESS_RABI_MHZ'] == 0:
            return np.zeros_like(field)
        delta = self.dressing_detuning(field)
        return (1 - np.abs(delta)/np.hypot(delta, self.config['DRESS_RABI_MHZ']))/2

    def dressed_energy(self, name, field):
        value = self.energy(name, field)
        sign = {'r1': 1, 'r0': -1}.get(name, 0)
        return value + sign*self.dressing_shift(field) if sign else value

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
            # The dressed transition jumps by 2*Omega where Delta changes sign; that
            # discontinuity is a sign change but not a resonance.
            if abs(float(self.transition(root))-fc) < 1e-6*max(1., abs(fc)):
                roots.append(root)
        if not roots:
            raise ValueError('The dressed atomic model cannot reach cavity resonance.')
        return min(roots, key=lambda r: abs(r-abs(reference)))
