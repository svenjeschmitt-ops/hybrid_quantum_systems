"""Effective transmon-cavity-Rydberg memory model with flux and electric-field control.

Units: time us, ordinary frequency MHz, angular frequency rad/us.
Illustrative parameters; not a calibrated 87Rb level scheme.
Includes an anharmonic three-level transmon and one unwanted Rydberg level.
Run: python backend.py  (opens the parameter panel)
Direct default plots: python backend.py --run
Summary only: python backend.py --paper-figure
Check: python backend.py --check
"""
import argparse
import os
import sys
import json
from tempfile import mkdtemp
if __name__ == "__main__":
    from panel_lifetime import watch_panel_parent
    watch_panel_parent()
from functools import lru_cache
import numpy as np
import matplotlib
import matplotlib.cm
import matplotlib.colors
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.widgets import Button
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import qutip as qt
from pathlib import Path
from simulation_output import trace, write_report
import tolerance_bands
from parked_solver import ParkedSolver, PeriodicSolver, RotatingFrameSolver
from population_labels import CAVITY_ONE_LABEL, resolved_population_labels, population_legend
import simulation_progress as progress
import simulation_stop as stopping
from dissipation import collapse_operators, snapshot
from atomic_model import AtomicModel
from optical_model import build_optics, optical_detuning
from pulse_shapes import pulse_window, parse_shapes

_ASSISTANT_OUTPUT = None
_READ_CLEANUP_START = None
_READ_TC_START = None
_WRITE_GATE_TIME = None
_READ_GATE_TIME = None
_WRITE_TIMING_ACTIVE = False

# Static experimental errors. Only the tolerance scan changes these; all
# nominal controls, timings, couplings and optical carrier phases stay fixed.
TOLERANCE_OFFSETS = dict(FC=0.0, FT=0.0, FA=0.0, FLUX=0.0, EFIELD=0.0)

def cavity_error(t):
    return 2 * np.pi * TOLERANCE_OFFSETS["FC"]


_config_parser = argparse.ArgumentParser(add_help=False)
_config_parser.add_argument("--config")
_config_args, _ = _config_parser.parse_known_args()
_SETTINGS = {}
if _config_args.config:
    try:
        with Path(_config_args.config).open(encoding="utf-8") as config_file:
            _SETTINGS = json.load(config_file)
        if not isinstance(_SETTINGS, dict):
            raise ValueError("settings must be a JSON object")
    except (OSError, ValueError) as exc:
        _config_parser.error(f"Cannot load config {_config_args.config!r}: {exc}")

from hybrid_settings import validate, coupling_strengths, derived, calculated_transmon_frequency, calculated_swap_field, transmon_operating_point, effective_controls, pulse_intervals, resonant_flux, constant_field_intervals, immediate_constant_field_read
from hybrid_settings import fixed_constant_flux_intervals, fixed_control_write_wait, immediate_constant_flux_read, write_mapping_arms
_SETTINGS = validate(_SETTINGS)
_CONTROL_SETTINGS = effective_controls(_SETTINGS)
_PULSE_SHAPES = parse_shapes(_SETTINGS["PULSE_SHAPES"])
_COUPLINGS = coupling_strengths(_SETTINGS)
_ATOMIC_MODEL = AtomicModel(_SETTINGS)
_OPTICAL_SPEC = {}

def parameter(name, default):
    return _CONTROL_SETTINGS.get(name, default)

TWOPI = 2 * np.pi

# Device parameters: EJ/h and EC/h, in MHz.
FC = parameter("FC", 5000.0) # actual cavity frequency in the Hamiltonian
F_T_INTERACTION = transmon_operating_point(_SETTINGS)["transmon_interaction_frequency_MHz"]
EC = parameter("EC", 250.0) # transmon charging energy
EJ_MAX = parameter("EJ_MAX", 20000.0) # maximum JJ energy
ASYMMETRY = parameter("ASYMMETRY", 0.10) # asymmetry between JJ
F_T_PARK = calculated_transmon_frequency(_SETTINGS, _CONTROL_SETTINGS["PHI_PARK"])
# Derived g/(2*pi) in MHz -> angular coupling in rad/us for the Hamiltonian.
G_TC = TWOPI * _COUPLINGS["transmon_coupling_MHz"]
G_AC = TWOPI * _COUPLINGS["atom_coupling_MHz"]

# Example low-field Stark coefficients, defined by shift/h = K*E^2.
# K is MHz/(V/cm)^2, already INCLUDING the conventional -alpha/(2h).
# These are placeholders, not parameters of a selected rubidium pair.
F_A_ZERO = parameter("F_A_ZERO", 5150.0)
K_R0 = parameter("K_R0", -2.0)
K_R1 = parameter("K_R1", -12.0)
E_PARK = parameter("E_PARK", 0.0)
# Total electric field at the atom at the pulse peak; independent of the cavity frequency.
E_SWAP = calculated_swap_field(_SETTINGS)

# Coherence times (us), phenomenological Markovian rates.
T1_T = parameter("T1_T", 100.0)
TPHI_T = parameter("TPHI_T", 150.0)
T1_C = parameter("T1_C", 200.0)
TAU_R0 = parameter("TAU_R0", 100.0)
TAU_R1 = parameter("TAU_R1", 100.0)
# Paper example: 43P3/2 is 1320 MHz above 43P1/2 (PDF p. 8).
# Only the neighbor splitting is borrowed; the full atomic pair is illustrative.
F_WRONG_SPLIT = parameter("F_WRONG_SPLIT", 1320.0)
REL_WRONG_DIPOLE = parameter("REL_WRONG_DIPOLE", 1.0)
K_WRONG = parameter('K_WRONG', K_R0)         # placeholder: replace with this level's Stark coefficient
TAU_WRONG = parameter("TAU_WRONG", 100.0)
TPHI_R = parameter("TPHI_R", 100.0)
TPHI_H = parameter("TPHI_H", 100000.0)

# Smooth optical pulses: integral Omega(t) dt = pi.
OMEGA = TWOPI * parameter('OMEGA', 20.0)
OMEGA_1 = TWOPI * parameter('OMEGA_1', 20.0)
T_OPT = TWOPI / OMEGA
T_OPT_1 = TWOPI / OMEGA_1
GAP = parameter("GAP", 0.01)
STORAGE = parameter("STORAGE", 5.0)
MAX_STEP = parameter("MAX_STEP", 0.0005)
OMEGA_EF = parameter("OMEGA_EF", 0.0)

PHI_PARK = _CONTROL_SETTINGS["PHI_PARK"]
# Applied interaction flux sets the resonance independently of FC.
PHI_SWAP = _CONTROL_SETTINGS["PHI_SWAP"]

def transmon_frequency(phi):
    ej = EJ_MAX * np.sqrt(
        np.cos(np.pi * phi)**2
        + ASYMMETRY**2 * np.sin(np.pi * phi)**2
    )
    return np.sqrt(8 * EC * ej) - EC

# Entered durations of the rounded TC and AC pulses. Rounded controls reach the
# interaction point only at the pulse midpoint, so pi/(2*g) is only a reference.
PREP = (0.0, T_OPT)
if OMEGA_EF:
    MAX_STEP = min(MAX_STEP, T_OPT / 16)
TC_DURATION = _SETTINGS["TC_PULSE_DURATION_NS"] / 1000
AC_DURATION = _SETTINGS["AC_PULSE_DURATION_NS"] / 1000
# Resolve seeded sample intervals and narrow Gaussian features even when the
# user-specified maximum step is larger than their time scale.
_durations = {'optical0': T_OPT, 'optical1': T_OPT_1, 'flux': TC_DURATION, 'voltage': AC_DURATION}
# Simultaneous exchange can be shorter than either sequential pulse.
_sim_min_duration = _SETTINGS['SIM_HOLD_SCALE']*np.pi/np.hypot(G_TC, G_AC)
for _channel, _spec in _PULSE_SHAPES.items():
    _duration = _durations[_channel]
    if _channel in ('flux', 'voltage') and _sim_min_duration > 0:
        _duration = min(_duration, _sim_min_duration)
    if _spec['noise']:
        MAX_STEP = min(MAX_STEP, _duration/128)
    for _, _, _width in _spec['gaussians']:
        MAX_STEP = min(MAX_STEP, _duration*_width/4)
TC, AC = pulse_intervals(_SETTINGS, PREP[1]+GAP, TC_DURATION, AC_DURATION)
_FIXED_WRITE_WAIT_NS = fixed_control_write_wait(_SETTINGS)
_MAPPING_START = max(TC[1], AC[1]) + GAP
if _FIXED_WRITE_WAIT_NS is not None:
    if _SETTINGS["CONSTANT_FLUX"]:
        TC, AC, _MAPPING_START = fixed_constant_flux_intervals(_SETTINGS, PREP[1], AC_DURATION, "write")
    else:
        TC, AC, _MAPPING_START = constant_field_intervals(_SETTINGS, PREP[1]+GAP, TC_DURATION, "write")
MAP0, MAP1 = write_mapping_arms(_SETTINGS, _MAPPING_START, T_OPT, T_OPT_1)
MAP = (_MAPPING_START, max(MAP0[1], MAP1[1]))
T_END = MAP[1] + STORAGE
_NOMINAL_AC = AC

def smooth_window(t, start, end):
    """One sin-squared excursion, with zero value and slope at both ends.

    This finite pulse has a nonzero spectral width; it is not a continuous
    single-frequency drive. The full interval sets its rise and fall time.
    """
    if t <= start or t >= end:
        return 0.0
    return float(np.sin(np.pi * (t - start) / (end - start))**2)

def shaped_window(t, start, end, channel):
    return pulse_window(t, start, end, _PULSE_SHAPES, channel)


def optical_envelope(t, start, end, arm=0):
    return (OMEGA if arm == 0 else OMEGA_1) * shaped_window(t, start, end, f'optical{arm}')


def flux(t):
    return PHI_PARK + (PHI_SWAP - PHI_PARK) * shaped_window(t, *TC, 'flux') + TOLERANCE_OFFSETS["FLUX"]


def applied_field(t):
    """Commanded total electric field at the atom (V/cm), without tolerance offsets."""
    return E_PARK + (E_SWAP - E_PARK) * shaped_window(t, *AC, 'voltage')

def electric_field(t):
    return applied_field(t) + TOLERANCE_OFFSETS["EFIELD"]

# The cavity always keeps Fock states |0>, |1>, and |2>, and the transmon
# always keeps g, e and f, so leakage out of the qubit subspace (for example
# from the dressing drive adding excitations) stays visible.
NC = 3
NT = 3
# Microwave dressing adds the auxiliary Rydberg level as a seventh atom state.
DRESSED = _ATOMIC_MODEL.dressed
NA = 7 if DRESSED else 6
g, e = (qt.basis(NT, j) for j in (0, 1))
f = qt.basis(NT, 2)
h0, h1, r0, r1, lost, wrong = [qt.basis(NA, j) for j in range(6)]
ATOM_STATES = dict(zip(("h0", "h1", "r0", "r1", "lost", "wrong"),
                       (h0, h1, r0, r1, lost, wrong)))
if DRESSED:
    dress = ATOM_STATES["dress"] = qt.basis(NA, 6)
IT, IC, IA = qt.qeye(NT), qt.qeye(NC), qt.qeye(NA)

def A(target, source):
    return qt.tensor(IT, IC, target * source.dag())

# Oscillator matrix elements give sqrt(2) for f -> e.
sm = qt.tensor(qt.destroy(NT), IC, IA)
Nt = qt.tensor(qt.num(NT), IC, IA)
Ptransmon_leakage = qt.tensor(f.proj(), IC, IA)
H_anharm = -TWOPI * EC * Ptransmon_leakage
a = qt.tensor(IT, qt.destroy(NC), IA)
Pe = qt.tensor(e.proj(), IC, IA)
n = a.dag() * a
_CAVITY_POPULATIONS = {f"cavity_level_{j}": qt.tensor(IT, qt.basis(NC, j).proj(), IA)
                       for j in range(NC)}
if NC > 2:
    _CAVITY_POPULATIONS["cavity_multiphoton_population"] = sum(
        _CAVITY_POPULATIONS[f"cavity_level_{j}"] for j in range(2, NC))
Ph0, Ph1, Pr0, Pr1, Plost = [A(s, s) for s in (h0, h1, r0, r1, lost)]
Pwrong_base = A(wrong, wrong)
Pwrong = Pwrong_base
Pdress = A(dress, dress) if DRESSED else 0 * Pr0
# Continuous microwave dressing in its rotating frame: a static coupling
# (Omega/2)(|dress><target| + h.c.), with Omega = 2pi * DRESS_RABI_MHZ.
H_dress = (np.pi * _SETTINGS["DRESS_RABI_MHZ"]
           * (A(dress, ATOM_STATES[_ATOMIC_MODEL.target])
              + A(ATOM_STATES[_ATOMIC_MODEL.target], dress))) if DRESSED else None
# Direct dressing drives r0 <-> r1 itself. r1 sits in the cavity frame
# (FC removed), so the microwave keeps the phase exp(-i 2pi (f_mw - FC) t),
# with t measured from the start of each simulated stage.
DIRECT_DRESSED = _ATOMIC_MODEL.direct
_DIRECT_MW_DETUNING = TWOPI * (_SETTINGS["DRESS_FREQ_MHZ"] - FC)
Zt = 2 * Nt - qt.tensor(IT, IC, IA)
Zr = Pr1 - Pr0
Zh = Ph1 - Ph0


def transmon_drive_envelope(t):
    """Peak-normalized e-f Rabi frequency in MHz during write preparation."""
    return OMEGA_EF * pulse_window(t, *PREP, {}, "transmon_ef")


def transmon_drive_terms():
    """Selective e-f drive at the nominal preparation flux, in the cavity frame."""
    if not OMEGA_EF:
        return []
    raising = qt.tensor(f * e.dag(), IC, IA)
    detuning = TWOPI * (F_T_PARK - EC - FC)

    def drive(t):
        return np.pi * transmon_drive_envelope(t) * np.exp(-1j * detuning * t)

    def drive_conj(t):
        return np.conj(drive(t))

    return [[raising, drive], [raising.dag(), drive_conj]]


def atomic_energy_MHz(name, field, offsets=True, dressed=False):
    """Atomic energy in the fixed cavity frame, with optional static error.

    dressed=True adds the microwave light shift of the dressed target level
    (for carriers and detuning estimates); Hamiltonian terms use bare energies.
    """
    branch = _ATOMIC_MODEL.levels[name][0]
    energy = _ATOMIC_MODEL.dressed_energy if dressed else _ATOMIC_MODEL.energy
    return (energy(name, field)-branch*FC
            + (branch*TOLERANCE_OFFSETS["FA"] if offsets else 0.0))


def atom_detuning_MHz(field, offsets=True):
    """Dressed r0 -> r1 transition minus cavity frequency (MHz)."""
    return (atomic_energy_MHz("r1", field, offsets, dressed=True)
            - atomic_energy_MHz("r0", field, offsets, dressed=True))


def direct_dressing_coefficient(t, offset=0.0):
    return np.pi * _SETTINGS["DRESS_RABI_MHZ"] * np.exp(-1j * _DIRECT_MW_DETUNING * (t + offset))


def direct_dressing_conj(t, offset=0.0):
    return np.conj(direct_dressing_coefficient(t, offset))


def read_microwave_offset():
    """Write-clock time at read t = 0: the continuous microwave keeps its phase
    through writing (ends at MAP[1]) and storage."""
    return MAP[1] + STORAGE


def dressing_terms(field_function, time_offset=0.0):
    """Microwave dressing terms: auxiliary-level energy and static coupling,
    or with DRESS_DIRECT the oscillating r0 <-> r1 drive. time_offset is the
    write-clock time at this stage's t = 0 (only the direct drive depends on it)."""
    if DIRECT_DRESSED:
        def drive(t, offset=float(time_offset)):
            return direct_dressing_coefficient(t, offset)
        def drive_conj(t, offset=float(time_offset)):
            return direct_dressing_conj(t, offset)
        return [[A(r1, r0), drive], [A(r0, r1), drive_conj]]
    if not DRESSED:
        return []
    def delta_dress(t):
        return TWOPI * atomic_energy_MHz("dress", field_function(t))
    return [[Pdress, delta_dress], H_dress]


def multilevel_metrics(states):
    """Unconditional populations of resolved levels and leakage subspaces."""
    if isinstance(states, qt.Qobj):
        states = [states]
    ops = {"transmon_leakage": Ptransmon_leakage,
           "atom_unwanted_population": Pwrong,
           "atom_neighbor_wrong": Pwrong_base,
           **({"atom_dressing_level": Pdress} if DRESSED else {}),
           **{f"transmon_level_{j}": qt.tensor(qt.basis(NT, j).proj(), IC, IA)
              for j in range(NT)},
           **_CAVITY_POPULATIONS}
    return {name: np.real(qt.expect(op, states)) for name, op in ops.items()}



def cavity_one_population(states):
    """Return the probability of exactly one cavity photon."""
    return np.real(qt.expect(_CAVITY_POPULATIONS["cavity_level_1"], states))


def _dressing_eigenvectors(field):
    """Eigenvectors of [[0, Omega/2], [Omega/2, Delta(E)]] (MHz) and the index
    of the column that follows the second basis state (r1, or the auxiliary level)."""
    rabi = _SETTINGS["DRESS_RABI_MHZ"]
    delta = float(_ATOMIC_MODEL.dressing_detuning(field))
    if DIRECT_DRESSED:
        delta += TOLERANCE_OFFSETS["FA"]
    _, vectors = np.linalg.eigh([[0., rabi/2], [rabi/2, delta]])
    return vectors, int(np.argmax(abs(vectors[1])))


def dressed_rydberg_kets(field, time=0.0):
    """Atomic kets (r0-like, r1-like) at the given field and write-clock time.

    Direct dressing: v0|r0> + v1 exp(-i 2pi (f_mw - FC) t)|r1> in the cavity frame.
    Auxiliary dressing: the dressed target is v_t|t> + v_d|d> (static); the
    other Rydberg level is bare. Without dressing: bare r0 and r1.
    """
    if DIRECT_DRESSED:
        vectors, upper = _dressing_eigenvectors(field)
        phase = np.exp(-1j * _DIRECT_MW_DETUNING * time)
        kets = [vectors[0, column]*r0 + vectors[1, column]*phase*r1 for column in (1-upper, upper)]
        return tuple(kets)
    if DRESSED:
        vectors, auxiliary = _dressing_eigenvectors(field)
        column = 1 - auxiliary  # the target-like state
        target = ATOM_STATES[_ATOMIC_MODEL.target]
        dressed = vectors[0, column]*target + vectors[1, column]*dress
        return (dressed, r1) if _ATOMIC_MODEL.target == "r0" else (r0, dressed)
    return r0, r1


def direct_dressed_populations(times, states, field_function, time_offset=0.0):
    """Populations of the r0-like and r1-like microwave-dressed states (direct
    dressing only); time_offset is the write-clock time at this stage's t = 0."""
    if not DIRECT_DRESSED:
        return {}
    result = {"atom_dressed_r0": [], "atom_dressed_r1": []}
    for t, state in zip(times, states):
        for key, ket in zip(("atom_dressed_r0", "atom_dressed_r1"),
                            dressed_rydberg_kets(field_function(t), t + time_offset)):
            result[key].append(np.real(qt.expect(A(ket, ket), state)))
    return {key: np.asarray(values) for key, values in result.items()}


def plot_resolved_populations(axis, times, states, selection=None, field=None, time_offset=0.0):
    """Append individual levels; the first eight curves retain their tolerance bands.

    With direct r0 <-> r1 dressing and a field function, also plot the
    dressed-state populations.
    """
    times = np.asarray(times)
    selection = slice(None) if selection is None else selection
    series = multilevel_metrics(states)
    if field is not None:
        series.update(direct_dressed_populations(times, states, field, time_offset))
    colors = {line.get_label(): line.get_color() for line in axis.lines}
    for key, label in resolved_population_labels(series).items():
        # Dressed states share the colour of their bare level.
        style = {"color": colors[label[-2:]]} if label.startswith("dressed ") and label[-2:] in colors else {}
        axis.plot(times[selection], series[key][selection], "--", label=label, **style)


def multilevel_summary(states):
    return {name: {"final": float(values[-1]), "peak_sampled": float(np.max(values))}
            for name, values in multilevel_metrics(states).items()}

# Rotating frame: cavity frequency removed; hyperfine reference energies
# removed separately; lower Rydberg reference is its zero-field energy.
# Thus upper Rydberg reference offset is F_A_ZERO - FC.
def delta_t(t):
    return TWOPI * (transmon_frequency(flux(t)) + TOLERANCE_OFFSETS["FT"] - FC)

def delta_r0(t):
    return TWOPI * atomic_energy_MHz("r0", electric_field(t))

def delta_r1(t):
    return TWOPI * atomic_energy_MHz("r1", electric_field(t))

def delta_wrong(t):
    return TWOPI * atomic_energy_MHz("wrong", electric_field(t))

def prep_coeff(t):
    return 0.5 * optical_envelope(t, *PREP) * np.exp(-1j * D_R0_PARK * (t-PREP[0]))

def prep_conj(t):
    return np.conj(prep_coeff(t))

# Mapping occurs at the compensated park field. The optical carrier
# phases below keep each effective optical arm resonant in this frame.
D_R0_PARK = TWOPI * (atomic_energy_MHz("r0", E_PARK, offsets=False, dressed=True) + optical_detuning(_SETTINGS, 0))
D_R1_PARK = TWOPI * (atomic_energy_MHz("r1", E_PARK, offsets=False, dressed=True) + optical_detuning(_SETTINGS, 1))

def map0_coeff(t):
    return 0.5 * optical_envelope(t, *MAP0) * np.exp(
        1j * D_R0_PARK * (t - MAP0[0])
    )

def map1_coeff(t):
    return 0.5 * optical_envelope(t, *MAP1, arm=1) * np.exp(
        1j * D_R1_PARK * (t - MAP1[0])
    )

def map0_conj(t):
    return np.conj(map0_coeff(t))

def map1_conj(t):
    return np.conj(map1_coeff(t))

# The original model keeps both couplings active; optional switching below is
# an idealized additional hardware assumption, not an effect of detuning.
Rplus = A(r1, r0)
H_TC = G_TC * (a.dag() * sm + a * sm.dag())
H_AC = G_AC * (a * Rplus + a.dag() * Rplus.dag())
H_coupling = H_TC + H_AC
# The same laser drives the desired and undesired optical transitions.
# Hermitian-conjugate terms also allow stimulated return from the wrong state.
# The reverse r0->h0 mapping pulse can therefore excite h0->wrong as well.
Bprep = A(r0, h0) + REL_WRONG_DIPOLE * A(wrong, h0)
Bmap0 = A(h0, r0) + REL_WRONG_DIPOLE * A(h0, wrong)
Bmap1 = A(h1, r1)
def coupling_terms(field, transmon_coupling=G_TC):
    """Keep the constant cavity couplings active."""
    if transmon_coupling == G_TC:
        return [H_coupling]
    return [H_coupling + (transmon_coupling-G_TC)*(a.dag()*sm+a*sm.dag())]


def transfer_couplings(direction, switch_time):
    """Idealized instantaneous destination-coupling switch, or always on."""
    if switch_time is None:
        return coupling_terms(electric_field)
    def enabled(t):
        return float(t >= switch_time)
    return [H_TC, [H_AC, enabled]] if direction == 'write' else [[H_TC, enabled], H_AC]


def integration_points(start, end, switch_time):
    return [float(start), float(switch_time), float(end)] if switch_time is not None and start < switch_time < end else [float(start), float(end)]


def atomic_field_derivative(t, field):
    """Derivative of the quadratic atomic Stark Hamiltonian."""
    value = field(t)
    operator = sum((TWOPI*float(_ATOMIC_MODEL.energy(name, value, derivative=True))*A(ATOM_STATES[name], ATOM_STATES[name])
                    for name in _ATOMIC_MODEL.levels), 0*Pr0)
    return operator


def optical_protocol(pulses, nominal_field=E_PARK):
    return build_optics(_DISSIPATION_MODEL, pulses, nominal_field)


# Avoid relying on sys.modules for backends loaded via importlib in callers.
# The namespace holds references to the same controls/operators and tolerance dict.
from types import SimpleNamespace
_DISSIPATION_MODEL = SimpleNamespace(**globals())
_WRITE_OPTICAL_H, _WRITE_OPTICAL_COPS = optical_protocol([(0, PREP), (0, MAP0), (1, MAP1)])
H = qt.QobjEvo([
    *coupling_terms(electric_field), H_anharm, *transmon_drive_terms(),
    [n, cavity_error], [Nt, delta_t], [Pr0, delta_r0], [Pr1, delta_r1],
    [Pwrong_base, delta_wrong], *dressing_terms(electric_field),
]) + _WRITE_OPTICAL_H



def protocol_c_ops(flux_control, field_control, optical0, optical1, optical_collapses=()):
    """Share constant channels; bind control-dependent channels to this protocol."""
    channels = collapse_operators(_DISSIPATION_MODEL, flux_control, field_control,
                                  optical0, optical1)
    return ([op for op in C_OPS if isinstance(op, qt.Qobj)]
            + [op for op in channels if isinstance(op, qt.QobjEvo)]
            + [op for op in optical_collapses if isinstance(op, qt.QobjEvo)])


C_OPS = collapse_operators(_DISSIPATION_MODEL, flux, electric_field,
    lambda t: optical_envelope(t, *PREP) + optical_envelope(t, *MAP0),
    lambda t: optical_envelope(t, *MAP1, arm=1)) + _WRITE_OPTICAL_COPS


def configure_write_atom_start(start, honor_tc=False, mapping_start=None):
    """Move the atom pulse and its following optical mapping together."""
    global AC, MAP0, MAP1, MAP, T_END, H, C_OPS, _WRITE_OPTICAL_H, _WRITE_OPTICAL_COPS
    if _FIXED_WRITE_WAIT_NS is not None:
        AC = _NOMINAL_AC
        map_start = _MAPPING_START if mapping_start is None else mapping_start
    else:
        AC = (float(start), float(start) + AC_DURATION)
        map_start = (mapping_start if mapping_start is not None else
                     (max(AC[1], TC[1]) + GAP if honor_tc else AC[1] + GAP))
    MAP0, MAP1 = write_mapping_arms(_SETTINGS, map_start, T_OPT, T_OPT_1)
    MAP = (map_start, max(MAP0[1], MAP1[1]))
    T_END = MAP[1] + STORAGE
    _WRITE_OPTICAL_H, _WRITE_OPTICAL_COPS = optical_protocol([(0, PREP), (0, MAP0), (1, MAP1)])
    H = qt.QobjEvo([
        *transfer_couplings('write', _WRITE_GATE_TIME), H_anharm, *transmon_drive_terms(),
        [n, cavity_error], [Nt, delta_t], [Pr0, delta_r0], [Pr1, delta_r1],
        [Pwrong_base, delta_wrong], *dressing_terms(electric_field),
    ]) + _WRITE_OPTICAL_H
    C_OPS = collapse_operators(_DISSIPATION_MODEL, flux, electric_field,
        lambda t: optical_envelope(t, *PREP) + optical_envelope(t, *MAP0),
        lambda t: optical_envelope(t, *MAP1, arm=1)) + _WRITE_OPTICAL_COPS
    if "parked_storage_solver" in globals():
        parked_storage_solver.cache_clear()
        _noiseless_periodic_storage.cache_clear()
    if "transfer_fidelity_data" in globals():
        transfer_fidelity_data.cache_clear()


def parked_c_ops(operators=None, time=None):
    return snapshot(C_OPS if operators is None else operators,
                    MAP[1] if time is None else time)


def time_grid(include_storage=True):
    # Include every stage endpoint explicitly in the recorded output.
    points = [np.linspace(0, MAP[1], 1801)]
    if _WRITE_GATE_TIME is not None and 0 <= _WRITE_GATE_TIME <= MAP[1]:
        points.append(np.asarray([_WRITE_GATE_TIME]))
    for interval in (PREP, TC, AC, MAP0, MAP1):
        points.append(np.asarray(interval))
    points.append(np.asarray([sum(PREP) / 2, sum(TC) / 2, sum(AC) / 2]))
    if include_storage:
        points.append(np.linspace(MAP[1], T_END, 301))
    points = np.unique(np.concatenate(points))
    return points[points <= (T_END if include_storage else MAP[1])]

def simulate(alpha, beta, noisy=True, include_storage=True):
    q = (alpha * g + beta * e).unit()
    psi = qt.tensor(q, qt.basis(NC, 0), h0)
    ts = time_grid(include_storage)
    options = {
        "store_states": True, "atol": 1e-11, "rtol": 1e-9, "method": "dop853",
        "max_step": MAX_STEP, "nsteps": 100000,
    }
    if noisy:
        result = stopping.solve(qt.mesolve, H, qt.ket2dm(psi), ts, c_ops=C_OPS, options=options)
    else:
        result = stopping.solve(qt.sesolve, H, psi, ts, options=options)
    return ts, result.states


def optimize_constant_flux_write(samples=None):
    """Sample atom pulse timings and score the complete mapped write."""
    configure_write_atom_start(_NOMINAL_AC[0], honor_tc=True)
    earliest = PREP[1] + GAP
    if _WRITE_GATE_TIME is not None:
        earliest = max(earliest, _WRITE_GATE_TIME - AC_DURATION)
    latest = max(earliest, _NOMINAL_AC[0])
    # Resolve the transmon–cavity oscillation; a fixed 17-point grid can
    # undersample it and falsely select a boundary point.
    if samples is None:
        detuning = (transmon_frequency(PHI_SWAP) - FC)
        exchange_frequency = np.hypot(detuning, 2 * G_TC / TWOPI)
        samples = min(65, max(17, int(np.ceil(4 * (latest - earliest) * exchange_frequency)) + 1))
    candidates = np.linspace(earliest, latest, samples) if earliest < latest else np.array([latest])
    configure_write_atom_start(latest, honor_tc=True)
    # Four linearly independent inputs determine the six cardinal outputs.
    inputs = ((1, 0), (0, 1), (1, 1), (1, 1j))
    options = {"store_states": True, "atol": 1e-11, "rtol": 1e-9,
               "method": "dop853", "max_step": MAX_STEP, "nsteps": 100000}
    times = np.unique(np.r_[0., candidates, ([_WRITE_GATE_TIME] if _WRITE_GATE_TIME is not None else [])])
    before = []
    # All candidates have identical controls before the atom pulse starts.
    for index, (alpha, beta) in enumerate(inputs):
        progress.update(.1 * index / len(inputs), f"Preparing write timing input {index + 1}/4")
        initial = qt.tensor((alpha * g + beta * e).unit(), qt.basis(NC, 0), h0).proj()
        result = stopping.solve(qt.mesolve, H, initial, times, c_ops=C_OPS, options=options)
        before.append(result.states)
    scores = np.zeros(len(candidates))
    try:
        for j, start in enumerate(candidates):
            progress.update(.1 + .9 * j / len(candidates), f"Testing write timing {j + 1}/{len(candidates)}")
            print(f"Optimizing constant-flux write: timing {j + 1}/{len(candidates)}", flush=True)
            configure_write_atom_start(start)
            finals = []
            for index, (alpha, beta) in enumerate(inputs):
                state = before[index][np.searchsorted(times, start)]
                final = stopping.solve(qt.mesolve, H, state, integration_points(start, MAP[1], _WRITE_GATE_TIME),
                                       c_ops=C_OPS, options=options).states[-1]
                finals.append(final)
            rho0, rho1, rho_plus, rho_plus_i = finals
            output_states = (rho0, rho1, rho_plus, rho0 + rho1 - rho_plus,
                             rho_plus_i, rho0 + rho1 - rho_plus_i)
            targets = (g, e, (g+e).unit(), (g-e).unit(),
                       (g+1j*e).unit(), (g-1j*e).unit())
            scores[j] = sum(float(np.real(qt.expect(atomic_storage_effect(target), state)))
                            for target, state in zip(targets, output_states)) / 6
    finally:
        configure_write_atom_start(_NOMINAL_AC[0], honor_tc=True)
    best = int(np.argmax(scores))
    return {"atom_start_us": float(candidates[best]),
            "write_time_us": float(candidates[best] + AC_DURATION + GAP + max(T_OPT, T_OPT_1)),
            "mean_six_state_joint_fidelity": float(scores[best]),
            "search_start_us": float(candidates[0]), "search_end_us": float(candidates[-1]),
            "samples": int(len(candidates)), "at_search_boundary": best in (0, len(candidates)-1)}


def _six_state_fidelities(finals, mode):
    rho0, rho1, plus, plus_i = finals
    states = (rho0, rho1, plus, rho0+rho1-plus, plus_i, rho0+rho1-plus_i)
    targets = (g, e, (g+e).unit(), (g-e).unit(), (g+1j*e).unit(), (g-1j*e).unit())
    return tuple(float(np.real(qt.expect(_target_effect(t, mode), s))) for t, s in zip(targets, states))


def _target_effect(target, mode):
    """Unconditional joint target projector for a transmon-qubit logical state."""
    return atomic_storage_effect(target) if mode == 'write' else qt.tensor(target, qt.basis(NC, 0), h0).proj()


def _six_state_mean(finals, mode):
    return sum(_six_state_fidelities(finals, mode))/6


def bloch_fidelity_matrix(finals, mode):
    """Exact fidelity of every pure input from the g, e, +, +i outputs.

    The transfer is a linear map and the target projector is linear in the
    input projector, so with v = (1, x, y, z) the Bloch vector of the input,
    F = v @ M @ v. Bloch convention: |g> is z = +1, |+> is x = +1, (g+ie)/sqrt2 is y = +1.
    """
    rho0, rho1, plus, plus_i = (qt.ket2dm(s) if s.isket else s for s in finals)
    # Images of I, X, Y, Z under the transfer map.
    outputs = (rho0+rho1, 2*plus-rho0-rho1, 2*plus_i-rho0-rho1, rho0-rho1)
    e0, e1, ep, epi = (_target_effect(t, mode) for t in (g, e, (g+e).unit(), (g+1j*e).unit()))
    effects = (e0+e1, 2*ep-e0-e1, 2*epi-e0-e1, e0-e1)
    matrix = np.array([[np.real((E*R).tr()) for R in outputs] for E in effects]) / 4
    return (matrix + matrix.T) / 2


def bloch_fidelity(matrix, theta, phi):
    """Fidelity on a grid of input polar angles theta and phases phi (radians)."""
    v = np.stack([np.ones_like(theta), np.sin(theta)*np.cos(phi),
                  np.sin(theta)*np.sin(phi), np.cos(theta)])
    return np.einsum('a...,ab,b...->...', v, matrix, v)


def entanglement_fidelity(matrix):
    """Bell-state fidelity when the transmon half of (|0>_R|g> + |1>_R|e>)/sqrt2 is transferred.

    R is an ideal, idle reference qubit. The target is (|0>_R|T_g> + |1>_R|T_e>)/sqrt2
    with the same unconditional joint targets as the single-state fidelity.
    """
    return float(np.trace(matrix) / 2)


def _logical_targets(mode):
    """Joint states that encode logical 0 and 1 at the end of a transfer."""
    if mode == "write":
        return [qt.tensor(g, qt.basis(NC, 0), h) for h in (h0, h1)]
    return [qt.tensor(t, qt.basis(NC, 0), h0) for t in (g, e)]


def reference_memory_state(finals, mode):
    """Reference-qubit x logical-memory state after transferring half of a Bell pair.

    The input is (|0>_R|g> + |1>_R|e>)/sqrt2 with an ideal, idle reference R. The
    transfer acts on |i><j| linearly, so the four tomography outputs determine
    rho_out = 1/2 sum_ij |i><j|_R (x) Phi(|i><j|). The memory side is then
    restricted to the logical subspace without renormalising: the trace is the
    probability of ending in that subspace, and leaked weight counts as error.
    """
    rho0, rho1, plus, plus_i = (qt.ket2dm(s) if s.isket else s for s in finals)
    x_image, y_image = 2*plus - rho0 - rho1, 2*plus_i - rho0 - rho1
    images = {(0, 0): rho0, (1, 1): rho1,
              (0, 1): (x_image + 1j*y_image) / 2, (1, 0): (x_image - 1j*y_image) / 2}
    targets = np.hstack([t.full() for t in _logical_targets(mode)])
    rho = np.zeros((4, 4), dtype=complex)
    for (i, j), image in images.items():
        rho[2*i:2*i+2, 2*j:2*j+2] = targets.conj().T @ image.full() @ targets / 2
    return (rho + rho.conj().T) / 2


def concurrence(rho):
    """Wootters concurrence; for a subnormalised state it scales with the trace."""
    yy = np.kron([[0, -1j], [1j, 0]], [[0, -1j], [1j, 0]])
    eig = np.linalg.eigvals(rho @ yy @ rho.conj() @ yy)
    lam = np.sort(np.sqrt(np.clip(eig.real, 0, None)))[::-1]
    return float(max(0.0, lam[0] - lam[1:].sum()))


def entanglement_metrics(finals, mode):
    rho = reference_memory_state(finals, mode)
    bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
    fidelity = float(np.real(bell @ rho @ bell))
    # Independent route through the Bloch-sphere matrix.
    assert abs(fidelity - entanglement_fidelity(bloch_fidelity_matrix(finals, mode))) < 1e-6
    probability = float(np.real(np.trace(rho)))
    unconditional = concurrence(rho)
    return {"state": rho, "bell_fidelity": fidelity, "logical_probability": probability,
            "coherence_phase_deg": float(np.degrees(np.angle(rho[0, 3]))),
            "concurrence_unconditional": unconditional,
            "concurrence_in_logical_subspace": unconditional / probability if probability > 1e-12 else 0.0}


def bloch_sphere_finals(mode, source="hyperfine"):
    """Final states of the standard protocol for the four tomography inputs."""
    finals = []
    for index, (alpha, beta) in enumerate(((1, 0), (0, 1), (1, 1), (1, 1j))):
        print(f"Bloch sphere: {mode} input {index + 1}/4", flush=True)
        if mode == "write":
            finals.append(simulate(alpha, beta, noisy=True, include_storage=False)[1][-1])
        else:
            norm = np.hypot(abs(alpha), abs(beta))
            initial = stored_retrieval_initial(alpha/norm, beta/norm, source)
            finals.append(evolve_read(initial, source=source)[1][-1])
    return finals


def optimize_constant_field_write(samples=17, atom_start=None):
    """Sample mapping times with a constant field or a fixed atom pulse start."""
    previous = PREP[1] if _SETTINGS['CONSTANT_FLUX'] else max(PREP[1], TC[1])
    if atom_start is None:
        earliest = max(previous, _WRITE_GATE_TIME if _WRITE_GATE_TIME is not None else previous) + GAP
        atom_start = earliest
    else:
        earliest = max(atom_start + AC_DURATION, _WRITE_GATE_TIME if _WRITE_GATE_TIME is not None else atom_start) + GAP
    rate = np.hypot(atom_detuning_MHz(E_SWAP, offsets=False), 2*G_AC/TWOPI)
    window = min(1., max(.04, 2/rate)) if rate > 1e-12 else .04
    candidates = np.linspace(earliest, earliest+window, samples)
    inputs = ((1,0),(0,1),(1,1),(1,1j))
    options = dict(store_states=True, atol=1e-11, rtol=1e-9, method='dop853', max_step=MAX_STEP, nsteps=100000)
    scores = []
    try:
        configure_write_atom_start(atom_start, mapping_start=float(candidates[-1]))
        times = np.unique(np.r_[0., candidates, ([_WRITE_GATE_TIME] if _WRITE_GATE_TIME is not None else [])])
        prefixes = []
        for i,(a,c) in enumerate(inputs):
            progress.update(.1*i/len(inputs), f'Preparing write input {i+1}/{len(inputs)}')
            initial = qt.tensor((a*g+c*e).unit(), qt.basis(NC,0), h0).proj()
            prefixes.append(stopping.solve(qt.mesolve,H,initial,times,c_ops=C_OPS,options=options).states)
        for j,start in enumerate(candidates):
            progress.update(.1+.9*j/len(candidates), f'Testing write timing {j+1}/{len(candidates)}')
            configure_write_atom_start(atom_start, mapping_start=float(start))
            finals = [stopping.solve(qt.mesolve,H,p[np.searchsorted(times,start)],integration_points(start, MAP[1], _WRITE_GATE_TIME),c_ops=C_OPS,options=options).states[-1] for p in prefixes]
            scores.append(_six_state_mean(finals,'write'))
    finally:
        configure_write_atom_start(_NOMINAL_AC[0], honor_tc=True)
    best = int(np.argmax(scores))
    return dict(atom_start_us=float(atom_start),mapping_start_us=float(candidates[best]),
                write_time_us=float(candidates[best]+max(T_OPT,T_OPT_1)),
                mean_six_state_joint_fidelity=float(scores[best]), search_start_us=float(candidates[0]),
                search_end_us=float(candidates[-1]), samples=len(candidates),
                at_search_boundary=best in (0,len(candidates)-1))


def estimate_constant_flux_write_timing():
    """Start the atom pulse at the first cavity-exchange peak after preparation.

    The isolated transmon–cavity estimate supplies a fast timing reference;
    the full model still determines the actual final transfer fidelity.
    """
    detuning = transmon_frequency(PHI_SWAP) - FC
    frequency = np.hypot(detuning, 2 * G_TC / TWOPI)
    earliest = PREP[1] + GAP
    if frequency <= 0:
        start = earliest
    else:
        first_peak = 1 / (2 * frequency)
        period = 1 / frequency
        start = first_peak + max(0, int(np.ceil((earliest - first_peak) / period))) * period
    return {"atom_start_us": float(start),
            "write_time_us": float(start + AC_DURATION + GAP + max(T_OPT, T_OPT_1)),
            "timing_method": "first isolated transmon-cavity exchange peak after preparation",
            "exchange_frequency_MHz": float(frequency)}


def automatic_constant_field_mapping():
    """Choose the first substantial atomic-excitation peak after the prior pulse.

    Run one excited-input trajectory with preparation but without mapping;
    this includes the actual flux waveform and always-on couplings. The
    mapping start is an estimate because the finite mapping pulse also acts
    while the coupled system is evolving.
    """
    from scipy.signal import find_peaks
    previous_end = PREP[1] if _SETTINGS["CONSTANT_FLUX"] else max(PREP[1], TC[1])
    earliest = previous_end + GAP
    atom_frequency = np.hypot(atom_detuning_MHz(E_SWAP, offsets=False), 2 * G_AC / TWOPI)
    transmon_frequency_MHz = np.hypot(transmon_frequency(PHI_SWAP) - FC, 2 * G_TC / TWOPI)
    frequencies = [f for f in (atom_frequency, transmon_frequency_MHz) if f > 1e-12]
    # Two slow exchange periods allow an initial atom excitation to develop.
    search_duration = min(1., max(.04, 2 / min(frequencies))) if frequencies else .04
    times = np.unique(np.r_[np.linspace(0., earliest, 401),
                            np.linspace(earliest, earliest + search_duration, 801)])
    prep_h, prep_cops = optical_protocol([(0, PREP)])
    pilot_h = qt.QobjEvo([
        *coupling_terms(electric_field), H_anharm, *transmon_drive_terms(),
        [n, cavity_error], [Nt, delta_t], [Pr0, delta_r0], [Pr1, delta_r1],
        [Pwrong_base, delta_wrong], *dressing_terms(electric_field),
    ]) + prep_h
    pilot_cops = collapse_operators(_DISSIPATION_MODEL, flux, electric_field,
        lambda t: optical_envelope(t, *PREP), lambda t: 0.) + prep_cops
    initial = qt.tensor(e, qt.basis(NC, 0), h0).proj()
    options = {"store_states": False, "atol": 1e-11, "rtol": 1e-9,
               "method": "dop853", "max_step": MAX_STEP, "nsteps": 100000}
    result = stopping.solve(qt.mesolve, pilot_h, initial, times, c_ops=pilot_cops,
                            e_ops=[Pr1], options=options)
    mask = times >= earliest
    search_times, populations = times[mask], np.real(result.expect[0])[mask]
    highest = float(np.max(populations))
    peaks, _ = find_peaks(populations, prominence=max(1e-7, highest * .05), height=highest * .5)
    index = int(peaks[0]) if len(peaks) else int(np.argmax(populations))
    chosen = float(search_times[index])
    return {"mapping_start_us": chosen, "previous_pulse_end_us": float(previous_end),
            "wait_after_previous_pulse_us": chosen - previous_end,
            "pilot_atomic_r1_population": float(populations[index]),
            "search_end_us": float(search_times[-1]),
            "at_search_boundary": index in (0, len(search_times)-1),
            "timing_method": "first substantial excited-input atomic population peak"}

def results_table(ax, headers, rows, widths=None, bbox=(0, 0.20, 1, 0.58), fontsize=11):
    """Render a shared numeric summary without plot axes."""
    ax.set_axis_off()
    table = ax.table(cellText=rows, colLabels=headers, colWidths=widths,
                     cellLoc="center", bbox=bbox)
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d5dc")
        if row == 0:
            cell.set_facecolor("#edf1f5")
            cell.set_text_props(weight="bold")
        elif row % 2:
            cell.set_facecolor("#fafbfc")
    return table


def publish_transfer_report(fig, export_cell, direction, **report):
    """Publish the assistant report and wire the figure's on-demand export."""
    if _ASSISTANT_OUTPUT:
        write_report(_ASSISTANT_OUTPUT, direction, **report)
    if export_cell is None:
        return

    footer = fig.add_subplot(export_cell)
    footer.set_axis_off()
    button_axis = inset_axes(footer, width="15%", height=.22, loc="center left", borderpad=0)
    button_axis.set_in_layout(False)
    button = Button(button_axis, "Export data")
    button.label.set_fontsize(9)
    status = footer.text(.18, .5, "", transform=footer.transAxes,
                         va="center", fontsize=8, wrap=True)
    status.set_in_layout(False)
    export_folder = None

    def export(_event):
        nonlocal export_folder
        root = Path(__file__).resolve().parent.parent
        try:
            if export_folder is None:
                destination = root / "output" / "transfer_exports"
                destination.mkdir(parents=True, exist_ok=True)
                export_folder = mkdtemp(prefix="run-", dir=destination)
            path = write_report(export_folder, direction, **report, announce=False)
        except (OSError, ValueError, TypeError) as exc:
            status.set_text(f"Could not export data: {exc}")
        else:
            status.set_text(f"Saved data to {path.relative_to(root)}")
            print(f"Exported data to {path}", flush=True)
        fig.canvas.draw_idle()

    button.on_clicked(export)
    # Matplotlib requires a live widget reference for its mouse callbacks.
    fig._data_export_button = button


def sampled_cavity_peak(times, photons, start, end):
    """Maximum sampled cavity population before the final mapping pulse."""
    times, photons = np.asarray(times), np.asarray(photons)
    indices = np.flatnonzero((times >= start) & (times <= end))
    if not len(indices):
        return None
    index = indices[np.argmax(photons[indices])]
    if photons[index] <= 1e-8:
        return None
    return {"time_us": float(times[index]), "mean_photons": float(photons[index]),
            "definition": "Maximum sampled mean cavity photon number for the selected input before final mapping."}


def basis_probabilities(mode, roundtrip=False, source="hyperfine", storage=False):
    """Exclusive joint outcomes and coherent fidelity for g/e/+ inputs.

    Columns are probabilities of orthogonal joint basis outputs. The separate
    target-state fidelity also tests coherence for the equal superposition.
    """
    outputs = ([qt.tensor(g, qt.basis(NC, 0), h) for h in (h0, h1)]
               if mode == "write" else
               [qt.tensor(t, qt.basis(NC, 0), h0) for t in (g, e)])
    labels, rows, fidelities = [], [], []
    cases = (True,) if roundtrip else (False,)
    for stored in cases:
        for index, (alpha, beta) in enumerate(((1, 0), (0, 1), (1/np.sqrt(2), 1/np.sqrt(2)))):
            print(f"Calculating {mode} basis input {index}"
                  + (" after write/store" if stored else "") + "…", flush=True)
            if mode == "write":
                _, states = simulate(alpha, beta, include_storage=False)
                label = ("g → h0", "e → h1", "+ → +")[index]
            else:
                if stored:
                    _, write_states = simulate(alpha, beta, include_storage=True)
                    initial = write_states[-1]
                else:
                    initial = stored_retrieval_initial(alpha, beta, source)
                _, states, _, _, _ = evolve_read(initial, source=source)
                label = (("h0 → g", "h1 → e", "+ → +") if source == "hyperfine" else
                         ("r0 → g", "r1 → e", "+ → +"))[index]
                if roundtrip:
                    label = ("g → g", "e → e", "+ → +")[index] + "\nAfter write/store"
            final = states[-1]
            if mode == "write" and storage:
                final = hold_memory(final)
            probs = [float(np.real(qt.expect(qt.ket2dm(k), final))) for k in outputs]
            wrong = float(np.real(qt.expect(Pwrong, final)))
            row = [*probs, wrong, 1-sum(probs)-wrong]
            assert min(row) >= -1e-7 and abs(sum(row)-1) < 1e-7
            logical = ((alpha * h0 + beta * h1).unit() if mode == "write" else
                       (alpha * g + beta * e).unit())
            target = (qt.tensor(g, qt.basis(NC, 0), logical) if mode == "write" else
                      qt.tensor(logical, qt.basis(NC, 0), h0))
            rho = qt.ket2dm(final) if final.isket else final
            fidelity = float(np.real(qt.expect(qt.ket2dm(target), rho)))
            assert -1e-7 <= fidelity <= 1+1e-7
            labels.append(label)
            rows.append(row)
            fidelities.append(fidelity)
            progress.update((index+1)/3, f"{mode.capitalize()} logical input {index+1}/3 complete")
    return labels, np.asarray(rows), np.asarray(fidelities)


def plot_basis_columns(ax, labels, probabilities, title, mode="write", input_label=None):
    """Original 3D input/output columns, with fixed joint-output rows."""
    for i, row in enumerate(probabilities):
        outputs = [row[0], row[1], row[2] + row[3]]
        for j, value in enumerate(outputs):
            ax.bar3d(i-.23, j-.23, 0, .46, .46, max(value, 0),
                     color="#c3ce48" if (i < 2 and j == i) or (i == 2 and j < 2) else "#c89b32",
                     edgecolor="#4b4934", linewidth=.5, shade=True, alpha=.93)
    input_labels = [label.split(" →")[0] for label in labels]
    ax.set_xticks(np.arange(len(labels)), input_labels)
    ax.set_yticks([0, 1, 2], ["g,0,h0", "g,0,h1" if mode == "write" else "e,0,h0", "Other"])
    ax.set(xlabel=input_label or ("Transmon input" if mode == "write" else "Memory input"),
           ylabel="Joint output", zlabel="Probability", zlim=(0, 1), title=title)
    ax.tick_params(labelsize=7, pad=1)
    ax.xaxis.labelpad = 5
    ax.yaxis.labelpad = 6
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)
    ax.zaxis.label.set_size(9)
    ax.set_title(title, fontsize=10, pad=8)
    ax.set_box_aspect((4, 4, 3), zoom=1.12)
    ax.view_init(elev=25, azim=-53)


def plot_wrong_population(ax, cases, xlabel):
    for label, times, states in cases:
        values = np.real(qt.expect(Pwrong, states))
        # A display floor keeps zeros visible on a logarithmic axis.
        ax.semilogy(times, np.maximum(values, 1e-16), label=label)
        print(f"{label}: wrong Rydberg final={values[-1]:.6e}, "
              f"sampled peak={values.max():.6e}", flush=True)
    ax.set(xlabel=xlabel, ylabel="Wrong-Rydberg probability",
           title="Wrong Rydberg (display floor 10⁻¹⁶)")
    ax.legend(fontsize=8)


def prepare_write_timing(work):
    """Set the standard write protocol timing and return its diagnostics."""
    global _WRITE_TIMING_ACTIVE, _WRITE_GATE_TIME
    if _WRITE_TIMING_ACTIVE or _WRITE_GATE_TIME is not None:
        _WRITE_GATE_TIME = None
        configure_write_atom_start(_NOMINAL_AC[0], honor_tc=True)
        _WRITE_TIMING_ACTIVE = False
    write_gate = None
    if _SETTINGS['COUPLING_SWITCH_MODE'] != 'always_on' and (_SETTINGS['CONSTANT_FLUX'] or _SETTINGS['CONSTANT_FIELD']):
        progress.update(work['start'], 'Setting destination coupling time')
        write_gate = selected_coupling_switch('write')
        _WRITE_GATE_TIME = write_gate['time_us']
        configure_write_atom_start(_NOMINAL_AC[0], honor_tc=True)
        print(f"Idealized atom-cavity coupling switch ({write_gate['mode']}): {_WRITE_GATE_TIME*1000:.2f} ns", flush=True)
    timing_search = None
    if _SETTINGS["CONSTANT_FIELD"] and _FIXED_WRITE_WAIT_NS is None:
        with progress.scope(work["start"], work["selected"]*.8, "Searching write timing"):
            timing_search = optimize_constant_field_write()
        configure_write_atom_start(timing_search['atom_start_us'], mapping_start=timing_search['mapping_start_us'])
        _WRITE_TIMING_ACTIVE = True
    elif _SETTINGS["CONSTANT_FLUX"] and _FIXED_WRITE_WAIT_NS is None:
        with progress.scope(work["start"], work["selected"]*.8, "Searching write timing"):
            timing_search = (optimize_constant_field_write(atom_start=max(_WRITE_GATE_TIME, PREP[1]+GAP))
                             if _WRITE_GATE_TIME is not None else optimize_constant_flux_write())
        configure_write_atom_start(timing_search["atom_start_us"], mapping_start=timing_search.get("mapping_start_us"))
        _WRITE_TIMING_ACTIVE = True
    if timing_search:
        print(f"Best sampled write time: {timing_search['write_time_us']*1000:.2f} ns; six-state mean fidelity: {timing_search['mean_six_state_joint_fidelity']:.6f}", flush=True)

    return write_gate, timing_search


def main(check=False, save=False):
    work = progress.transfer_stages(_SETTINGS)
    progress.update(work["start"], "Calculating write dynamics")
    write_gate, timing_search = prepare_write_timing(work)

    # Nonzero input phase checks coherent transfer.
    theta = np.deg2rad(parameter("INPUT_THETA", 90.0))
    phi = np.deg2rad(parameter("INPUT_PHI", 60.0))
    alpha = np.cos(theta / 2)
    beta = np.exp(1j * phi) * np.sin(theta / 2)
    target = (alpha * h0 + beta * h1).unit()
    ts, states = simulate(alpha, beta, noisy=True, include_storage=False)
    atomic_states = [rho.ptrace(2) for rho in states]
    transfer_target = (alpha * g + beta * e).unit()
    fidelity = np.real(qt.expect(atomic_storage_effect(transfer_target), states))
    coherence = np.array([2 * abs(rho[0, 1]) for rho in atomic_states])
    pops = np.array([
        np.real(qt.expect(op, states))
        for op in (Pe, n, Ph0, Ph1, Pr0, Pr1, Plost, Pwrong)
    ])

    mapping_index = np.argmin(abs(ts - MAP[1]))
    if _SETTINGS['CONSTANT_FLUX']:
        print(f"Constant entered flux (Phi/Phi0): {PHI_SWAP:.6f}; no flux parking")
    else:
        print(f"Flux park/swap (Phi/Phi0): {PHI_PARK:.6f}, {PHI_SWAP:.6f}")
    if _SETTINGS['CONSTANT_FIELD']:
        print(f"Constant entered field: {E_SWAP:.6f} V/cm; no field parking")
    else:
        print(f"Field park/swap (V/cm): {applied_field(0):.6f}, {E_SWAP:.6f}")
    prep_index = np.argmin(abs(ts - PREP[1]))
    print(f"Wrong-state population after preparation: {pops[7, prep_index]:.6e}")
    print(f"Peak wrong-state population (sampled): {pops[7].max():.6e}")
    print(f"Final wrong-state population: {pops[7, -1]:.6e}")
    print(f"Model dimensions: transmon={NT}, cavity={NC}, atom={NA}")
    multilevel_dynamics = multilevel_summary(states)
    print(f"Leakage diagnostics: {multilevel_dynamics}")
    print(f"Mapping joint transfer fidelity: {fidelity[mapping_index]:.6f}")
    print(f"Final joint transfer fidelity: {fidelity[-1]:.6f}")
    print(f"Final 2|rho_h0,h1|: {coherence[-1]:.6f}")

    # Structural checks: trace, Hermiticity, and population bounds.
    assert max(abs(rho.tr() - 1) for rho in states) < 1e-6
    assert (states[-1] - states[-1].dag()).norm() < 1e-6
    print(f"Minimum final eigenvalue: {states[-1].eigenenergies().min():.3e}")
    assert states[-1].eigenenergies().min() > -1e-6
    assert np.all((fidelity > -1e-6) & (fidelity < 1 + 1e-6))
    if check:
        # Check the uncorrected output for a distinct |+i> input.
        _, test_states = simulate(1, 1j, noisy=False, include_storage=False)
        test_target = (h0 + 1j * h1).unit()
        test_f = float(np.real(qt.expect(test_target.proj(), test_states[-1].ptrace(2))))
        print(f"Ideal |+i> overlap without phase correction: {test_f:.6f}")
        print("Physical-state checks passed.")
        return

    progress.update(work["selected"], "Calculating storage")
    held_state = hold_memory(states[-1])
    held_fidelity = float(np.real(qt.expect(atomic_storage_effect(transfer_target), held_state)))
    with progress.scope(work["storage"], work["basis"], "Write logical inputs"):
        labels, probabilities, input_fidelities = basis_probabilities("write", storage=True)
    cavity_one = cavity_one_population(states)
    with progress.scope(work["basis"], .95, "Write tolerance scenarios"):
        bands = tolerance_bands.compute(sys.modules[__name__], _SETTINGS, "write", alpha, beta,
                                        ts, pops, fidelity, held_fidelity,
                                        nominal_state=held_state, nominal_basis=input_fidelities,
                                        nominal_cavity_one=cavity_one)
    progress.update(.95, "Building write figure")
    summary_row = 2
    fig = plt.figure(figsize=(12, 10), layout="constrained")
    grid = fig.add_gridspec(4, 2, height_ratios=(1, 1, 1, .13))
    control_axis = fig.add_subplot(grid[0, 0])
    field_axis = control_axis.twinx()
    detuning_axis = fig.add_subplot(grid[0, 1])
    population_axis = fig.add_subplot(grid[1, :])
    performance_axis = fig.add_subplot(grid[summary_row, 0])
    basis_axis = fig.add_subplot(grid[summary_row, 1], projection="3d")
    x = np.linspace(0, MAP[1], 2501)
    if OMEGA_EF:
        x = np.union1d(x, np.linspace(*PREP, 65))
    flux_line, = control_axis.plot(x, [flux(t) for t in x],
                                   color="tab:blue", label="Flux (left axis)")
    field_line, = field_axis.plot(x, [applied_field(t) for t in x],
                                     color="tab:orange", linestyle="--",
                                     label="Field (right axis)")
    control_axis.set_ylabel("Flux / flux quantum", color="tab:blue")
    field_axis.set_ylabel("Electric field (V/cm)", color="tab:orange")
    control_axis.tick_params(axis="y", colors="tab:blue")
    field_axis.tick_params(axis="y", colors="tab:orange")
    control_axis.spines["left"].set_color("tab:blue")
    field_axis.spines["right"].set_color("tab:orange")
    control_axis.set_title("Flux and electric-field control")
    field_axis.legend(handles=[flux_line, field_line], loc="upper center",
                        bbox_to_anchor=(0.5, 0.88), ncol=2, fontsize=8,
                        framealpha=1)
    detuning_axis.plot(x, [delta_t(t) / TWOPI for t in x],
                       color="tab:blue", label="Transmon")
    detuning_axis.plot(
        x, [(delta_r1(t) - delta_r0(t)) / TWOPI for t in x],
        color="tab:orange", linestyle="--", label="Atom"
    )
    detuning_axis.axhline(0, color="gray", linewidth=.7, alpha=.5)
    detuning_axis.set(title="Detuning from cavity", ylabel="Detuning (MHz)")
    detuning_axis.legend(fontsize=8)
    transfer = ts <= MAP[1]
    plotted_populations = (pops[0], cavity_one, *pops[2:])
    for line, label in zip(plotted_populations, ("Transmon e |1>", CAVITY_ONE_LABEL, "h0", "h1",
                                                "r0", "r1", "Loss", "Unwanted Rydberg total")):
        population_axis.plot(ts[transfer], line[transfer], label=label)
    population_axis.set(ylabel="Population", title="Write transfer dynamics")
    plot_resolved_populations(population_axis, ts, states, transfer, field=electric_field)
    held_coherence = 2 * abs(held_state.ptrace(2)[0, 1])
    held_pops = np.real([qt.expect(op, held_state)
                         for op in (Pe, n, Ph0, Ph1, Pr0, Pr1, Plost, Pwrong)])
    print(f"Joint fidelity AFTER {STORAGE:g} us storage: {held_fidelity:.6f}")
    performance_axis.set_axis_off()
    performance_axis.set_title("Write + storage summary")
    summary_rows = [
        ["Total write time (preparation through mapping)", f"{MAP[1] * 1000:.2f} ns"],
        ["Storage hold after writing", f"{STORAGE:g} µs"],
        ["Total write + storage duration", f"{MAP[1] + STORAGE:.6g} µs"],
        ["Transmon–cavity rounded pulse", f"{(TC[1] - TC[0]) * 1000:.2f} ns"],
        ["Cavity–atom rounded pulse", f"{(AC[1] - AC[0]) * 1000:.2f} ns"],
        ["Joint fidelity: g → h0", f"{input_fidelities[0]:.2%}"],
        ["Joint fidelity: e → h1", f"{input_fidelities[1]:.2%}"],
        ["Joint fidelity: + → +", f"{input_fidelities[2]:.2%}"],
        ["Selected input: fidelity before storage", f"{fidelity[-1]:.2%}"],
        ["Selected input: fidelity after storage", f"{held_fidelity:.2%}"],
        ["Selected input: atomic coherence 2|ρ(h0,h1)|", f"{held_coherence:.6f}"],
        ["Selected input: residual transmon e |1>", f"{held_pops[0]:.3e}"],
        ["Selected input: residual mean cavity photons", f"{held_pops[1]:.3e}"],
        ["Selected input: residual r0 + r1 population", f"{held_pops[4] + held_pops[5]:.3e}"],
        ["Selected input: atomic loss population", f"{held_pops[6]:.3e}"],
        ["Selected input: wrong-Rydberg population", f"{held_pops[7]:.3e}"],
    ]
    if (timing_search or _FIXED_WRITE_WAIT_NS is not None) and _SETTINGS["CONSTANT_FLUX"]:
        summary_rows[3] = ["Constant transmon flux (Φ/Φ₀)", f"{PHI_SWAP:.6g}"]
    if _FIXED_WRITE_WAIT_NS is not None:
        control = "electric-field" if _SETTINGS["CONSTANT_FLUX"] else "flux"
        wait_row = [f"Wait from {control} pulse end to optical mapping", f"{_FIXED_WRITE_WAIT_NS:.2f} ns"]
        if _SETTINGS["CONSTANT_FLUX"]:
            summary_rows.insert(5, wait_row)
        else:
            summary_rows[4] = wait_row
    elif timing_search and _SETTINGS["CONSTANT_FIELD"]:
        summary_rows[4] = ["Constant electric field (V/cm)", f"{E_SWAP:.6g}"]
    summary_rows = tolerance_bands.table_rows(summary_rows, bands, "write")
    if NC > 2:
        peak = multilevel_dynamics["cavity_multiphoton_population"]["peak_sampled"]
        summary_rows.append(["Selected input: peak sampled cavity P(n ≥ 2)",
                             f"{peak:.3e}", *(["—"] if bands else [])])
    if write_gate:
        suffix = ["—"] if bands else []
        rows = [[f"Idealized atom coupling switch ({write_gate['mode']})", f"{write_gate['time_us']*1000:.2f} ns", *suffix]]
        if write_gate['mean_photons'] is not None:
            rows.append(["Reference cavity photons at switch", f"{write_gate['mean_photons']:.3f}", *suffix])
        summary_rows[1:1] = rows
    cavity_peak = (sampled_cavity_peak(ts, pops[1], PREP[1], MAP[0])
                   if _SETTINGS["CONSTANT_FLUX"] or _SETTINGS["CONSTANT_FIELD"] else None)
    if cavity_peak:
        suffix = ["—"] if bands else []
        summary_rows[1:1] = [["Selected input: cavity photon peak", f"{cavity_peak['time_us']*1000:.2f} ns; n̄={cavity_peak['mean_photons']:.3f}", *suffix]]
    if timing_search:
        suffix = ["—"] if bands else []
        try:
            reference_flux = f"{resonant_flux(_SETTINGS):.6g} Φ/Φ₀"
        except ValueError:
            reference_flux = "outside tuning range"
        timing_rows = [
            ["Write end after mapping", f"{timing_search['write_time_us'] * 1000:.2f} ns", *suffix],
        ]
        if _SETTINGS["CONSTANT_FIELD"]:
            timing_rows[0:0] = [
                ["Best sampled mapping start", f"{timing_search['mapping_start_us'] * 1000:.2f} ns", *suffix],
            ]
        else:
            timing_rows.insert(0, ["Atom pulse start" if _WRITE_GATE_TIME is not None else "Best sampled atom pulse start", f"{timing_search['atom_start_us'] * 1000:.2f} ns", *suffix])
            if "mapping_start_us" in timing_search:
                timing_rows.insert(1, ["Best sampled mapping start", f"{timing_search['mapping_start_us'] * 1000:.2f} ns", *suffix])
        timing_rows += [["Six-state mean joint fidelity before storage", f"{timing_search['mean_six_state_joint_fidelity']:.2%}", *suffix],
                        ["Search start / end (ns)", f"{timing_search['search_start_us']*1000:.2f} / {timing_search['search_end_us']*1000:.2f}", *suffix],
                        ["Samples / boundary result", f"{timing_search['samples']} / {'yes' if timing_search['at_search_boundary'] else 'no'}", *suffix]]
        if _SETTINGS["CONSTANT_FLUX"]:
            timing_rows += [["Fixed transmon–cavity detuning", f"{transmon_frequency(PHI_SWAP) - FC:+.2f} MHz", *suffix],
                            ["Bare cavity resonance flux (reference)", reference_flux, *suffix]]
        if _SETTINGS["CONSTANT_FIELD"]:
            timing_rows.append(["Fixed atom–cavity detuning", f"{atom_detuning_MHz(E_SWAP, offsets=False):+.2f} MHz", *suffix])
        summary_rows[1:1] = timing_rows
    if bands:
        tolerance_bands.draw(bands, control_axis, detuning_axis, population_axis)
    population_legend(population_axis)
    table = results_table(performance_axis,
                          ["Metric", "Nominal", "With tolerances"] if bands else ["Metric", "Nominal"],
                          summary_rows, widths=[.58, .16, .26] if bands else [.76, .24],
                          bbox=(0, 0.04, 1, 0.94), fontsize=7.5)
    for row in range(1, len(summary_rows) + 1):
        table[row, 0].set_text_props(ha="left")
    if save:
        # Retain the optional time-resolved CSV even though the figure now
        # displays final performance rather than final-target overlap traces.
        data = transfer_fidelity_data("write")
        csv_output = Path(__file__).with_name("hybrid_transfer_write_fidelity.csv")
        np.savetxt(csv_output, data, delimiter=",", comments="",
                   header="transfer_time_us,ground_joint_fidelity,excited_joint_fidelity,plus_joint_fidelity")
        print(f"Saved {csv_output}", flush=True)
    plot_basis_columns(basis_axis, labels, probabilities, "Write outputs after storage" + (" (nominal)" if bands else ""))
    basis_axis.set_box_aspect((4, 4, 3), zoom=.98)
    basis_axis.xaxis.labelpad = -5
    fig.supxlabel(f"Selected input: θ={np.rad2deg(theta):g}°, φ={np.rad2deg(phi):g}°.\n"
                  f"Initial transmon populations: g = {100 * np.cos(theta / 2)**2:.2f}%, "
                  f"e = {100 * np.sin(theta / 2)**2:.2f}%.",
                  fontsize=9)
    for ax in (control_axis, detuning_axis, population_axis):
        ax.set_xlabel("Time (us)")
        intervals = (PREP,) + (() if _SETTINGS["CONSTANT_FLUX"] else (TC,)) + (() if _SETTINGS["CONSTANT_FIELD"] else (AC,)) + (MAP,)
        for start, end in intervals:
            if start <= MAP[1]:
                ax.axvline(start, color="gray", alpha=0.15)
            if end <= MAP[1]:
                ax.axvline(end, color="gray", alpha=0.15)
        if timing_search:
            if "mapping_start_us" in timing_search:
                ax.axvline(timing_search["mapping_start_us"], color="teal", linestyle="--", alpha=.8)
        if cavity_peak:
            ax.axvline(cavity_peak["time_us"], color="black", linestyle=":", linewidth=1.5)
        if write_gate:
            ax.axvline(write_gate['time_us'], color="red", linestyle="-.", linewidth=1.3)
        ax.set_xlim(0, MAP[1] * (1.025 if timing_search else 1))
    title_detail = (["black: selected-input cavity peak"] if cavity_peak else [])
    if timing_search and "mapping_start_us" in timing_search:
        title_detail.append("teal: mapping start")
    if write_gate:
        title_detail.append("red: idealized atom coupling switch")
    fig.suptitle("Transmon to atom" + (" — sampled timing search" if timing_search else "")
                 + ("\n" + "; ".join(title_detail) if title_detail else "")
                 + (" — shaded sampled tolerance ranges" if bands else ""))
    fig.canvas.manager.set_window_title("Transmon to atom")
    names = ("transmon_e", "cavity_mean_photons", "atom_h0", "atom_h1",
             "atom_r0", "atom_r1", "atom_loss", "atom_wrong_rydberg")
    publish_transfer_report(fig, grid[3, :], "write", settings=_SETTINGS,
        metadata={"noise_enabled": True, "input_theta_degrees": float(np.rad2deg(theta)),
                  "input_phi_degrees": float(np.rad2deg(phi)), "phase_correction_applied": False,
                  "stages_us": dict(preparation=PREP, transmon_cavity=TC, atom_cavity=AC, mapping=MAP),
                  "pulse_delay_ns": 1000*(sum(AC)-sum(TC))/2,
                  "storage_duration_us": STORAGE,
                  "time_origin": "Beginning of writing; dynamics end before the storage hold.",
                  "units": "time us; detuning MHz; flux Phi/Phi0; electric field V/cm; populations/fidelity/coherence dimensionless",
                  "fidelity_definition": "Unconditional joint target overlap; no phase correction; no postselection.",
                  "basis_evaluation": "After writing AND storage; inputs are original transmon g/e/+"},
        summary={"tolerance_ranges": bands["summary"] if bands else None,
                 "constant_flux_timing_search": timing_search,
                 "constant_control_timing_search": timing_search,
                 "selected_input_cavity_peak": cavity_peak,
                 "idealized_coupling_switch": write_gate,
                 "displayed_metrics": summary_rows, "selected_fidelity_before_storage": float(fidelity[-1]),
                 "selected_fidelity_after_storage": held_fidelity,
                 "selected_coherence_after_storage": float(held_coherence),
                 "multilevel_dynamics": multilevel_dynamics,
                 "multilevel_after_storage": multilevel_summary(held_state),
                 "populations_after_storage": dict(zip(names, held_pops))},
        traces={**tolerance_bands.report_traces(bands),
                "selected_input_dynamics": trace(ts, joint_fidelity=fidelity,
                    atomic_coherence_2abs_rho_h0_h1=coherence, **multilevel_metrics(states), **dict(zip(names, pops))),
                "controls": trace(x, flux_Phi_over_Phi0=[flux(t) for t in x],
                    electric_field_V_per_cm=[applied_field(t) for t in x],
                    transmon_ef_rabi_MHz=transmon_drive_envelope(x),
                    atom_coupling_enabled=[float(_WRITE_GATE_TIME is None or t >= _WRITE_GATE_TIME) for t in x],
                    transmon_detuning_MHz=[delta_t(t)/TWOPI for t in x],
                    atom_detuning_MHz=[(delta_r1(t)-delta_r0(t))/TWOPI for t in x])},
        basis={"input_labels": labels, "joint_output_labels": ["g,0,h0", "g,0,h1", "wrong_rydberg", "remaining_other"],
               "probabilities": probabilities, "joint_fidelities": input_fidelities})
    output = Path(__file__).with_name("hybrid_controls.png")
    if save:
        fig.savefig(output, dpi=170)
        print(f"Plot saved to {output}")


def isolated_preparation(duration, dipole_ratio=REL_WRONG_DIPOLE,
                         split_mhz=F_WRONG_SPLIT, resolution=1):
    """Closed three-level optical test: |h0>, |r0>, |wrong>.
    Zero field, no cavity or decay, to isolate off-resonant excitation.
    Equal-area sin^2 pi pulses, identical shape to full preparation.
    """
    if _OPTICAL_SPEC:
        raise ValueError("The isolated three-level pulse scan assumes OPTICAL_SCHEME={}; use --write-only or --retrieve for the physical optical model.")
    b, r, w = [qt.basis(3, j) for j in range(3)]
    B = r * b.dag() + dipole_ratio * w * b.dag()
    def drive(t):
        return np.pi / duration * np.sin(np.pi * t / duration)**2
    h = [TWOPI * split_mhz * w * w.dag(), [B + B.dag(), drive]]
    # Resolve the optical detuning and the pulse envelope independently.
    step = min(duration / 100, 1 / (30 * max(abs(split_mhz), 1))) / resolution
    result = stopping.solve(qt.sesolve,
        h, b, np.linspace(0, duration, 301),
        e_ops=[b * b.dag(), r * r.dag(), w * w.dag()],
        options={"method": "dop853", "atol": 1e-12, "rtol": 1e-10,
                 "max_step": step, "nsteps": 100000},
    )
    return np.array(result.expect)


def plot_preparation_probabilities(ax):
    """Final populations versus duration of an isolated, equal-area π pulse.

    Vary the peak drive with duration to keep the pulse area fixed, matching
    isolated_preparation; this is a pulse scan, not a time-evolution trace.
    """
    durations = np.linspace(0.00002, 0.003, 81)  # 0.02–3 ns; no zero-duration pulse
    populations = np.asarray([isolated_preparation(t)[:, -1] for t in durations])
    assert np.all(populations >= -1e-8)
    assert np.allclose(populations.sum(axis=1), 1, atol=1e-8)
    ax.plot(durations * 1000, populations[:, 1], color="blue",
            label="Desired Rydberg (r0)")
    ax.plot(durations * 1000, populations[:, 2], color="blue", linestyle="--",
            label="Wrong Rydberg")
    marked = isolated_preparation(0.001)[:, -1]
    ax.plot([1, 1], marked[[1, 2]], linestyle="none", marker="o",
            markerfacecolor="none", markeredgecolor="red", markersize=5)
    ax.set(xlabel="Preparation pulse duration (ns)", ylabel="Final probability",
           xlim=(0, 3), ylim=(-.02, 1.02), title="Rydberg preparation: pulse-duration scan")
    ax.tick_params(direction="in", top=True, right=True)
    ax.legend(loc="center right", fontsize=8)
    ax.text(.97, .24, f"Splitting: {F_WRONG_SPLIT / 1000:g} GHz\n"
            "Isolated equal-area π pulses", transform=ax.transAxes,
            ha="right", fontsize=8)


def leakage_scan(save=False):
    durations = np.geomspace(0.0002, T_OPT, 35)  # us: 0.2 to 100 ns
    rows = []
    for duration in durations:
        populations = isolated_preparation(duration)
        rows.append([duration * 1000, *populations[:, -1],
                     populations[2].max()])
    rows = np.asarray(rows)

    # Tests isolate this new mechanism from the rest of the protocol.
    no_wrong = isolated_preparation(0.001, dipole_ratio=0)
    assert abs(no_wrong[1, -1] - 1) < 1e-7
    assert no_wrong[2].max() < 1e-12
    short = isolated_preparation(0.001)
    refined = isolated_preparation(0.001, resolution=2)
    assert short[2].min() > -1e-9  # Leakage may vanish for a valid parameter choice.
    assert abs(short[2, -1] - refined[2, -1]) < 1e-7
    assert np.max(abs(short.sum(axis=0) - 1)) < 1e-8

    print("Leakage checks passed: zero-coupling limit, nonzero short-pulse "
          "excitation, normalization, and step refinement.")
    print(f"1 ns pulse: target={short[1,-1]:.6f}, "
          f"wrong at end={short[2,-1]:.6e}, peak wrong={short[2].max():.6f}")
    print(f"{T_OPT*1000:.1f} ns pulse: target={rows[-1,2]:.8f}, "
          f"wrong at end={rows[-1,3]:.6e}")

    output = Path(__file__).with_name("rydberg_leakage_scan")
    if save:
        np.savetxt(output.with_suffix(".csv"), rows, delimiter=",",
                   header="duration_ns,ground_final,target_final,wrong_final,wrong_peak",
                   comments="")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].semilogx(rows[:,0], rows[:,2], label="Desired Rydberg (final)")
    axes[0].semilogx(rows[:,0], rows[:,1], label="Ground state (final)")
    axes[0].semilogx(rows[:,0], rows[:,3], label="Wrong Rydberg (final)")
    axes[0].set(xlabel="Pulse duration (ns)", ylabel="Population",
                title="Equal-area smooth preparation pulses", ylim=(0, 1.03))
    axes[0].legend(fontsize=8)
    axes[1].loglog(rows[:,0], np.maximum(rows[:,3], 1e-18),
                   label="Wrong Rydberg at pulse end")
    axes[1].loglog(rows[:,0], np.maximum(rows[:,4], 1e-18),
                   label="Peak wrong Rydberg")
    axes[1].set(xlabel="Pulse duration (ns)", ylabel="Population",
                title="Off-resonant excitation (log scale)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Illustrative 1320 MHz neighbor; relative dipole amplitude = 1")
    fig.tight_layout()
    if save:
        fig.savefig(output.with_suffix(".png"), dpi=170)
        print(f"Leakage scan saved to {output.with_suffix('.png')}")



def retrieval_model(source="hyperfine", cleanup_start=None, tc_start=None):
    """Build the readout controls. Source can be hyperfine or rydberg.
    Couplings and loss channels remain the same as during writing.
    """
    if source not in ("hyperfine", "rydberg"):
        raise ValueError("source must be hyperfine or rydberg")
    unmap0 = (0.0, T_OPT) if source == "hyperfine" else None
    unmap1 = (0.0, T_OPT_1) if source == "hyperfine" else None
    unmap = (0.0, max(T_OPT, T_OPT_1)) if unmap0 else None
    start = unmap[1] + GAP if unmap else 0.0
    tc, ac = pulse_intervals(_SETTINGS, start, TC_DURATION, AC_DURATION, "read")
    if _SETTINGS["CONSTANT_FIELD"]:
        tc, ac, _ = constant_field_intervals(_SETTINGS, start, TC_DURATION, "read")
        if tc_start is None:
            tc_start = _READ_TC_START
        if tc_start is not None and not _SETTINGS["CONSTANT_FLUX"]:
            tc = (float(tc_start), float(tc_start)+TC_DURATION)
    fixed = fixed_constant_flux_intervals(_SETTINGS, unmap[1] if unmap else 0., AC_DURATION, "read")
    if fixed is not None:
        tc, ac, fixed_cleanup_start = fixed
        if cleanup_start is None:
            cleanup_start = fixed_cleanup_start
    exchange_end = max(tc[1], ac[1])
    if cleanup_start is None and (_SETTINGS["CONSTANT_FLUX"] or _SETTINGS["CONSTANT_FIELD"]):
        cleanup_start = _READ_CLEANUP_START
    cleanup_start = exchange_end + GAP if cleanup_start is None else cleanup_start
    cleanup = (cleanup_start, cleanup_start + T_OPT)

    def flux_read(t):
        return PHI_PARK + (PHI_SWAP - PHI_PARK) * shaped_window(t, *tc, 'flux') + TOLERANCE_OFFSETS["FLUX"]

    def applied_field_read(t):
        return E_PARK + (E_SWAP - E_PARK) * shaped_window(t, *ac, 'voltage')

    def field_read(t):
        return applied_field_read(t) + TOLERANCE_OFFSETS["EFIELD"]

    def dt_read(t):
        return TWOPI * (transmon_frequency(flux_read(t)) + TOLERANCE_OFFSETS["FT"] - FC)

    def d0_read(t):
        return TWOPI * atomic_energy_MHz("r0", field_read(t))

    def d1_read(t):
        return TWOPI * atomic_energy_MHz("r1", field_read(t))

    def dw_read(t):
        return TWOPI * atomic_energy_MHz("wrong", field_read(t))

    h_read = qt.QobjEvo([
        *transfer_couplings('read', _READ_GATE_TIME), H_anharm,
        [n, cavity_error],
        [Nt, dt_read], [Pr0, d0_read], [Pr1, d1_read], [Pwrong_base, dw_read],
        *dressing_terms(field_read, read_microwave_offset()),
    ]) + optical_protocol([(0, cleanup)] + ([(0, unmap0), (1, unmap1)] if unmap else []))[0]
    stages = []
    if unmap:
        stages.append(("Memory to Rydberg", unmap))
    stages.extend(sorted([("Atom to cavity", ac), ("Cavity to transmon", tc)],
                         key=lambda stage: stage[1][0]))
    stages.append(("Return atom to h0", cleanup))
    points = [np.linspace(0, cleanup[1], 1801)]
    if _READ_GATE_TIME is not None and 0 <= _READ_GATE_TIME <= cleanup[1]:
        points.append(np.asarray([_READ_GATE_TIME]))
    points.extend(np.asarray(interval) for _, interval in stages)
    if unmap:
        points.extend((np.asarray(unmap0), np.asarray(unmap1)))
    points.append(np.asarray([sum(tc) / 2, sum(ac) / 2]))
    points = np.unique(np.concatenate(points))
    # Constant-flux timing searches can finish before the nominal TC interval.
    points = points[points <= cleanup[1]]
    return h_read, points, stages, flux_read, applied_field_read


def read_c_ops(source="hyperfine", cleanup_start=None, tc_start=None):
    _, _, stages, flux_read, applied_field_read = retrieval_model(source, cleanup_start, tc_start)
    intervals = dict(stages)
    def optical0(t):
        return ((optical_envelope(t, 0., T_OPT) if "Memory to Rydberg" in intervals else 0.)
                + optical_envelope(t, *intervals["Return atom to h0"]))
    def optical1(t):
        return (optical_envelope(t, 0., T_OPT_1, arm=1)
                if "Memory to Rydberg" in intervals else 0.0)
    return protocol_c_ops(flux_read,
        lambda t: applied_field_read(t) + TOLERANCE_OFFSETS["EFIELD"],
        optical0, optical1,
        ())


def cavity_gate_time(direction, source="hyperfine"):
    """Find a cavity photon peak with the destination coupling disconnected.

    This is a reference trajectory for the fully excited input.  The resulting
    time is fixed for all logical inputs, so subsequent evolution stays linear.
    """
    global _READ_GATE_TIME
    from scipy.signal import find_peaks
    if direction == 'write':
        rate = np.hypot(transmon_frequency(PHI_SWAP)-FC, 2*G_TC/TWOPI)
        first = PREP[1]
        end = (first if _SETTINGS['CONSTANT_FLUX'] else max(first, TC[1])) + max(.04, 2/max(rate, 1.))
        prep_h, prep_ops = optical_protocol([(0, PREP)])
        h = qt.QobjEvo([*transfer_couplings('write', float('inf')), H_anharm, *transmon_drive_terms(),
            [n,cavity_error], [Nt,delta_t], [Pr0,delta_r0], [Pr1,delta_r1],
            [Pwrong_base,delta_wrong], *dressing_terms(electric_field)]) + prep_h
        cops = collapse_operators(_DISSIPATION_MODEL, flux, electric_field,
                lambda t: optical_envelope(t,*PREP), lambda t: 0.) + prep_ops
        initial = qt.tensor(e, qt.basis(NC,0), h0).proj()
    elif direction == 'read':
        rate = np.hypot(atom_detuning_MHz(E_SWAP,offsets=False), 2*G_AC/TWOPI)
        first = max(T_OPT,T_OPT_1) if source == 'hyperfine' else 0.
        _, _, stages, _, _ = retrieval_model(source)
        ac_end = dict(stages)['Atom to cavity'][1]
        end = (first if _SETTINGS['CONSTANT_FIELD'] else max(first,ac_end)) + max(.04,2/max(rate,1.))
        previous = _READ_GATE_TIME
        try:
            _READ_GATE_TIME = float('inf')
            h = retrieval_model(source, cleanup_start=end+1.)[0]
            cops = read_c_ops(source, cleanup_start=end+1.)
        finally:
            _READ_GATE_TIME = previous
        initial = stored_retrieval_initial(0,1,source)
        initial = initial.proj() if initial.isket else initial
    else:
        raise ValueError('Invalid transfer direction')
    end = min(end,first+1.)
    times = np.unique(np.r_[np.linspace(0,first,301),np.linspace(first,end,1201)])
    result = stopping.solve(qt.mesolve,h,initial,times,c_ops=cops,e_ops=[n],
        options=dict(store_states=False,atol=1e-11,rtol=1e-9,method='dop853',max_step=MAX_STEP,nsteps=100000))
    vals = np.real(result.expect[0]); eligible = times >= first
    sample_times, sample_vals = times[eligible], vals[eligible]
    maximum = float(np.max(sample_vals))
    if maximum < 1e-8:
        raise ValueError('The cavity does not become populated in the coupling-switch search window.')
    peaks, _ = find_peaks(sample_vals, height=maximum*.5, prominence=maximum*.02)
    index = int(peaks[0]) if len(peaks) else int(np.argmax(sample_vals))
    return {"time_us": float(sample_times[index]), "mean_photons": float(sample_vals[index]),
            "reference_input": "fully excited source", "destination_coupling": direction,
            "model": "ideal instantaneous switch; reference trajectory holds destination coupling off"}


def selected_coupling_switch(direction, source="hyperfine"):
    """Resolve the user-selected always-on or manual switch."""
    if direction not in ('write', 'read'):
        raise ValueError('Invalid transfer direction')
    if not (_SETTINGS['CONSTANT_FLUX'] or _SETTINGS['CONSTANT_FIELD']):
        return None
    mode = _SETTINGS['COUPLING_SWITCH_MODE']
    if mode == 'always_on':
        return None
    key = 'WRITE_COUPLING_START_NS' if direction == 'write' else 'READ_COUPLING_START_NS'
    return {"time_us": float(_SETTINGS[key]/1000), "mean_photons": None,
            "reference_input": None, "destination_coupling": direction,
            "mode": "manual", "model": "ideal instantaneous switch at user-specified time"}


def evolve_read(initial, noisy=True, source="hyperfine", step=MAX_STEP):
    h_read, ts, stages, flux_read, applied_field_read = retrieval_model(source)
    options = {"store_states": True, "atol": 1e-11, "rtol": 1e-9,
               "method": "dop853", "max_step": step, "nsteps": 100000}
    if not noisy and initial.isket:
        result = stopping.solve(qt.sesolve, h_read, initial, ts, options=options)
    else:
        rho = qt.ket2dm(initial) if initial.isket else initial
        result = stopping.solve(qt.mesolve, h_read, rho, ts, c_ops=read_c_ops(source) if noisy else [],
                            options=options)
    return ts, result.states, stages, flux_read, applied_field_read


def retrieval_initial(alpha, beta, source="hyperfine"):
    """Atomic memory input. With dressing on, a Rydberg input uses the dressed
    states at the storage field and the storage start (write clock MAP[1])."""
    if source == "hyperfine":
        pair = (h0, h1)
    elif DRESSED or DIRECT_DRESSED:
        pair = dressed_rydberg_kets(electric_field(MAP[1]), MAP[1])
    else:
        pair = (r0, r1)
    atom = (alpha * pair[0] + beta * pair[1]).unit()
    return qt.tensor(g, qt.basis(NC, 0), atom)


def storage_solver(noisy=True):
    """Storage after mapping. All drives vanish after MAP, so the Hamiltonian is
    constant, except that direct microwave dressing keeps oscillating at
    f_mw - FC: then propagate it exactly over whole periods."""
    collapse = parked_c_ops() if noisy else []
    if DIRECT_DRESSED and _DIRECT_MW_DETUNING != 0:
        amplitude = np.pi * _SETTINGS["DRESS_RABI_MHZ"]
        drive = A(r1, r0)
        frozen = direct_dressing_coefficient(MAP[1]) * drive
        static = H(MAP[1]) - frozen - frozen.dag()
        # Excitation number (transmon + cavity + r1) is conserved by the parked
        # Hamiltonian and raised by the drive: in its rotating frame storage is
        # constant again. Fall back to the slow dense Magnus map otherwise.
        number = Nt + n + A(r1, r1)
        try:
            return RotatingFrameSolver(H(MAP[1]), static, drive, number,
                                       _DIRECT_MW_DETUNING, collapse)
        except ValueError as error:
            print(f"Storage: rotating frame unavailable ({error}); "
                  "using the periodic Magnus solver (slow).", flush=True)
        return PeriodicSolver(static, drive, amplitude, _DIRECT_MW_DETUNING, collapse, MAP[1])
    return ParkedSolver(H(MAP[1]), collapse)


@lru_cache(maxsize=1)
def parked_storage_solver():
    """Reuse the storage Lindblad propagation for independent inputs."""
    return storage_solver(noisy=True)


@lru_cache(maxsize=1)
def _noiseless_periodic_storage():
    return storage_solver(noisy=False)


def hold_memory(initial, noisy=True):
    """Evolve the complete joint state at park for STORAGE, without resetting it."""
    if STORAGE == 0:
        return initial
    if not noisy and DIRECT_DRESSED and _DIRECT_MW_DETUNING != 0:
        rho = initial.proj() if initial.isket else initial
        return _noiseless_periodic_storage().run(rho, [STORAGE]).states[-1]
    if not noisy:
        unitary = (-1j * H(MAP[1]) * STORAGE).expm()
        return unitary * initial if initial.isket else unitary * initial * unitary.dag()
    rho = initial.proj() if initial.isket else initial
    return parked_storage_solver().run(rho, [0, STORAGE]).states[-1]


def stored_retrieval_initial(alpha, beta, source="hyperfine", noisy=True):
    """Prepare an atomic input and retain its full state after the storage hold."""
    return hold_memory(retrieval_initial(alpha, beta, source), noisy=noisy)


def optimize_constant_flux_readout(source="hyperfine", samples=None, roundtrip=False):
    """Sample cleanup timings and maximize six-state mean joint fidelity.

    Controls before cleanup are identical for all candidates.  Evolve each
    input once up to the candidate starts, then simulate the complete cleanup
    separately at each start.  Flux is never altered by the search.
    """
    _, _, stages, _, _ = retrieval_model(source)
    intervals = dict(stages)
    latest = intervals["Return atom to h0"][0]
    earliest = max(intervals["Atom to cavity"][1],
                   intervals.get("Memory to Rydberg", (0., 0.))[1]) + GAP
    if _READ_GATE_TIME is not None:
        earliest = max(earliest, _READ_GATE_TIME + GAP)
        if earliest > latest:
            frequency = np.hypot(transmon_frequency(PHI_SWAP)-FC, 2*G_TC/TWOPI)
            latest = earliest + (min(1., max(.04, 2/frequency)) if frequency > 1e-12 else .04)
    earliest = min(earliest, latest)
    if samples is None:
        frequency = np.hypot(transmon_frequency(PHI_SWAP)-FC, 2*G_TC/TWOPI)
        samples = min(65,max(17,int(np.ceil(4*(latest-earliest)*frequency))+1))
    candidates = np.linspace(earliest, latest, samples) if earliest < latest else np.array([latest])
    h = retrieval_model(source, cleanup_start=latest)[0]
    inputs = ((1, 0), (0, 1), (1, 1), (1, -1), (1, 1j), (1, -1j))
    options = {"store_states": True, "atol": 1e-11, "rtol": 1e-9,
               "method": "dop853", "max_step": MAX_STEP, "nsteps": 100000}
    scores = np.zeros(len(candidates))
    base_ops = read_c_ops(source, cleanup_start=latest)
    for index, (alpha, beta) in enumerate(inputs):
        progress.update(index/len(inputs), f"Preparing read input {index+1}/{len(inputs)}")
        print(f"Optimizing constant-flux readout: input {index + 1}/6", flush=True)
        initial = (simulate(alpha,beta,noisy=True,include_storage=True)[1][-1] if roundtrip else stored_retrieval_initial(alpha,beta,source))
        rho = qt.ket2dm(initial) if initial.isket else initial
        times = np.unique(np.r_[0., candidates, ([_READ_GATE_TIME] if _READ_GATE_TIME is not None else [])])
        trajectory = stopping.solve(qt.mesolve, h, rho, times, c_ops=base_ops,
                                    options=options).states
        target = (alpha * g + beta * e).unit()
        joint_target = qt.tensor(target, qt.basis(NC, 0), h0).proj()
        for j, start in enumerate(candidates):
            progress.update((index+j/len(candidates))/len(inputs), f"Testing read timing {j+1}/{len(candidates)}, input {index+1}/{len(inputs)}")
            before = trajectory[np.searchsorted(times, start)]
            trial_h = retrieval_model(source, float(start))[0]
            trial_ops = read_c_ops(source, float(start))
            final = stopping.solve(qt.mesolve, trial_h, before,
                                   integration_points(start, start + T_OPT, _READ_GATE_TIME),
                                   c_ops=trial_ops, options=options).states[-1]
            scores[j] += float(np.real(qt.expect(joint_target, final))) / len(inputs)
    best = int(np.argmax(scores))
    return {"cleanup_start_us": float(candidates[best]),
            "retrieval_time_us": float(candidates[best] + T_OPT),
            "mean_six_state_joint_fidelity": float(scores[best]),
            "search_start_us": float(candidates[0]),
            "search_end_us": float(candidates[-1]),
            "samples": int(len(candidates)), "at_search_boundary": best in (0,len(candidates)-1)}


def optimize_constant_field_readout(source="hyperfine", samples=17, roundtrip=False):
    """Sample flux-pulse starts, or mapping starts when flux is also fixed."""
    earliest = (max(T_OPT,T_OPT_1) if source == 'hyperfine' else 0.) + GAP
    if _READ_GATE_TIME is not None:
        earliest = max(earliest, _READ_GATE_TIME + GAP if _SETTINGS['CONSTANT_FLUX'] else _READ_GATE_TIME-TC_DURATION)
    rate = np.hypot(atom_detuning_MHz(E_SWAP,offsets=False),2*G_AC/TWOPI)
    window = min(1.,max(.04,2/rate)) if rate > 1e-12 else .04
    candidates = np.linspace(earliest,earliest+window,samples)
    fixed_flux = bool(_SETTINGS['CONSTANT_FLUX'])
    inputs = ((1,0),(0,1),(1,1),(1,1j))
    options = dict(store_states=True,atol=1e-11,rtol=1e-9,method='dop853',max_step=MAX_STEP,nsteps=100000)
    last = float(candidates[-1])
    base_tc = None if fixed_flux else last
    base_cleanup = last if fixed_flux else last+TC_DURATION+GAP
    h = retrieval_model(source,base_cleanup,base_tc)[0]
    cops = read_c_ops(source,base_cleanup,base_tc)
    times = np.unique(np.r_[0.,candidates, ([_READ_GATE_TIME] if _READ_GATE_TIME is not None else [])])
    prefixes = []
    for i,(a,c) in enumerate(inputs):
        progress.update(.1*i/len(inputs),f'Preparing read input {i+1}/{len(inputs)}')
        initial = simulate(a,c,noisy=True,include_storage=True)[1][-1] if roundtrip else stored_retrieval_initial(a,c,source)
        rho = qt.ket2dm(initial) if initial.isket else initial
        prefixes.append(stopping.solve(qt.mesolve,h,rho,times,c_ops=cops,options=options).states)
    scores = []
    for j,start in enumerate(candidates):
        progress.update(.1+.9*j/len(candidates),f'Testing read timing {j+1}/{len(candidates)}')
        tc_start = None if fixed_flux else float(start)
        cleanup = float(start) if fixed_flux else float(start+TC_DURATION+GAP)
        h = retrieval_model(source,cleanup,tc_start)[0]
        cops = read_c_ops(source,cleanup,tc_start)
        finals = [stopping.solve(qt.mesolve,h,p[np.searchsorted(times,start)],integration_points(start, cleanup+T_OPT, _READ_GATE_TIME),c_ops=cops,options=options).states[-1] for p in prefixes]
        scores.append(_six_state_mean(finals,'read'))
    best = int(np.argmax(scores)); chosen = float(candidates[best])
    cleanup = chosen if fixed_flux else chosen+TC_DURATION+GAP
    return dict(tc_start_us=None if fixed_flux else chosen,cleanup_start_us=cleanup,retrieval_time_us=cleanup+T_OPT,
                mean_six_state_joint_fidelity=float(scores[best]),search_start_us=float(candidates[0]),
                search_end_us=float(candidates[-1]),samples=len(candidates),at_search_boundary=best in (0,len(candidates)-1),
                varied_control='mapping start' if fixed_flux else 'flux pulse start')


def read_metrics(states, target):
    """Raw transmon overlap, joint target overlap and coherence; no phase rotation."""
    raw, joint, coherence = [], [], []
    joint_target = qt.tensor(target, qt.basis(NC, 0), h0)
    for state in states:
        rho = qt.ket2dm(state) if state.isket else state
        rho_t = rho.ptrace(0)
        raw.append(float(np.real(qt.expect(target.proj(), rho_t))))
        joint.append(float(np.real(qt.expect(joint_target.proj(), rho))))
        coherence.append(2 * abs(rho_t[0, 1]))
    return tuple(np.asarray(v) for v in (raw, joint, coherence))


def retrieval_effect(target, noisy=True):
    """Pull the uncorrected joint target back through the fixed read channel.

    Tr[E_read(rho) P] = Tr[rho E_read^dagger(P)]. This avoids repeating
    readout for every storage duration. Effects must not be trace-normalized.
    """
    h_read, times, _, _, _ = retrieval_model("hyperfine")
    effect = qt.ket2dm(qt.tensor(target, qt.basis(NC, 0), h0))
    adjoint = qt.liouvillian(h_read, read_c_ops("hyperfine") if noisy else []).dag()
    duration = times[-1]

    def reverse_generator(t):
        return adjoint(duration - t)

    result = stopping.solve(qt.mesolve, qt.QobjEvo(reverse_generator), effect,
                        [0.0, duration], _capture=False, options={
                            "method": "dop853", "max_step": MAX_STEP,
                            "atol": 1e-11, "rtol": 1e-9,
                            "nsteps": 100000, "normalize_output": False,
                        })
    return result.states[-1]


def direct_transmon_fidelity(elapsed):
    """Six-state mean for the isolated transmon with standard lifetime decay."""
    elapsed = np.asarray(elapsed, dtype=float)
    if not np.isfinite(elapsed).all() or np.any(elapsed < 0):
        raise ValueError("Elapsed times must be finite and nonnegative.")
    gamma = 1/T1_T
    return (3+2*np.exp(-elapsed*(gamma/2+1/TPHI_T))
            +np.exp(-elapsed*gamma))/6


def atomic_storage_effect(target):
    """Uncorrected joint target: transmon g, vacuum, input encoded in h0/h1.

    No phase rotation or conditioning on successful transfer is applied.
    Residual transmon/cavity excitation counts as error.
    """
    atom = (target[0, 0] * h0 + target[1, 0] * h1).unit()
    return qt.tensor(g, qt.basis(NC, 0), atom).proj()


@lru_cache(maxsize=4)
def transfer_fidelity_data(mode, source="hyperfine"):
    """Time, then unconditional joint fidelities for logical 0, 1 and +.

    Each direction starts with an independently prepared source qubit and
    an empty destination. Read inputs undergo STORAGE before readout.
    Outputs are scored directly, without phase calibration or correction.
    The + projector includes coherence, unlike a population-only score.
    """
    if mode not in ("write", "read"):
        raise ValueError("mode must be write or read")
    curves = []
    for target in (g, e, (g + e).unit()):
        alpha, beta = target[0, 0], target[1, 0]
        if mode == "write":
            times, states = simulate(alpha, beta, include_storage=False)
            values = np.real(qt.expect(atomic_storage_effect(target), states))
        else:
            initial = stored_retrieval_initial(alpha, beta, source)
            times, states, _, _, _ = evolve_read(initial, source=source)
            values = read_metrics(states, target)[1]
        curves.append(values)
    data = np.column_stack((times, *curves))
    data.setflags(write=False)
    return data


def plot_transfer_fidelity(ax, mode, source="hyperfine", save=False):
    data = transfer_fidelity_data(mode, source)
    labels = (("g → h0", "e → h1", "+ → (h0+h1)/√2") if mode == "write" else
              (("h0 → g", "h1 → e", "+ → (g+e)/√2") if source == "hyperfine" else
               ("r0 → g", "r1 → e", "+ → (g+e)/√2")))
    for column, (label, style) in enumerate(zip(labels, ("-", "--", "-.")), start=1):
        ax.plot(data[:, 0], data[:, column], style,
                label=f"{label}: final {data[-1, column]:.4f}")
    ax.set(xlabel="Transfer time (µs)", ylabel="Joint state-transfer fidelity",
           title="Transmon → atom" if mode == "write" else "Atom → transmon",
           ylim=(-.02, 1.02), xlim=(data[0, 0], data[-1, 0]))
    ax.legend(fontsize=8, loc="best")
    if save:
        output = Path(__file__).with_name(f"hybrid_transfer_{mode}_fidelity.csv")
        np.savetxt(output, data, delimiter=",", comments="",
                   header="transfer_time_us,ground_joint_fidelity,excited_joint_fidelity,plus_joint_fidelity")
        print(f"Saved {output}", flush=True)


@lru_cache(maxsize=1)
def storage_fidelity_data():
    """Atomic storage and round-trip return, both unconditional joint overlaps.

    Columns: hold time, round-trip noisy/ideal, direct transmon, atomic
    noisy/ideal, excited-input atomic noisy/ideal. Atomic fidelity is measured
    BEFORE readout, against |g,0> tensor (alpha|h0> + beta|h1>). It includes
    write errors. Round-trip return alone also accepts a transmon bypass.
    No phase correction is applied. The full parked state is evolved throughout.
    """
    durations = np.unique(np.r_[np.linspace(0, max(2 * STORAGE, 1.0), 41), STORAGE])
    inputs = (g, e, (g + e).unit(), (g - e).unit(),
              (g + 1j * e).unit(), (g - 1j * e).unit())
    curves, atomic_curves, excited_curves = [], [], []
    for noisy in (True, False):
        print(f"Storage fidelity: {'noisy' if noisy else 'ideal'} six-state sweep…",
              flush=True)
        # All drives vanish after MAP; the remaining Hamiltonian is constant
        # (periodic with direct dressing). See storage_solver.
        solver = storage_solver(noisy)
        values, atomic_values = [], []
        for index, target in enumerate(inputs, start=1):
            print(f"  input {index}/6", flush=True)
            _, written = simulate(target[0, 0], target[1, 0], noisy=noisy,
                                  include_storage=False)
            initial = qt.ket2dm(written[-1]) if written[-1].isket else written[-1]
            effect = retrieval_effect(target, noisy=noisy)
            held = solver.run(initial, durations)
            values.append(np.real(qt.expect(effect, held.states)))
            atomic_values.append(np.real(qt.expect(
                atomic_storage_effect(target), held.states)))
        curves.append(np.mean(values, axis=0))
        atomic_curves.append(np.mean(atomic_values, axis=0))
        excited_curves.append(atomic_values[1])

    # Isolated parked transmon, same T1/Tphi and total write+hold+read time.
    # Work in its known rotating frame, removing deterministic precession only.
    read_duration = retrieval_model("hyperfine")[1][-1]
    elapsed = MAP[1] + durations + read_duration
    direct = direct_transmon_fidelity(elapsed)
    data = np.column_stack((durations, curves[0], curves[1], direct,
                            atomic_curves[0], atomic_curves[1],
                            excited_curves[0], excited_curves[1]))
    if (not np.all(np.isfinite(data)) or np.any(data[:, 1:] < -1e-6)
            or np.any(data[:, 1:] > 1 + 1e-6)):
        raise ValueError("Storage fidelity sweep produced invalid probabilities.")
    data.setflags(write=False)
    return data


def plot_storage_fidelity(ax, save=False):
    data = storage_fidelity_data()
    for column, label, style, color in (
            (4, "Atomic six-state mean (noise)", "-", "tab:blue"),
            (5, "Atomic six-state mean (ideal)", "--", "tab:orange"),
            (6, "Atomic excited-input transfer (noise)", "-", "tab:red"),
            (1, "Transmon return (noise)", "-.", "gray"),
            (3, "Direct transmon (noise)", ":", "tab:green")):
        ax.plot(data[:, 0], data[:, column], style, label=label, color=color)
    ax.axvline(STORAGE, color="gray", alpha=.4, linewidth=1)
    ax.set(xlabel="Hold time after writing (µs)", ylabel="Joint fidelity",
           title="Memory transfer and storage", ylim=(-.02, 1.02),
           xlim=(data[0, 0], data[-1, 0]))
    ax.legend(fontsize=8, loc="upper left")
    ax.text(.98, .52, f"Write e → g,0,h1 (noise): {data[0, 6]:.3%}\n"
            "Unchanged-transmon bypass: atomic mean = 1/3.\n"
            "Transmon return can be high without transfer.\n"
            "No phase correction; no postselection.", transform=ax.transAxes,
            ha="right", va="center", fontsize=7)
    if save:
        output = Path(__file__).with_name("hybrid_storage_fidelity.csv")
        np.savetxt(output, data, delimiter=",", comments="",
                   header="storage_duration_us,noisy_mean_joint_fidelity,ideal_mean_joint_fidelity,direct_transmon_mean_fidelity,atomic_noisy_mean_joint_fidelity,atomic_ideal_mean_joint_fidelity,atomic_noisy_excited_input_fidelity,atomic_ideal_excited_input_fidelity")
        print(f"Saved {output}", flush=True)


def prepare_read_timing(work, source="hyperfine", roundtrip=False, search_start=0):
    """Set the standard retrieval timing and return its diagnostics."""
    global _READ_CLEANUP_START, _READ_TC_START, _READ_GATE_TIME
    _READ_CLEANUP_START = None
    _READ_TC_START = None
    _READ_GATE_TIME = None
    transfer_fidelity_data.cache_clear()
    storage_fidelity_data.cache_clear()
    timing_search = None
    read_gate = None
    if _SETTINGS["CONSTANT_FLUX"] or _SETTINGS["CONSTANT_FIELD"]:
        if _SETTINGS['COUPLING_SWITCH_MODE'] != 'always_on':
            progress.update(work['start'], 'Setting destination coupling time')
            read_gate = selected_coupling_switch('read',source)
            _READ_GATE_TIME = read_gate['time_us']
            print(f"Idealized transmon-cavity coupling switch ({read_gate['mode']}): {_READ_GATE_TIME*1000:.2f} ns", flush=True)
    immediate = immediate_constant_field_read(_SETTINGS) or immediate_constant_flux_read(_SETTINGS)
    if (_SETTINGS["CONSTANT_FLUX"] or _SETTINGS["CONSTANT_FIELD"]) and not immediate:
        with progress.scope(search_start,work['selected']*.8,'Searching read timing'):
            timing_search = (optimize_constant_field_readout(source,roundtrip=roundtrip) if _SETTINGS['CONSTANT_FIELD']
                             else optimize_constant_flux_readout(source,roundtrip=roundtrip))
        _READ_CLEANUP_START = timing_search["cleanup_start_us"]
        _READ_TC_START = timing_search.get('tc_start_us')
        print(f"Best sampled retrieval time: {timing_search['retrieval_time_us'] * 1000:.2f} ns; "
              f"six-state mean joint fidelity: {timing_search['mean_six_state_joint_fidelity']:.6f}", flush=True)
    return read_gate, timing_search


def retrieval_main(source="hyperfine", roundtrip=False, check=False, save=False):
    global _WRITE_TIMING_ACTIVE, _WRITE_GATE_TIME
    work=progress.transfer_stages(_SETTINGS)
    if roundtrip and source != "hyperfine":
        raise ValueError("Round trip retrieves from hyperfine memory.")
    write_timing_search = None
    write_gate = None
    if roundtrip and (_SETTINGS['CONSTANT_FLUX'] or _SETTINGS['CONSTANT_FIELD']):
        if _WRITE_TIMING_ACTIVE or _WRITE_GATE_TIME is not None:
            _WRITE_GATE_TIME = None
            configure_write_atom_start(_NOMINAL_AC[0],honor_tc=True)
            _WRITE_TIMING_ACTIVE = False
        if _SETTINGS['COUPLING_SWITCH_MODE'] != 'always_on':
            write_gate = selected_coupling_switch('write')
            _WRITE_GATE_TIME = write_gate['time_us']
            configure_write_atom_start(_NOMINAL_AC[0],honor_tc=True)
        if _FIXED_WRITE_WAIT_NS is None:
            with progress.scope(work['start'],work['selected']*.35,'Searching round-trip write timing'):
                write_timing_search = (optimize_constant_field_write() if _SETTINGS['CONSTANT_FIELD'] else
                                       optimize_constant_field_write(atom_start=max(_WRITE_GATE_TIME,PREP[1]+GAP)) if _WRITE_GATE_TIME is not None else
                                       optimize_constant_flux_write())
            configure_write_atom_start(write_timing_search['atom_start_us'],mapping_start=write_timing_search.get('mapping_start_us'))
            _WRITE_TIMING_ACTIVE = True
    read_gate, timing_search = prepare_read_timing(
        work, source, roundtrip, search_start=work['selected']*.35 if write_timing_search else 0)
    progress.update(work["start"], "Calculating storage and read dynamics")
    theta = np.deg2rad(parameter("INPUT_THETA", 90.0))
    phi = np.deg2rad(parameter("INPUT_PHI", 60.0))
    alpha = np.cos(theta / 2)
    beta = np.exp(1j * phi) * np.sin(theta / 2)
    target = (alpha * g + beta * e).unit()
    write_ts = write_states = None
    atomic_joint = None
    if roundtrip:
        # Continue the COMPLETE joint state. Do not reset, postselect,
        # or remove residual cavity photons/entanglement after storage.
        write_ts, write_states = simulate(alpha, beta, noisy=True, include_storage=True)
        initial = write_states[-1]
        atomic_joint = float(np.real(qt.expect(
            atomic_storage_effect(target), initial)))
    else:
        initial = stored_retrieval_initial(alpha, beta, source)
    ts, states, stages, flux_read, applied_field_read = evolve_read(initial, source=source)
    raw, joint, coherence = read_metrics(states, target)
    multilevel_dynamics = multilevel_summary(states)
    write_multilevel = multilevel_summary(write_states) if roundtrip else None

    for state in states:
        rho = qt.ket2dm(state) if state.isket else state
        assert abs(rho.tr() - 1) < 1e-6
    rho_final = qt.ket2dm(states[-1]) if states[-1].isket else states[-1]
    assert (rho_final - rho_final.dag()).norm() < 1e-6
    assert rho_final.eigenenergies().min() > -1e-6
    assert -1e-6 <= raw[-1] <= 1 + 1e-6

    print("Mode:", "write-store-read round trip" if roundtrip else f"{source} to transmon")
    print(f"Storage hold before retrieval: {STORAGE:g} us")
    if roundtrip:
        print(f"Atomic storage joint fidelity BEFORE retrieval: {atomic_joint:.6f}")
        print("Transmon return overlaps below include excitation that never entered the memory.")
    print(f"Raw final transmon overlap: {raw[-1]:.6f}")
    print(f"Joint overlap (target transmon, cavity vacuum, atom h0): {joint[-1]:.6f}")
    print(f"Final mean cavity photons: {qt.expect(n, states[-1]).real:.6e}")
    if NC > 2:
        leakage = multilevel_dynamics["cavity_multiphoton_population"]
        print(f"Readout cavity P(n ≥ 2): peak sampled {leakage['peak_sampled']:.6e}, final {leakage['final']:.6e}")
        if write_multilevel is not None:
            peak = write_multilevel["cavity_multiphoton_population"]["peak_sampled"]
            print(f"Write and storage cavity P(n ≥ 2): peak sampled {peak:.6e}")
    print(f"Final atomic h0 population: {qt.expect(Ph0, states[-1]).real:.6f}")
    print("Density-matrix checks passed.")

    if check:
        # Test the uncorrected output for a distinct relative input phase.
        initial_test = stored_retrieval_initial(1, 1j, source, noisy=False)
        _, test_states, _, _, _ = evolve_read(initial_test, noisy=False, source=source)
        _, refined_states, _, _, _ = evolve_read(
            initial_test, noisy=False, source=source, step=MAX_STEP / 2
        )
        test_target = (g + 1j * e).unit()
        value = read_metrics(test_states[-1:], test_target)[0][-1]
        refined = read_metrics(refined_states[-1:], test_target)[0][-1]
        assert abs(value - refined) < 2e-5
        assert -1e-6 <= value <= 1 + 1e-6
        print(f"Ideal |+i> retrieval overlap: {value:.6f}")
        print(f"Step refinement overlap change: {abs(value-refined):.3e}")
        print("Phase-sensitive retrieval and step-refinement checks passed.")

    # The round trip uses only the complete state after writing and storage.
    cases = [("After writing and storage" if roundtrip else
              f"Atomic input after {STORAGE:g} µs storage", ts, states, raw, joint)]
    with progress.scope(work["storage"], work["basis"], "Read logical inputs"):
        labels, probabilities, input_fidelities = basis_probabilities("read", roundtrip, source)
    nominal_pops = np.real([qt.expect(op, states) for op in
                            (Pe, n, Ph0, Ph1, Pr0, Pr1, Plost, Pwrong)])
    stage_intervals = dict(stages)
    cavity_peak = (sampled_cavity_peak(ts, nominal_pops[1],
                   stage_intervals.get("Memory to Rydberg", (0., 0.))[1],
                   stage_intervals["Return atom to h0"][0])
                   if _SETTINGS["CONSTANT_FLUX"] or _SETTINGS["CONSTANT_FIELD"] else None)
    with progress.scope(work["basis"], .95, "Read tolerance scenarios"):
        bands = (tolerance_bands.compute(sys.modules[__name__], _SETTINGS, "read", alpha, beta,
                                         ts, nominal_pops, joint, joint[-1], source,
                                         nominal_state=rho_final, nominal_basis=input_fidelities)
                 if not roundtrip else None)
    progress.update(.95, "Building read figure")
    summary_row = 2
    fig = plt.figure(figsize=(12, 10), layout="constrained")
    grid = (fig.add_gridspec(summary_row + 1, 2) if roundtrip
            else fig.add_gridspec(4, 2, height_ratios=(1, 1, 1, .13)))
    flux_axis = fig.add_subplot(grid[0, 0])
    field_axis = flux_axis.twinx()
    detuning_axis = fig.add_subplot(grid[0, 1])
    performance_axis = fig.add_subplot(grid[summary_row, 0])
    flux_line, = flux_axis.plot(ts, [flux_read(t) for t in ts],
                               color="tab:blue", label="Flux (left axis)", zorder=3)
    field_line, = field_axis.plot(ts, [applied_field_read(t) for t in ts],
                                     color="tab:orange", linestyle="--",
                                     label="Field (right axis)", zorder=2)
    flux_axis.set_ylabel("Flux / flux quantum", color="tab:blue")
    field_axis.set_ylabel("Electric field (V/cm)", color="tab:orange")
    flux_axis.tick_params(axis="y", colors="tab:blue")
    field_axis.tick_params(axis="y", colors="tab:orange")
    flux_axis.spines["left"].set_color("tab:blue")
    field_axis.spines["right"].set_color("tab:orange")
    flux_axis.set_title("Flux and electric-field control")
    field_axis.legend(handles=[flux_line, field_line], loc="upper center",
                        bbox_to_anchor=(0.5, 0.88), ncol=2, fontsize=8,
                        framealpha=1)
    fields = np.asarray([applied_field_read(t) for t in ts])
    transmon_detuning = np.asarray([transmon_frequency(flux_read(t)) - FC for t in ts])
    atom_detuning = atom_detuning_MHz(fields, offsets=False)
    detuning_axis.plot(ts, transmon_detuning, color="tab:blue", label="Transmon")
    detuning_axis.plot(ts, atom_detuning, color="tab:orange", linestyle="--", label="Atom")
    detuning_axis.axhline(0, color="gray", linewidth=.7, alpha=.5)
    detuning_axis.set(title="Detuning from cavity", ylabel="Detuning (MHz)")
    detuning_axis.legend(fontsize=8)
    if roundtrip:
        plot_storage_fidelity(performance_axis, save=save)
    if not roundtrip:
        pair = ("h0", "h1") if source == "hyperfine" else ("r0", "r1")
        final_populations = [float(np.real(qt.expect(op, rho_final)))
                             for op in (n, Ph0, Pr0 + Pr1, Plost, Pwrong)]
        summary_rows = [
            ["Storage hold before readout", f"{STORAGE:g} µs"],
            ["Readout duration (including optical operations)", f"{ts[-1] * 1000:.2f} ns"],
            ["Total storage + readout duration", f"{STORAGE + ts[-1]:.6g} µs"],
            ["Atom–cavity rounded pulse", f"{np.diff(stage_intervals['Atom to cavity'])[0] * 1000:.2f} ns"],
            ["Cavity–transmon rounded pulse", f"{np.diff(stage_intervals['Cavity to transmon'])[0] * 1000:.2f} ns"],
            [f"Joint fidelity: {pair[0]} → g", f"{input_fidelities[0]:.2%}"],
            [f"Joint fidelity: {pair[1]} → e", f"{input_fidelities[1]:.2%}"],
            ["Joint fidelity: + → +", f"{input_fidelities[2]:.2%}"],
            ["Selected input: joint fidelity", f"{joint[-1]:.2%}"],
            ["Selected input: transmon coherence 2|ρ(g,e)|", f"{coherence[-1]:.6f}"],
            ["Selected input: residual mean cavity photons", f"{final_populations[0]:.3e}"],
            ["Selected input: atom reset h0 population", f"{final_populations[1]:.6f}"],
            ["Selected input: residual r0 + r1 population", f"{final_populations[2]:.3e}"],
            ["Selected input: atomic loss population", f"{final_populations[3]:.3e}"],
            ["Selected input: wrong-Rydberg population", f"{final_populations[4]:.3e}"],
        ]
        if _SETTINGS["CONSTANT_FIELD"]:
            summary_rows[3] = ["Constant electric field (V/cm)", f"{E_SWAP:.6g}"]
        if _SETTINGS["CONSTANT_FLUX"]:
            summary_rows[4] = ["Constant transmon flux (Φ/Φ₀)", f"{PHI_SWAP:.6g}"]
        summary_rows = tolerance_bands.table_rows(summary_rows, bands, "read")
        if NC > 2:
            peak = multilevel_dynamics["cavity_multiphoton_population"]["peak_sampled"]
            summary_rows.append(["Selected input: peak sampled cavity P(n ≥ 2)",
                                 f"{peak:.3e}", *(["—"] if bands else [])])
        if read_gate:
            suffix = ["—"] if bands else []
            rows = [[f"Idealized transmon coupling switch ({read_gate['mode']})", f"{read_gate['time_us']*1000:.2f} ns", *suffix]]
            if read_gate['mean_photons'] is not None:
                rows.append(["Reference cavity photons at switch", f"{read_gate['mean_photons']:.3f}", *suffix])
            summary_rows[1:1] = rows
        if cavity_peak:
            suffix = ["—"] if bands else []
            summary_rows[1:1] = [["Selected input: cavity photon peak", f"{cavity_peak['time_us']*1000:.2f} ns; n̄={cavity_peak['mean_photons']:.3f}", *suffix]]
        if timing_search:
            suffix = ["—"] if bands else []
            summary_rows[1:1] = [
                ["Best sampled retrieval time", f"{timing_search['retrieval_time_us'] * 1000:.2f} ns", *suffix],
                ["Best six-state mean joint fidelity", f"{timing_search['mean_six_state_joint_fidelity']:.2%}", *suffix],
                ["Search start / end (ns)", f"{timing_search['search_start_us']*1000:.2f} / {timing_search['search_end_us']*1000:.2f}", *suffix],
                ["Samples / boundary result", f"{timing_search['samples']} / {'yes' if timing_search['at_search_boundary'] else 'no'}", *suffix],
            ]
        performance_axis.set_title("Storage + readout summary")
        table = results_table(performance_axis,
                          ["Metric", "Nominal", "With tolerances"] if bands else ["Metric", "Nominal"], summary_rows,
                              widths=[.58, .16, .26] if bands else [.76, .24],
                              bbox=(0, 0.04, 1, 0.94), fontsize=7.5)
        for row in range(1, len(summary_rows) + 1):
            table[row, 0].set_text_props(ha="left")
        if save:
            data = transfer_fidelity_data("read", source)
            csv_output = Path(__file__).with_name("hybrid_transfer_read_fidelity.csv")
            np.savetxt(csv_output, data, delimiter=",", comments="",
                       header="transfer_time_us,ground_joint_fidelity,excited_joint_fidelity,plus_joint_fidelity")
            print(f"Saved {csv_output}", flush=True)
    for index, (label, _, _, _, _) in enumerate(cases):
        basis_axis = fig.add_subplot(grid[summary_row, index + 1], projection="3d")
        selection = slice(3 * index, 3 * index + 3)
        title = "Transmon return after write/store" if roundtrip else "After storage + retrieval: " + source
        title += " (nominal)" if bands else ""
        plot_basis_columns(basis_axis, labels[selection], probabilities[selection], title,
                           mode="read", input_label="Original transmon input" if roundtrip else None)
        if not roundtrip:
            basis_axis.set_box_aspect((4, 4, 3), zoom=.98)
            basis_axis.xaxis.labelpad = -5
    summary_lines = [f"{label}: selected-input overlap = {case_raw[-1]:.6f}; "
                     f"joint overlap = {case_joint[-1]:.6f}"
                     for label, _, _, case_raw, case_joint in cases]
    if roundtrip:
        summary_lines.insert(0, f"Atomic storage BEFORE retrieval: selected-input joint fidelity = {atomic_joint:.6f}.")
        if timing_search:
            summary_lines.append(f"Sampled return timing: six-state mean joint fidelity = {timing_search['mean_six_state_joint_fidelity']:.4f}; {timing_search['samples']} samples from {timing_search['search_start_us']*1000:.2f} to {timing_search['search_end_us']*1000:.2f} ns.")
        if write_timing_search:
            summary_lines.append(f"Sampled write timing: six-state mean joint fidelity = {write_timing_search['mean_six_state_joint_fidelity']:.4f} before storage.")
        summary_lines.append("No phase correction; basis columns use joint targets |g,0,h0⟩ / |e,0,h0⟩.")
        summary_lines.append(f"Round-trip return fidelities: input 0={input_fidelities[0]:.4f}, "
                             f"input 1={input_fidelities[1]:.4f}, +={input_fidelities[2]:.4f}.")
        summary_lines.append("Return fidelity includes states that remained in the transmon; see atomic storage curves for transfer.")
        summary_lines.append("+ = equal coherent superposition; olive: intended logical outputs; Other: remaining joint states.")
    else:
        lower, upper = ("h0", "h1") if source == "hyperfine" else ("r0", "r1")
        summary_lines = [
            f"Atomic input: θ={np.rad2deg(theta):g}°, φ={np.rad2deg(phi):g}°.",
            f"Initial atomic populations (before storage): {lower} = {100 * abs(alpha)**2:.2f}%, "
            f"{upper} = {100 * abs(beta)**2:.2f}%.",
        ]
    fig.supxlabel("\n".join(summary_lines), fontsize=9)
    population_axes = []
    time_axes = [flux_axis, detuning_axis]
    for column, (label, case_ts, case_states, _, _) in enumerate(cases):
        populations = fig.add_subplot(grid[1, column] if len(cases) > 1 else grid[1, :])
        population_axes.append(populations)
        time_axes.append(populations)
        for op, name in ((Pe, "Transmon e |1>"), (n, "Cavity photons"),
                         (Pr0, "r0"), (Pr1, "r1"), (Ph0, "h0"),
                         (Ph1, "h1"), (Pwrong, "Unwanted Rydberg total"), (Plost, "Loss")):
            populations.plot(case_ts, np.real(qt.expect(op, case_states)), label=name)
        populations.set(ylabel="Population / photon number", title=label)
        plot_resolved_populations(populations, case_ts, case_states, field=applied_field_read,
                                  time_offset=read_microwave_offset())
    if bands:
        tolerance_bands.draw(bands, flux_axis, detuning_axis, population_axes[0], read=True)
    # Match population scales without assuming photon number is bounded by one.
    upper = max(ax.get_ylim()[1] for ax in population_axes)
    for ax in population_axes:
        population_legend(ax)
        ax.set_ylim(-0.03, max(1.03, upper))
    for ax in time_axes:
        ax.set(xlabel="Retrieval time (us)", xlim=(ts[0], ts[-1]*(1.025 if timing_search else 1)))
        if cavity_peak:
            ax.axvline(cavity_peak["time_us"], color="black", linestyle=":", linewidth=1.5)
        if read_gate:
            ax.axvline(read_gate['time_us'], color="red", linestyle="-.", linewidth=1.3)
        for _, (start, end) in stages:
            ax.axvline(start, color="gray", alpha=0.15)
            ax.axvline(end, color="gray", alpha=0.15)
    title = "Write–store–read: transmon return" if roundtrip else "Atom to transmon"
    subtitle = "After writing and storage" if roundtrip else f"Retrieval from {source} memory after {STORAGE:g} µs storage"
    if timing_search:
        subtitle += " — sampled timing search"
    if cavity_peak:
        subtitle += "; black: selected-input cavity peak"
    if read_gate:
        subtitle += "\nRed: idealized transmon coupling switch"
    fig.suptitle(title + "\n" + subtitle + (" — shaded sampled tolerance ranges" if bands else ""))
    fig.canvas.manager.set_window_title(title)
    if _ASSISTANT_OUTPUT or not roundtrip:
        names = ("transmon_e", "cavity_mean_photons", "atom_h0", "atom_h1",
                 "atom_r0", "atom_r1", "atom_loss", "atom_wrong_rydberg")
        publish_transfer_report(fig, None if roundtrip else grid[3, :],
            "roundtrip" if roundtrip else "read", settings=_SETTINGS,
            metadata={"noise_enabled": True, "source": source, "roundtrip": roundtrip,
                      "input_theta_degrees": float(np.rad2deg(theta)), "input_phi_degrees": float(np.rad2deg(phi)),
                      "phase_correction_applied": False, "stages_us": dict(stages),
                      "pulse_delay_ns": derived(_SETTINGS)["read_pulse_delay_ns"],
                      "storage_duration_us": STORAGE,
                      "time_origin": "Retrieval begins at zero AFTER storage; initial state already includes the hold.",
                      **({"write_and_storage_time_origin": "Beginning of writing."} if roundtrip else {}),
                      "units": "time us; detuning MHz; flux Phi/Phi0; electric field V/cm; populations/fidelity/coherence dimensionless",
                      "fidelity_definition": "Unconditional joint target overlap; no phase correction; no postselection.",
                      "basis_evaluation": "After storage and retrieval; independent atomic inputs unless roundtrip."},
            summary={"tolerance_ranges": bands["summary"] if bands else None,
                     "constant_flux_timing_search": timing_search,
                     "constant_control_timing_search": timing_search,
                     "selected_input_cavity_peak": cavity_peak,
                     "idealized_coupling_switch": read_gate,
                     "roundtrip_write_coupling_switch": write_gate,
                     "roundtrip_write_timing_search": write_timing_search,
                     "displayed_metrics": summary_rows if not roundtrip else summary_lines,
                     "selected_joint_fidelity": float(joint[-1]), "selected_raw_transmon_overlap": float(raw[-1]),
                     "selected_transmon_coherence": float(coherence[-1]),
                     "atomic_joint_before_retrieval_if_roundtrip": atomic_joint,
                     "multilevel_dynamics": multilevel_dynamics,
                     **({"multilevel_write_and_storage": write_multilevel} if roundtrip else {})},
            traces={**tolerance_bands.report_traces(bands),
                    **({"write_and_storage_populations": trace(write_ts, **multilevel_metrics(write_states))}
                       if roundtrip else {}),
                    "selected_input_dynamics": trace(ts, joint_fidelity=joint,
                        raw_transmon_overlap=raw,
                        transmon_coherence_2abs_rho_g_e=coherence, **multilevel_metrics(states), **dict(zip(names, nominal_pops))),
                    "controls": trace(ts, flux_Phi_over_Phi0=[flux_read(t) for t in ts],
                        electric_field_V_per_cm=[applied_field_read(t) for t in ts],
                        transmon_coupling_enabled=[float(_READ_GATE_TIME is None or t >= _READ_GATE_TIME) for t in ts],
                        transmon_detuning_MHz=transmon_detuning, atom_detuning_MHz=atom_detuning)},
            basis={"input_labels": labels, "joint_output_labels": ["g,0,h0", "e,0,h0", "wrong_rydberg", "remaining_other"],
                   "probabilities": probabilities, "joint_fidelities": input_fidelities})
    stem = "hybrid_roundtrip" if roundtrip else f"hybrid_retrieval_{source}"
    output = Path(__file__).with_name(stem + ".png")
    if save:
        fig.savefig(output, dpi=170)
        np.savetxt(output.with_suffix(".csv"),
                   np.column_stack((ts, raw, joint, coherence)),
                   delimiter=",", comments="",
                   header="retrieval_time_us,raw_transmon_overlap,joint_overlap,transmon_coherence")
        print(f"Saved {output}")


def paper_figure(save=False, show=True):
    # (a,b) One-excitation manifold, transmon parked:
    # |e,0,r0>, |g,1,r0>, |g,0,r1>.
    # Subtract the common r0 energy; keep the off-resonant transmon
    # so its dispersive cavity shift is present.
    span = 3.0 / abs(K_R1-K_R0)
    fields = np.sqrt(np.linspace(max(0.0,E_SWAP**2-span),E_SWAP**2+span,401))
    detunings = atom_detuning_MHz(fields, offsets=False)
    eigenvalues, atom_weights = [], []
    dt = F_T_PARK - FC
    for field, da in zip(fields, detunings):
        ga = float(_ATOMIC_MODEL.coupling("r1<-r0", field))
        matrix = qt.Qobj([[dt, G_TC/TWOPI, 0],
                          [G_TC/TWOPI, 0, ga],
                          [0, ga, da]])
        energies, vectors = matrix.eigenstates()
        eigenvalues.append(energies[:2])
        atom_weights.append([abs(v.full()[2, 0])**2 for v in vectors[:2]])
    eigenvalues, atom_weights = np.asarray(eigenvalues), np.asarray(atom_weights)
    gap_index = np.argmin(eigenvalues[:,1] - eigenvalues[:,0])
    e_res = fields[gap_index]

    # (c) Full-system exchange at constant fields; no optical drive.
    # Initial |g,1,r0>. Includes the same transmon, cavity and atomic losses.
    ts = np.linspace(0, 1.5, 601)
    psi = qt.tensor(g, qt.basis(NC, 1), r0)
    populations = []
    for field in (E_SWAP, E_PARK):
        H = qt.QobjEvo([
            qt.QobjEvo(coupling_terms(lambda t: field))(0) + H_anharm + TWOPI * dt * Nt
            + TWOPI * atomic_energy_MHz("r0", field, offsets=False) * Pr0
            + TWOPI * atomic_energy_MHz("r1", field, offsets=False) * Pr1
            + TWOPI * atomic_energy_MHz("wrong", field, offsets=False) * Pwrong_base
            + sum((TWOPI * atomic_energy_MHz("dress", field, offsets=False) * Pdress + H_dress,)
                  if DRESSED else (), 0 * Pr0),
            *(dressing_terms(lambda t: field) if DIRECT_DRESSED else ())])
        result = stopping.solve(qt.mesolve,
            H, qt.ket2dm(psi), ts, c_ops=protocol_c_ops(
                lambda t: PHI_PARK, lambda t: field, lambda t: 0., lambda t: 0.), e_ops=[Pr1],
            options={"method":"dop853", "atol":1e-11, "rtol":1e-9,
                     "max_step":MAX_STEP, "nsteps":100000},
        )
        populations.append(np.real(result.expect[0]))
    populations = np.asarray(populations)

    # (d) Isolate optical leakage; no phenomenological failure probability.
    durations = np.geomspace(0.0002, T_OPT, 45)
    prep = np.asarray([isolated_preparation(d)[:, -1] for d in durations])

    # (e) Retrieval population table for its two valid basis inputs:
    # transmon initially g and cavity empty, atom h0 or h1.
    # Exclusive outputs: |g,0,h0>, |e,0,h0>, and everything else.
    # This is not a CNOT truth table and does not characterize phase fidelity.
    outputs = [qt.tensor(t, qt.basis(NC,0), h0) for t in (g,e)]
    table = []
    for alpha, beta in ((1,0),(0,1)):
        initial = retrieval_initial(alpha,beta)
        _, states, _, _, _ = evolve_read(initial, noisy=True)
        rho = states[-1]
        probs = [float(np.real(qt.expect(qt.ket2dm(k),rho))) for k in outputs]
        table.append(probs + [1-sum(probs)])
    table = np.asarray(table)
    assert np.all(table >= -1e-7)
    assert np.allclose(table.sum(axis=1),1,atol=1e-7)
    assert np.all((populations >= -1e-7) & (populations <= 1+1e-7))
    # Quantitative check of the diagonalization and normalization.
    assert np.all(np.diff(eigenvalues,axis=1) > 0)
    assert np.all((atom_weights>=0) & (atom_weights<=1+1e-12))
    print("Retrieval population table (g/0/h0, e/0/h0, other):")
    print(table)
    print(f"Minimum avoided-crossing gap: "
          f"{(eigenvalues[gap_index,1]-eigenvalues[gap_index,0]):.6f} MHz")
    print("Figure probability and spectrum checks passed.")

    style = {"font.family":"DejaVu Serif","font.size":10,
             "axes.labelsize":11,"axes.titlesize":11,
             "xtick.direction":"in","ytick.direction":"in",
             "xtick.top":True,"ytick.right":True}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(15,9),layout="constrained")
        gs = fig.add_gridspec(2,3)
        axes = [fig.add_subplot(gs[0,j]) for j in range(3)]
        axes.append(fig.add_subplot(gs[1,0]))
        axes.append(fig.add_subplot(gs[1,1],projection="3d"))
        axes.append(fig.add_subplot(gs[1,2]))
        blue, dark = "#3346c8","#303030"
        x = fields
        ax=axes[0]
        ax.plot(x,eigenvalues[:,0],color=dark,label="Lower dressed branch")
        ax.plot(x,eigenvalues[:,1],color=blue,ls="--",label="Upper dressed branch")
        ax.axvline(e_res,color="gray",lw=.8,ls=":")
        ax.set(xlabel="Total electric field (V/cm)",ylabel="Relative energy / h (MHz)",
               title="Dressed energy spectrum")
        ax.legend(fontsize=8,loc="upper left")

        ax=axes[1]
        ax.plot(x,atom_weights[:,0],color=dark,label="Lower branch")
        ax.plot(x,atom_weights[:,1],color=blue,ls="--",label="Upper branch")
        ax.axvline(e_res,color="gray",lw=.8,ls=":")
        ax.set(xlabel="Total electric field (V/cm)",
               ylabel=r"Atomic excitation weight $|\langle g,0,r_1|\psi_k\rangle|^2$",
               title="Atom-photon hybridization",ylim=(-.03,1.03))
        ax.legend(fontsize=8)

        ax=axes[2]
        ax.plot(ts,populations[0],color=blue,ls="--",
                label="Configured swap field")
        ax.plot(ts,populations[1],color=dark,label="Atom parked / detuned")
        ax.axvline(np.pi/(2*G_AC),color="gray",lw=.8,ls=":")
        ax.set(xlabel="Interaction time (us)",ylabel=r"$P(r_1)$",
               title="Cavity excitation transferred to atom",ylim=(-.03,1.03))
        ax.legend(fontsize=8,loc="upper right")

        ax=axes[3]
        ax.semilogx(durations*1000,prep[:,1],color=blue,label="Desired Rydberg")
        ax.semilogx(durations*1000,prep[:,2],color=blue,ls="--",label="Wrong Rydberg")
        ax.semilogx(durations*1000,prep[:,0],color=dark,ls=":",label="Ground state")
        ax.set(xlabel="Preparation pulse duration (ns)",ylabel="Final population",
               title="Optical preparation and leakage",ylim=(-.03,1.03))
        ax.legend(fontsize=8,loc="center right")
        ax.text(.97,.06,"Equal-area smooth pulses\nNeighbor: 1.32 GHz; dipole ratio: 1",
                transform=ax.transAxes,ha="right",fontsize=8)

        ax=axes[4]
        for i in range(2):
            for j in range(3):
                color = "#c3ce48" if j==i else "#c89b32"
                ax.bar3d(i-.23,j-.23,0,.46,.46,max(table[i,j],0),
                         color=color,edgecolor="#4b4934",linewidth=.5,
                         shade=True,alpha=.93)
        ax.set_xticks([0,1],["h0","h1"])
        ax.set_yticks([0,1,2],["g,0,h0","e,0,h0","Other"])
        ax.set(xlabel="Atomic input",ylabel="Joint output",zlabel="Probability",
               zlim=(0,1),title="Retrieval basis populations")
        ax.view_init(elev=25,azim=-53)
        ax.tick_params(labelsize=8)
        ax.text2D(.00,.92,"Input transmon g; cavity vacuum\nOther: all remaining joint states",
                  transform=ax.transAxes,fontsize=8)

        ax=axes[5]
        ax.set_axis_off()
        ax.set_title("State-transfer protocol",pad=12)
        xx=[.10,.36,.62,.88]
        for yy,names,labels in [
            (.76,["T","C","R","H"],["Flux","Electric field","Lasers"]),
            (.36,["T","C","R","H"],["Flux","Electric field","Lasers"])]:
            for xpos,name in zip(xx,names):
                box=FancyBboxPatch((xpos-.065,yy-.065),.13,.13,
                    boxstyle="round,pad=0.01",transform=ax.transAxes,
                    facecolor="#f4f2ed",edgecolor=dark)
                ax.add_patch(box)
                ax.text(xpos,yy,name,transform=ax.transAxes,ha="center",va="center",
                        fontsize=13)
            for j,label in enumerate(labels):
                destination, origin = (
                    ((xx[j]+.08,yy),(xx[j+1]-.08,yy)) if yy < .5
                    else ((xx[j+1]-.08,yy),(xx[j]+.08,yy))
                )
                ax.annotate("",xy=destination,xytext=origin,
                            xycoords="axes fraction",
                            arrowprops={"arrowstyle":"->","color":dark})
                ax.text((xx[j]+xx[j+1])/2,yy+.105,label,
                        transform=ax.transAxes,ha="center",fontsize=8)
        ax.text(.02,.98,"Write",transform=ax.transAxes,fontsize=11)
        ax.text(.02,.56,"Read",transform=ax.transAxes,fontsize=11)
        ax.text(.5,.05,"T: transmon   C: cavity\nR: Rydberg pair   H: hyperfine memory",
                transform=ax.transAxes,ha="center",fontsize=9)
        ax.annotate("Storage",xy=(.88,.47),xytext=(.88,.61),
                    xycoords="axes fraction",ha="center",fontsize=9,
                    arrowprops={"arrowstyle":"->","color":dark})

        for letter,ax in zip("abcdef",axes):
            if letter=="e":
                ax.text2D(-.04,1.02,letter,transform=ax.transAxes,
                          fontsize=15,fontweight="bold")
            else:
                ax.text(-.10,1.04,letter,transform=ax.transAxes,
                        fontsize=15,fontweight="bold")
        fig.suptitle("Hybrid transmon-cavity-atom quantum memory",
                     fontsize=17)
        fig.supxlabel(
            "Illustrative parameters; fixed cavity and flux-tunable transmon. "
            "Dressed crossing includes the parked transmon. "
            "Population tables do not measure phase fidelity.",
            fontsize=9)
        output=Path(__file__).with_name("hybrid_paper_figure")
        if save:
            fig.savefig(output.with_suffix(".png"),dpi=200)
            fig.savefig(output.with_suffix(".svg"))
    if save:
        np.savez(output.with_suffix(".npz"),field_V_per_cm=fields,
                 energy_MHz=eigenvalues,atom_weight=atom_weights,
                 exchange_time_us=ts,exchange_probabilities=populations,
                 prep_duration_us=durations,prep_final_populations=prep,
                 retrieval_basis_probabilities=table)
        print(f"Saved {output.with_suffix('.png')}")
    if show:
        plt.show(block=True)

def write_paper_figure(save=False, show=True):
    """Paper-style summary for transmon -> hyperfine memory.
    Two valid logical inputs: transmon g/e, cavity vacuum, atom h0.
    Joint outputs are exclusive; 'Other' includes residual excitation/loss.
    """
    durations = np.geomspace(0.0002, T_OPT, 45)
    preparation = [isolated_preparation(d) for d in durations]
    prep = np.asarray([populations[:, -1] for populations in preparation])
    wrong_peak = np.asarray([populations[2].max() for populations in preparation])
    joint_outputs = [
        qt.tensor(g, qt.basis(NC, 0), h0),
        qt.tensor(g, qt.basis(NC, 0), h1),
    ]
    table, traces = [], []
    for alpha, beta in ((1, 0), (0, 1)):
        ts, states = simulate(alpha, beta, noisy=True, include_storage=False)
        final = states[-1]
        probabilities = [
            float(np.real(qt.expect(qt.ket2dm(k), final)))
            for k in joint_outputs
        ]
        table.append(probabilities + [1 - sum(probabilities)])
        traces.append({
            "h0": np.real(qt.expect(Ph0, states)),
            "h1": np.real(qt.expect(Ph1, states)),
            "r1": np.real(qt.expect(Pr1, states)),
            "photon": np.real(qt.expect(n, states)),
        })
        assert max(abs(state.tr() - 1) for state in states) < 1e-6
        assert final.eigenenergies().min() > -1e-6
    table = np.asarray(table)
    assert np.all(table >= -1e-7)
    assert np.allclose(table.sum(axis=1), 1, atol=1e-7)
    print("Write population table (g/0/h0, g/0/h1, other):", flush=True)
    print(table, flush=True)

    with plt.rc_context({
        "font.family": "DejaVu Serif", "font.size": 10,
        "axes.labelsize": 11, "xtick.direction": "in",
        "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    }):
        fig = plt.figure(figsize=(13, 9), layout="constrained")
        grid = fig.add_gridspec(2, 2)
        ax0 = fig.add_subplot(grid[0, 0])
        ax_leak = fig.add_subplot(grid[0, 1])
        ax1 = fig.add_subplot(grid[1, 0])
        ax2 = fig.add_subplot(grid[1, 1], projection="3d")
        blue, black = "#3346c8", "#303030"
        ax0.semilogx(durations * 1000, prep[:, 1], color=blue,
                     label="Desired Rydberg")
        ax0.semilogx(durations * 1000, prep[:, 2], color=blue, ls="--",
                     label="Wrong Rydberg")
        ax0.semilogx(durations * 1000, prep[:, 0], color=black, ls=":",
                     label="Initial hyperfine state")
        ax0.set(xlabel="Preparation pulse duration (ns)",
                ylabel="Final population", ylim=(-.03, 1.03),
                title="Rydberg preparation")
        ax0.legend(fontsize=8, loc="center right")
        ax0.text(.97, .05,
                 f"Neighbor splitting: {F_WRONG_SPLIT/1000:.2f} GHz\n"
                 f"Relative dipole amplitude: {REL_WRONG_DIPOLE:g}",
                 transform=ax0.transAxes, ha="right", fontsize=8)

        # A separate log panel resolves leakage too small for the linear plot.
        ax_leak.loglog(durations * 1000, np.maximum(prep[:, 2], 1e-18),
                       color=blue, ls="--", label="Wrong Rydberg at pulse end")
        ax_leak.loglog(durations * 1000, np.maximum(wrong_peak, 1e-18),
                       color="#b37c27", label="Peak wrong Rydberg (sampled)")
        ax_leak.set(xlabel="Preparation pulse duration (ns)", ylabel="Population",
                    title="Transient and final preparation leakage")
        ax_leak.legend(fontsize=8)

        ax1.plot(ts, traces[1]["photon"], color="#b37c27", ls=":",
                 label="Cavity photons | input e")
        ax1.plot(ts, traces[1]["r1"], color=blue, ls="--",
                 label="P(r1) | input e")
        ax1.plot(ts, traces[1]["h1"], color=blue,
                 label="P(h1) | input e")
        ax1.plot(ts, traces[0]["h0"], color=black,
                 label="P(h0) | input g")
        for interval in (PREP, TC, AC, MAP0, MAP1):
            for boundary in interval:
                ax1.axvline(boundary, color="gray", alpha=.17, lw=.7)
        ax1.set(xlabel="Write-sequence time (us)", ylabel="Population / photon number",
                ylim=(-.03, 1.03), title="Transmon to atom: transfer dynamics")
        ax1.legend(fontsize=7.5, loc="center left")

        for i in range(2):
            for j in range(3):
                ax2.bar3d(i-.23, j-.23, 0, .46, .46, max(table[i,j], 0),
                          color="#c3ce48" if j==i else "#c89b32",
                          edgecolor="#4b4934", linewidth=.5, shade=True, alpha=.93)
        ax2.set_xticks([0,1], ["g", "e"])
        ax2.set_yticks([0,1,2], ["g,0,h0", "g,0,h1", "Other"])
        ax2.set(xlabel="Transmon input", ylabel="Joint output",
                zlabel="Probability", zlim=(0,1), title="Write basis populations")
        ax2.tick_params(labelsize=8)
        ax2.view_init(elev=25, azim=-53)
        ax2.text2D(.0, .91, "Input atom h0; cavity vacuum\nOther: all remaining joint states",
                   transform=ax2.transAxes, fontsize=8)
        ax_leak.text(-.11, 1.04, "b", transform=ax_leak.transAxes, fontsize=15, fontweight="bold")
        ax0.text(-.11, 1.04, "a", transform=ax0.transAxes, fontsize=15, fontweight="bold")
        ax1.text(-.11, 1.04, "c", transform=ax1.transAxes, fontsize=15, fontweight="bold")
        ax2.text2D(-.05, 1.04, "d", transform=ax2.transAxes, fontsize=15, fontweight="bold")
        fig.suptitle("Quantum-state transfer: transmon to atomic memory", fontsize=16)
        fig.supxlabel("Illustrative cavity-transfer model; parameters and timing are unoptimized. "
                      "Basis populations do not characterize phase fidelity.", fontsize=9)

    if save:
        output = Path(__file__).with_name("hybrid_write_paper_figure")
        fig.savefig(output.with_suffix(".png"), dpi=200)
        fig.savefig(output.with_suffix(".svg"))
        np.savez(output.with_suffix(".npz"),
                 preparation_duration_us=durations,
                 preparation_final_populations=prep,
                 preparation_wrong_peak=wrong_peak,
                 write_time_us=ts, write_basis_probabilities=table,
                 cavity_photons_input_e=traces[1]["photon"],
                 rydberg_r1_input_e=traces[1]["r1"],
                 memory_h1_input_e=traces[1]["h1"],
                 memory_h0_input_g=traces[0]["h0"])
        print(f"Saved {output.with_suffix('.png')}", flush=True)
    if show:
        plt.show(block=True)


def simultaneous_main(save=False, direction="write"):
    """Transfer in either or both directions with simultaneous cavity exchange."""
    from simultaneous_coupling import run
    if direction != "both":
        return run(sys.modules[__name__], save=save, direction=direction)
    results = {}
    for index, mode in enumerate(("write", "read")):
        with progress.scope(index/2, (index+1)/2, "Simultaneous " + mode):
            results[mode] = run(sys.modules[__name__], save=save, direction=mode)
    return results


def protocol_finals(source="hyperfine", label="Bloch sphere"):
    """Standard write and read timing, then the four tomography outputs of each."""
    work = progress.transfer_stages(_SETTINGS)
    finals = {}
    for index, mode in enumerate(("write", "read")):
        with progress.scope(index/2, (index+1)/2, f"{label}: {mode}"):
            if mode == "write":
                prepare_write_timing(work)
            else:
                prepare_read_timing(work, source)
            finals[mode] = bloch_sphere_finals(mode, source)
    return finals


def bloch_sphere_figure(source="hyperfine", save=False):
    """Fidelity of every pure transmon-qubit input, for write and for read."""
    results = []
    for mode, finals in protocol_finals(source).items():
        matrix = bloch_fidelity_matrix(finals, mode)
        # The sphere average equals the six-state mean; check the reconstruction.
        average = matrix[0, 0] + np.trace(matrix[1:, 1:]) / 3
        six = _six_state_mean(finals, mode)
        assert abs(average - six) < 1e-6, (average, six)
        results.append((mode, matrix, average))

    theta, phi = np.meshgrid(np.linspace(0, np.pi, 91), np.linspace(0, 2*np.pi, 181), indexing="ij")
    maps = [bloch_fidelity(matrix, theta, phi) for _, matrix, _ in results]
    vmin = min(float(m.min()) for m in maps)
    vmax = 1.0 if vmin < 1 - 1e-9 else vmin + 1e-9
    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("viridis")
    x, y, z = np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)

    fig = plt.figure(figsize=(11, 5.4))
    fig.canvas.manager.set_window_title("Bloch-sphere transfer fidelity")
    titles = {"write": "Transmon → atom\n(write, before storage)",
              "read": f"Atom ({source}) → transmon\n(read, after {STORAGE:g} µs storage)"}
    for column, ((mode, matrix, average), fidelity) in enumerate(zip(results, maps)):
        ax = fig.add_subplot(1, 2, column + 1, projection="3d")
        ax.plot_surface(x, y, z, facecolors=cmap(norm(fidelity)), rstride=1, cstride=1,
                        linewidth=0, antialiased=False, shade=False)
        for label, point in (("|g⟩", (0, 0, 1.18)), ("|e⟩", (0, 0, -1.25))):
            ax.text(*point, label, ha="center", fontsize=9)
        worst = np.unravel_index(np.argmin(fidelity), fidelity.shape)
        ax.set(xlabel="X", ylabel="Y", zlabel="Z", xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=25, azim=-60)
        ax.set_title(f"{titles[mode]}\nmean {average:.2%}, max {fidelity.max():.2%}\n"
                     f"min {fidelity.min():.2%} "
                     f"(ϑ={np.rad2deg(theta[worst]):.0f}°, φ={np.rad2deg(phi[worst]):.0f}°)",
                     fontsize=9)
        print(f"{mode}: sphere-mean joint fidelity {average:.6f}; min {fidelity.min():.6f}; "
              f"max {fidelity.max():.6f}", flush=True)
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=fig.axes,
                 shrink=.7, pad=.04, label="Joint fidelity (unconditional, no phase correction)")
    if save:
        output = Path(__file__).with_name("hybrid_bloch_fidelity.png")
        fig.savefig(output, dpi=200)
        np.savez(output.with_suffix(".npz"), theta_rad=theta, phi_rad=phi,
                 write_fidelity=maps[0], read_fidelity=maps[1],
                 write_matrix=results[0][1], read_matrix=results[1][1])
        print(f"Plot saved to {output}", flush=True)
    return results


def _density_heatmap(ax, values, labels, title, ideal_cells=()):
    image = ax.imshow(values, cmap="RdBu_r", vmin=-.5, vmax=.5)
    for i in range(4):
        for j in range(4):
            value = values[i, j]
            ax.text(j, i, f"{value:+.3f}" if abs(value) >= 5e-4 else "0",
                    ha="center", va="center", fontsize=8,
                    color="white" if abs(value) > .3 else "black")
    for i, j in ideal_cells:
        ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, fill=False,
                               edgecolor="black", linewidth=1.6))
    ax.set_xticks(range(4), labels, fontsize=8)
    ax.set_yticks(range(4), labels, fontsize=8)
    ax.tick_params(length=0)
    ax.set_title(title, fontsize=10)
    return image


def entanglement_figure(source="hyperfine", save=False):
    """Transfer half of a Bell pair with an ideal reference qubit R."""
    results = {}
    for mode, finals in protocol_finals(source, "Entanglement transfer").items():
        results[mode] = metrics = entanglement_metrics(finals, mode)
        print(f"{mode}: Bell-state fidelity {metrics['bell_fidelity']:.6f}; "
              f"concurrence {metrics['concurrence_unconditional']:.6f} (unconditional), "
              f"{metrics['concurrence_in_logical_subspace']:.6f} (in logical subspace); "
              f"logical-subspace probability {metrics['logical_probability']:.6f}; "
              f"coherence phase {metrics['coherence_phase_deg']:+.1f} deg", flush=True)
    labels = {"write": ["0,h0", "0,h1", "1,h0", "1,h1"], "read": ["0,g", "0,e", "1,g", "1,e"]}
    titles = {"write": "Transmon → atom (write, before storage)",
              "read": f"Atom ({source}) → transmon (read, after {STORAGE:g} µs storage)"}
    bell_cells = ((0, 0), (0, 3), (3, 0), (3, 3))
    fig = plt.figure(figsize=(9.5, 9.5))
    fig.canvas.manager.set_window_title("Entanglement transfer")
    rows = fig.subfigures(2, 1, hspace=.04)
    for row, (mode, metrics) in zip(rows, results.items()):
        rho = metrics["state"]
        row.suptitle(f"{titles[mode]}\nBell fidelity {metrics['bell_fidelity']:.2%}   ·   "
                     f"concurrence {metrics['concurrence_unconditional']:.3f}   ·   "
                     f"coherence phase {metrics['coherence_phase_deg']:+.1f}°\n"
                     f"in logical subspace {metrics['logical_probability']:.2%} "
                     f"(concurrence there {metrics['concurrence_in_logical_subspace']:.3f})",
                     fontsize=10)
        axes = row.subplots(1, 2)
        image = _density_heatmap(axes[0], rho.real, labels[mode], "Re ρ", bell_cells)
        _density_heatmap(axes[1], rho.imag, labels[mode], "Im ρ")
        row.colorbar(image, ax=axes, shrink=.8, pad=.03)
    fig.text(.5, .005, "Input (|0⟩_R|g⟩ + |1⟩_R|e⟩)/√2 with an ideal idle reference qubit R; labels R,memory. "
             "Framed: ideal Bell entries (0.5).\nUnconditional, no phase correction; leaked weight counts as error. "
             "Coherence phase = arg ⟨00|ρ|11⟩ (ideal 0°).",
             ha="center", va="bottom", fontsize=8)
    if save:
        output = Path(__file__).with_name("hybrid_entanglement_transfer.png")
        fig.savefig(output, dpi=200)
        np.savez(output.with_suffix(".npz"), **{f"{mode}_{key}": value for mode, metrics in results.items()
                                                 for key, value in metrics.items()})
        print(f"Plot saved to {output}", flush=True)
    return results


def all_figures(save=False):
    """Build the two compact windows before a single blocking show call."""
    jobs = [
        ("Transmon to atom", lambda: main(save=save)),
        ("Atom to transmon", lambda: retrieval_main(save=save)),
    ]
    for index, (name, build) in enumerate(jobs, start=1):
        print(f"Generating figure {index}/{len(jobs)}: {name}", flush=True)
        with progress.scope((index-1)/len(jobs), index/len(jobs), name):
            build()
    count = len(plt.get_fignums())
    print(f"All {count} figures are ready. Close their windows to finish.", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        from hybrid_panel import launch
        launch(backend_path=Path(__file__).resolve())
        raise SystemExit(0)
    from control_study import add_arguments

    parser = argparse.ArgumentParser()
    add_arguments(parser)
    parser.add_argument("--stop-file", help=argparse.SUPPRESS)
    parser.add_argument("--progress", action="store_true", help="Emit structured panel progress.")
    parser.add_argument("--parameter-sweep", action="store_true", help="Sweep one model input and compare write/read fidelities.")
    parser.add_argument("--sweep-parameter", default="PHI_SWAP")
    parser.add_argument("--sweep-start", type=float, default=0.26)
    parser.add_argument("--sweep-stop", type=float, default=0.27)
    parser.add_argument("--sweep-step", type=float, default=0.001)
    parser.add_argument("--sweep-direction", choices=("both", "write", "read"), default="both")
    parser.add_argument("--sweep-point", help=argparse.SUPPRESS)
    parser.add_argument("--simultaneous", action="store_true", help="Transfer with simultaneous transmon/atom/cavity resonance.")
    parser.add_argument("--simultaneous-direction", choices=("write", "read", "both"), default="write")
    parser.add_argument("--tolerance-scan", action="store_true", help="Scan fixed +/- tolerances and show sampled best/worst fidelity.")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--leakage-scan", action="store_true")
    parser.add_argument("--retrieve", action="store_true",
                        help="Store a prepared atomic qubit for STORAGE, then transfer it to the transmon.")
    parser.add_argument("--roundtrip", action="store_true",
                        help="Write, store, then retrieve the same joint state.")
    parser.add_argument("--source", choices=("hyperfine", "rydberg"), default="hyperfine")
    parser.add_argument("--paper-figure", action="store_true", help="Generate a six-panel scientific summary.")
    parser.add_argument("--save", action="store_true",
                        help="Also export plot/data files; disabled by default.")
    parser.add_argument("--no-show", action="store_true",
                        help="Do not open plot windows (for unattended runs).")
    parser.add_argument("--all-figures", action="store_true",
                        help="Generate independent transmon-to-atom and atom-to-transmon windows (default).")
    parser.add_argument("--write-paper-figure", action="store_true",
                        help="Paper-style preparation, dynamics, and write probabilities.")
    parser.add_argument("--run", action="store_true", help="Run figures directly, bypassing the startup panel.")
    parser.add_argument("--config", help="JSON object of parameter overrides.")
    parser.add_argument("--assistant-output", help="Directory for run-specific numerical assistant reports.")
    parser.add_argument("--write-only", action="store_true", help="Only the transmon-to-atom transfer figure.")
    parser.add_argument("--bloch-sphere", action="store_true", help="Fidelity of every pure qubit input on the Bloch sphere.")
    parser.add_argument("--entanglement", action="store_true", help="Transfer half of a Bell pair with an ideal reference qubit.")
    args = parser.parse_args()
    if _OPTICAL_SPEC and (args.paper_figure or args.write_paper_figure or args.leakage_scan):
        parser.error("Isolated three-level summary scans require OPTICAL_SCHEME={}; use --write-only, --retrieve, --roundtrip or --simultaneous for physical optics.")
    if args.stop_file:
        os.environ["HYBRID_STOP_FILE"] = args.stop_file
    progress.enable(args.progress or os.environ.get("HYBRID_SIM_PROGRESS")=="1")
    _ASSISTANT_OUTPUT = args.assistant_output
    selected_modes = sum((args.paper_figure, args.retrieve, args.roundtrip,
                          args.leakage_scan, args.all_figures, args.write_paper_figure, args.write_only, args.bloch_sphere, args.entanglement, args.tolerance_scan, args.simultaneous, args.parameter_sweep, bool(args.sweep_point), bool(args.control_study)))
    if selected_modes > 1:
        parser.error("Choose one figure mode, or use --all-figures.")
    if not args.control_study and any(value is not None for value in (
            args.ratios, args.atomic_couplings, args.protocols, args.duration_scales,
            args.optimization_budget)):
        parser.error("Control study options require --control-study.")
    if args.all_figures and args.check:
        parser.error("--check runs verification separately from --all-figures.")
    if args.control_study and args.check:
        parser.error("--check runs verification separately from --control-study.")
    if not (args.simultaneous or args.control_study):
        diagnostics = derived(_SETTINGS)
        print(f"Pulse-peak detuning (MHz): "
              f"transmon-cavity={diagnostics['transmon_swap_detuning_MHz']:.6g}; "
              f"atom-cavity={diagnostics['atom_swap_detuning_MHz']:.6g}", flush=True)
        print(f"{'Manual' if _SETTINGS['DIRECT_COUPLING'] else 'Calculated'} g_TC / 2pi: {G_TC/TWOPI:.6g} MHz; "
              f"g_AC / 2pi: {G_AC/TWOPI:.6g} MHz", flush=True)
    stopped = False
    try:
        progress.update(0, "Preparing simulation")
        if args.sweep_point:
            from parameter_sweep import evaluate_point, atomic_json
            directions = ("write", "read") if args.sweep_direction == "both" else (args.sweep_direction,)
            atomic_json(args.sweep_point, evaluate_point(sys.modules[__name__], directions))
        elif args.control_study:
            import control_study
            try:
                control_study.run(_SETTINGS, args.control_study, ratios=args.ratios,
                                  atomic_couplings=args.atomic_couplings, protocols=args.protocols,
                                  duration_scales=args.duration_scales,
                                  optimization_budget=args.optimization_budget, save=args.save,
                                  output_directory=_ASSISTANT_OUTPUT)
            except ValueError as exc:
                parser.error(str(exc))
        elif args.parameter_sweep:
            import parameter_sweep
            try:
                parameter_sweep.run(sys.modules[__name__], _SETTINGS,
                                    args.sweep_parameter, args.sweep_start, args.sweep_stop,
                                    args.sweep_step, args.sweep_direction, save=args.save,
                                    output_directory=_ASSISTANT_OUTPUT)
            except ValueError as exc:
                parser.error(str(exc))
        elif args.simultaneous:
            try:
                simultaneous_main(save=args.save, direction=args.simultaneous_direction)
            except ValueError as exc:
                parser.error(str(exc))
        elif args.tolerance_scan:
            import tolerance_scan
            tolerance_scan.run(sys.modules[__name__], _SETTINGS, save=args.save,
                               output_directory=_ASSISTANT_OUTPUT)
        elif args.all_figures or (selected_modes == 0 and not args.check):
            all_figures(save=args.save)
        elif args.write_only:
            main(check=args.check, save=args.save)
        elif args.bloch_sphere:
            bloch_sphere_figure(args.source, save=args.save)
        elif args.entanglement:
            entanglement_figure(args.source, save=args.save)
        elif args.write_paper_figure:
            write_paper_figure(save=args.save, show=False)
        elif args.paper_figure:
            paper_figure(save=args.save, show=False)
        elif args.retrieve or args.roundtrip:
            retrieval_main(args.source, args.roundtrip, args.check, save=args.save)
        elif args.leakage_scan:
            leakage_scan(save=args.save)
        else:
            main(args.check, save=args.save)

        progress.update(1, "Simulation ready", complete=True)
    except stopping.CalculationStopped:
        stopped = True
        stopping.show_available(sys.modules[__name__], _ASSISTANT_OUTPUT)
    if not args.no_show and not args.check:
        # Blocking interactive windows: close the windows to finish the run.
        plt.show(block=True)
    else:
        plt.close("all")

    if stopped:
        raise SystemExit(stopping.STOP_EXIT_CODE)
