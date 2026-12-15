"""Effective optical pulses with independently calibrated transition strengths."""
import numpy as np


def optical_detuning(config, arm):
    """Laser minus atomic transition (MHz) at the field where the pulse runs."""
    return config[f'OPTICAL_DETUNING_{arm}']


def build_optics(b, pulses, nominal_field, *, phase=0.0):
    """Build drives at the nominal laser-on field with a phase in radians."""
    import qutip as qt
    h = qt.QobjEvo(0*b.Pr0)
    for arm, interval in pulses:
        reference = b.TWOPI*(b.atomic_energy_MHz(f'r{arm}', nominal_field, offsets=False, dressed=True)
                              + optical_detuning(b._SETTINGS, arm))
        transition = b.Bprep if arm == 0 else b.Bmap1.dag()
        def coefficient(t, window=interval, carrier=reference, index=arm):
            return .5*b.optical_envelope(t, *window, arm=index)*np.exp(
                -1j*(carrier*(t-window[0]) + phase))
        drive = qt.QobjEvo([transition, coefficient])
        h += drive+drive.dag()
    return h, []
