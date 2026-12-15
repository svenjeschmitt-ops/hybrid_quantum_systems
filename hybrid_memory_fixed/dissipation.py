"""Standard lifetime and pure-dephasing collapse operators."""

def collapse_operators(b, flux, field, optical0, optical1):
    """Construct the standard lifetime and pure-dephasing channels."""
    import numpy as np
    ops = [np.sqrt(1/b.T1_T)*b.sm, np.sqrt(1/b.T1_C)*b.a]
    # Rydberg levels decay out of the qubit space: r1 -> r0 is negligible
    # (about 0.5% of 81P3/2 decay at 4 K, from ARC), so every channel ends in lost.
    decays = (('r0', 'lost', b.TAU_R0), ('r1', 'lost', b.TAU_R1),
              ('wrong', 'lost', b.TAU_WRONG))
    if getattr(b, 'DRESSED', False):
        decays += (('dress', 'lost', b._SETTINGS['TAU_DRESS']),)
    for source, target, lifetime in decays:
        ops.append(np.sqrt(1/lifetime)*b.A(b.ATOM_STATES[target], b.ATOM_STATES[source]))
    ops.extend([np.sqrt(1/(2*b.TPHI_T))*b.Zt,
                np.sqrt(1/(2*b.TPHI_R))*b.Zr,
                np.sqrt(1/(2*b.TPHI_H))*b.Zh])
    return ops


def snapshot(operators, time):
    """Freeze time-dependent channels at parked controls for constant propagation."""
    import qutip as qt
    return [op(time) if isinstance(op, qt.QobjEvo) else op for op in operators]
