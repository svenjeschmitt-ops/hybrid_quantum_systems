"""Zero-DC 69P-68D microwave spectroscopy check, independent of transfer dynamics.

The pi-polarized field is E_peak cos(2 pi f t), with m_j=1/2 throughout.
Use ARC fine-structure energies and both Fourier components of each dipole
coupling. Ignore hyperfine structure, magnetic fields and polarization errors.
Run with the v17 JSON path. Output is a diagnostic, not simulator settings.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import csr_matrix, diags, kron
from scipy.sparse.linalg import eigsh

from rydberg_arc import PairFinder, j_values, DIPOLE_TO_MHZ

P69, D68, D68_NEIGHBOR = (69, 1, 1.5), (68, 2, 2.5), (68, 2, 1.5)


def spectrum(atom, carrier, span, lmax, sidebands):
    lower, upper = P69, D68
    center = lower[0]
    levels = [(n, l, j) for n in range(center-span, center+span+1)
              for l in range(lmax+1) for j in j_values(l)]
    energies = np.array([atom.frequency_MHz(lower, level) for level in levels])
    dipole = np.zeros((len(levels), len(levels)))
    for i, a in enumerate(levels):
        for j, b in enumerate(levels[:i]):
            if abs(a[1]-b[1]) == 1 and abs(a[2]-b[2]) <= 1:
                dipole[i, j] = dipole[j, i] = atom.dipole(a, .5, b, .5, 0)
    m = np.arange(-sidebands, sidebands+1)
    diagonal = (energies + m[:, None]*carrier).ravel()
    links = diags([1., 1.], [-1, 1], shape=(len(m), len(m)))
    drive = kron(links, csr_matrix(dipole), format='csr') * (DIPOLE_TO_MHZ/2)
    # Each dipole step changes l and the photon index by one.
    parity = (np.array([a[1] for a in levels]) + m[:, None]).ravel() % 2
    branches = []
    for level in (lower, upper):
        mask = parity == level[1] % 2
        target = len(levels)*sidebands + levels.index(level)
        seed = (np.arange(len(mask))[mask] == target).astype(float)
        branches.append((mask, seed, diags(diagonal[mask]-diagonal[target]), drive[mask][:, mask]))

    def evaluate(field):
        shifts = []
        populations = []
        for mask, seed, static, coupling in branches:
            values, vectors = eigsh(static + field*coupling, k=6, sigma=-.001,
                                    v0=seed, tol=1e-11)
            index = np.argmax(abs(seed @ vectors))
            if abs(seed @ vectors[:, index])**2 < .5:
                raise ValueError("Bare-state branch ambiguous near resonance")
            shifts.append(float(values[index]))
            weights = np.zeros(len(mask))
            weights[mask] = vectors[:, index]**2
            populations.append(weights.reshape(len(m), -1).sum(axis=0))
        transition = float(energies[levels.index(upper)] + shifts[1] - shifts[0])
        return dict(peak_V_per_m=float(field), transition_MHz=transition,
                    P_shift_MHz=shifts[0], D5_shift_MHz=shifts[1],
                    P_other_pct=float(100*(1-populations[0][levels.index(lower)])),
                    D5_other_pct=float(100*(1-populations[1][levels.index(upper)])),
                    P_to_D3_pct=float(100*populations[0][levels.index(D68_NEIGHBOR)]))
    return evaluate


def check(config):
    if not (config['DRESS_ENABLED'] and config['E_PARK'] == config['E_SWAP'] == 0):
        raise ValueError("Expected zero-DC microwave dressing")
    atom = PairFinder()
    if abs(atom.frequency_MHz(P69, D68) - config['F_A_ZERO']) > .1:
        raise ValueError("Expected the 69P-68D pair")
    per_field = abs(atom.dipole(P69, .5, D68, .5, 0))*DIPOLE_TO_MHZ
    field = config.get('DRESS_FIELD_V_PER_M')
    if field is None:
        field = config['DRESS_RABI_MHZ']/per_field
    result = dict(carrier_MHz=config['DRESS_FREQ_MHZ'], cavity_MHz=config['FC'],
                  polarization='pi', mj=.5, convergence=[])
    for span, lmax, bands in [(3, 3, 2), (5, 4, 3), (8, 5, 4)]:
        evaluate = spectrum(atom, config['DRESS_FREQ_MHZ'], span, lmax, bands)
        result['convergence'].append(dict(n_span=span, lmax=lmax, sidebands=bands,
                                          **evaluate(field)))
    tuned = brentq(lambda e: evaluate(e)['transition_MHz']-config['FC'], .5*field, 1.5*field)
    result['resonance'] = dict(**evaluate(tuned), P_D5_Rabi_MHz=float(tuned*per_field))
    # Match the trace and splitting of the Floquet branches. Remove the
    # explicit two-state Rabi coupling before fitting diagonal corrections.
    rabi = tuned*per_field
    splitting = config['FC'] - config['DRESS_FREQ_MHZ']
    delta = np.copysign(np.sqrt(splitting**2 - rabi**2), splitting)
    diff = delta - (config['F_A_ZERO'] - config['DRESS_FREQ_MHZ'])
    total = result['resonance']['P_shift_MHz'] + result['resonance']['D5_shift_MHz']
    result['direct_calibration'] = dict(DRESS_FIELD_V_PER_M=float(tuned),
        DRESS_EXTRA_R0=float((total-diff)/(2*rabi**2)),
        DRESS_EXTRA_R1=float((total+diff)/(2*rabi**2)))
    result['amplitude_sensitivity'] = [evaluate(tuned*r) for r in (.99, 1.01)]
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    print(json.dumps(check(json.loads(parser.parse_args().config.read_text())), indent=2))
