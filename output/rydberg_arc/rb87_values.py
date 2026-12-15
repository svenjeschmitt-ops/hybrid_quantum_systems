"""Regenerate rb87_values.json using the ARC installation in this interpreter."""
from importlib.metadata import version
from pathlib import Path
import json
from arc import Rubidium87

atom = Rubidium87(preferQuantumDefects=True)
s, p = (81, 0, .5), (81, 1, 1.5)
aux = [(79, 2, 2.5), (80, 2, 1.5), (80, 2, 2.5), (81, 2, 2.5), (82, 0, .5)]
def name(a):
    n, l, j = a
    return f"{n}{'SPD'[l]}{int(2*j)}/2"

data = dict(ARC_version=version('ARC-Alkali-Rydberg-Calculator'), isotope='Rb-87',
            preferQuantumDefects=True, mj_initial=.5, mj_final=.5, q=0,
            frequency_convention='(E_final - E_initial)/h', states={}, transitions=[])
for a,b in [(s,p)]+[(p,b) for b in aux]:
    data['transitions'].append(dict(initial=name(a), final=name(b),
        frequency_Hz=float(atom.getTransitionFrequency(*a,*b)),
        dipole_ea0=float(atom.getDipoleMatrixElement(*a,.5,*b,.5,0))))
for a in [s,p,*aux]:
    limit=a[0]+15
    data['states'][name(a)]=dict(energy_eV=float(atom.getEnergy(*a)), includeLevelsUpTo=limit,
        lifetime_4K_us=float(atom.getStateLifetime(*a,temperature=4,includeLevelsUpTo=limit)*1e6),
        lifetime_0K_us=float(atom.getStateLifetime(*a,temperature=0,includeLevelsUpTo=limit)*1e6))
path=Path(__file__).with_suffix('.json')
path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
print(path.read_text())
