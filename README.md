# hybrid_quantum_systems

## Rb-87 at 6616 MHz

Launch [Open_v20.command](Open_v20.command) or load the [v20 settings](setup_v20_6616MHz_microwave_amplitude.json).
In **Microwave dressing**, enter the peak external microwave field at the atom along the transition polarization in V/m.
The panel computes Ωd/(2π) = |d₀₁| Eₚₖ / h using the transition dipole under **Couplings**.
At 1.72 V/m and 2953.7 e a₀ the readout shows approximately 65 MHz. The carrier is 6386 MHz.
Older direct-drive files convert their saved Rabi frequency to an equivalent field on load.

### Earlier v17 calibration

Use **Load settings** in the updated panel to open
[the v17 preset](setup_v17_rb87_69P32_68D52_direct_6616MHz_zero_dc.json).
This preset uses zero DC field, continuous microwave dressing and always-on cavity couplings.

| Model state | Physical assignment | Optical control |
| --- | --- | --- |
| r0 | 69P3/2 | Direct UV excitation from 5S1/2, approximately 297.037 nm |
| r1 | 68D5/2 | Effective mapping to the other ground hyperfine state |
| wrong | 69P1/2 | Off-resonant coupling during UV pulses |

The upper mapping is an effective optical pulse. A physical implementation needs a separate route such as a two-photon transition. The simulation does not include intermediate-state scattering. The UV wavelength is a bare fine-structure estimate.

The 6407.675486 MHz microwave dresses the same transition as the cavity. The carrier is 200 MHz below the bare line. The calibration assumes pi polarization and m_j = 1/2. ARC lifetimes use 4 K. To recompute the independent Floquet spectrum, run

```sh
python hybrid_memory_fixed/rb87_auxiliary_check.py setup_v17_rb87_69P32_68D52_direct_6616MHz_zero_dc.json
```

The transfer solver includes the direct drive explicitly. The two DRESS_EXTRA coefficients add diagonal energy corrections in MHz proportional to the squared Rabi frequency in MHz. They reproduce both Floquet energies at the calibrated point. Recompute them if the carrier or state pair changes. Older presets default to zero correction. The transfer model omits explicit dynamics of the additional Floquet levels, polarization imperfections and microwave leakage into the resonator.

[Write controls](output/v17_write.png) · [Read controls](output/v17_read.png) · [Spectroscopy](output/v17_floquet_check.json) · [Simulated joint fidelities](output/v17_fidelity.csv)
