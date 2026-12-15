import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from atomic_model import AtomicModel
from hybrid_settings import DEFAULTS, derived, validate
from parameter_sweep import sweep_configs

# Rb-87 81S1/2 -> 81P3/2 (values from rydberg_arc.py).
PAIR = dict(FC=6616.0, F_A_ZERO=6757.3135, K_R0=-720.1404663747509,
            K_R1=-5907.60402191341, E_SWAP=0.0)
# Saved settings of the removed auxiliary-level model.
AUXILIARY = dict(DRESS_ENABLED=1, DRESS_DIRECT=0, DRESS_UPPER=1, DRESS_RABI_MHZ=468.5814,
                 DRESS_FREQ_MHZ=3016.4088, DRESS_SPLIT_MHZ=4016.4088, K_DRESS=1000.0, TAU_DRESS=521.0)


class MicrowaveDressingTests(unittest.TestCase):
    def test_disabled_dressing_leaves_levels_and_transition_unchanged(self):
        config = validate({**DEFAULTS, **PAIR})
        atom = AtomicModel(config)
        fields = np.linspace(0, .2, 5)
        bare = config['F_A_ZERO'] + (config['K_R1']-config['K_R0'])*fields**2
        np.testing.assert_allclose(atom.transition(fields), bare)

    def test_enabled_auxiliary_settings_are_rejected(self):
        without_mode = {k: v for k, v in AUXILIARY.items() if k != 'DRESS_DIRECT'}
        for saved in (AUXILIARY, without_mode):
            with self.assertRaisesRegex(ValueError, 'auxiliary'):
                validate({**PAIR, **saved})

    def test_disabled_auxiliary_settings_load_without_their_drive(self):
        config = validate({**PAIR, **AUXILIARY, 'DRESS_ENABLED': 0})
        self.assertEqual(config, validate(PAIR))
        self.assertEqual(config['DRESS_RABI_MHZ'], 0)

    def test_auxiliary_values_in_direct_files_are_ignored(self):
        direct = {**PAIR, 'DRESS_ENABLED': 1, 'DRESS_RABI_MHZ': 50., 'DRESS_FREQ_MHZ': 6400.}
        self.assertEqual(validate({**AUXILIARY, **direct, 'DRESS_DIRECT': 1}), validate(direct))


# Microwave on the memory transition itself, 141 MHz below f_A(0).
DIRECT = dict(DRESS_ENABLED=1, DRESS_RABI_MHZ=50.0, DRESS_FREQ_MHZ=6400.0)


def load_backend(settings):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'settings.json'
        path.write_text(json.dumps(settings))
        spec = importlib.util.spec_from_file_location(
            'dressing_test_backend', Path(__file__).with_name('backend.py'))
        b = importlib.util.module_from_spec(spec)
        with patch.object(sys, 'argv', ['backend.py', '--config', str(path)]):
            spec.loader.exec_module(b)
    return b


class DirectMicrowaveDressingTests(unittest.TestCase):
    def config(self, **overrides):
        return validate({**DEFAULTS, **PAIR, **DIRECT, **overrides})

    def test_peak_field_determines_direct_drive(self):
        config = self.config(DRESS_FIELD_V_PER_M=1.72, D_01_EA0=2953.7, DIPOLE_ALIGNMENT=0.5)
        self.assertAlmostEqual(config['DRESS_RABI_MHZ'], 65.0055335, places=5)
        points = sweep_configs(config, 'DRESS_FIELD_V_PER_M', 0, 1.72, 0.86)
        np.testing.assert_allclose([p['DRESS_RABI_MHZ'] for p in points], [0, 32.50276675, 65.0055335])
        with self.assertRaises(ValueError):
            self.config(DRESS_FIELD_V_PER_M=-1)
        with self.assertRaises(ValueError):
            sweep_configs(config, 'DRESS_RABI_MHZ', 0, 2, 1)

    def test_legacy_direct_drive_round_trip(self):
        config = self.config(DRESS_RABI_MHZ=65, D_01_EA0=2953.7)
        self.assertAlmostEqual(config['DRESS_FIELD_V_PER_M'], 1.71985359)
        del config['DRESS_RABI_MHZ']
        self.assertAlmostEqual(validate(config)['DRESS_RABI_MHZ'], 65)

    def test_69p_68d_calibration_matches_floquet_branches(self):
        path = Path(__file__).resolve().parent.parent / 'setup_v17_rb87_69P32_68D52_direct_6616MHz_zero_dc.json'
        settings = validate(json.loads(path.read_text()))
        self.assertEqual((settings['FC'], settings['E_PARK'], settings['E_SWAP']), (6616., 0., 0.))
        atom = AtomicModel(settings)
        self.assertTrue(atom.microwave)
        # Independent ARC Floquet calculation at 6407.6754856 MHz, pi polarization.
        self.assertAlmostEqual(atom.dressed_energy('r0', 0.), -4.75684182, places=6)
        self.assertAlmostEqual(atom.dressed_energy('r1', 0.) - settings['F_A_ZERO'], 3.56767256, places=6)
        self.assertAlmostEqual(derived(settings)['atom_swap_detuning_MHz'], 0., places=8)
        for off in ({'DRESS_ENABLED': 0}, {'DRESS_RABI_MHZ': 0.}):
            self.assertAlmostEqual(AtomicModel({**settings, **off}).transition(0.), settings['F_A_ZERO'])

    def test_direct_corrections_scale_quadratically(self):
        config = self.config(DRESS_EXTRA_R0=1e-4, DRESS_EXTRA_R1=-3e-4)
        atom = AtomicModel(config)
        self.assertAlmostEqual(atom.energy('r0', 0.), .25)
        self.assertAlmostEqual(atom.energy('r1', 0.), config['F_A_ZERO'] - .75)
        off = AtomicModel({**config, 'DRESS_ENABLED': 0})
        self.assertEqual(off.energy('r0', 0.), 0.)
        self.assertEqual(off.energy('r1', 0.), config['F_A_ZERO'])

    def test_direct_energies_match_two_level_diagonalisation(self):
        config = self.config()
        atom = AtomicModel(config)
        rabi, f_mw = config['DRESS_RABI_MHZ'], config['DRESS_FREQ_MHZ']
        for field in (0., .1, .15, .2):
            low, high = atom.energy('r0', field), atom.energy('r1', field)
            delta = high - low - f_mw
            # Microwave frame: r0 at 0, r1 at Delta.
            eigen = np.linalg.eigvalsh([[0., rabi/2], [rabi/2, delta]])
            r1_like = eigen[np.argmin(abs(eigen-delta))]
            r0_like = eigen[np.argmin(abs(eigen))]
            self.assertAlmostEqual(float(atom.dressed_energy('r1', field)) - high, r1_like - delta, places=9)
            self.assertAlmostEqual(float(atom.dressed_energy('r0', field)) - low, r0_like, places=9)
            self.assertAlmostEqual(float(atom.transition(field)), f_mw + r1_like - r0_like, places=9)

    def test_direct_resonance_is_found(self):
        config = self.config()
        atom = AtomicModel(config)
        field = atom.resonance(0.15)
        self.assertAlmostEqual(float(atom.transition(field)), config['FC'], places=6)
        self.assertGreater(float(atom.dressing_admixture(field)), 0.)

    def test_autler_townes_gap_is_not_a_resonance(self):
        # f_mw 4 MHz above the cavity with Omega/2pi = 20 MHz: both dressed
        # lines stay at least 20 MHz from f_c, only the jump at Delta = 0 crosses it.
        atom = AtomicModel(self.config(DRESS_FREQ_MHZ=6620.0, DRESS_RABI_MHZ=20.0))
        with self.assertRaises(ValueError):
            atom.resonance(0.15)

    def test_backend_drives_r0_r1_in_cavity_frame(self):
        b = load_backend({**PAIR, **DIRECT})
        self.assertEqual(b.NA, 6)
        qt = b.qt
        h = qt.QobjEvo(b.dressing_terms(lambda t: 0.))
        lower = qt.tensor(b.g, qt.basis(b.NC, 0), b.r0)
        upper = qt.tensor(b.g, qt.basis(b.NC, 0), b.r1)
        t = 0.0123
        expected = np.pi*DIRECT['DRESS_RABI_MHZ']*np.exp(-2j*np.pi*(DIRECT['DRESS_FREQ_MHZ']-PAIR['FC'])*t)
        self.assertAlmostEqual(complex(h(t).matrix_element(upper.dag(), lower)), expected, places=9)
        self.assertTrue(h(t).isherm)


class DressedStorageAndReadTests(unittest.TestCase):
    """Storage, read clock and Rydberg inputs change only with dressing on."""

    @classmethod
    def setUpClass(cls):
        # 0.33 us storage: 16.5 microwave periods, so the remainder path runs.
        resonance = AtomicModel(validate({**DEFAULTS, **PAIR, **DIRECT})).resonance(0.15)
        cls.direct = load_backend({**PAIR, **DIRECT, 'E_SWAP': resonance, 'STORAGE': .33})
        cls.bare = load_backend({**PAIR, 'E_SWAP': 0.1003, 'STORAGE': .33})

    def test_periodic_storage_matches_time_dependent_integration(self):
        b = self.direct
        qt = b.qt
        self.assertIsInstance(b.storage_solver(), b.RotatingFrameSolver)
        rho = qt.tensor(b.g, qt.basis(b.NC, 0), (b.r0 + b.r1 + b.h0).unit()).proj()
        held = b.hold_memory(rho)
        exact = qt.mesolve(b.H, rho, [b.MAP[1], b.MAP[1] + b.STORAGE], c_ops=b.parked_c_ops(),
                           options={'atol': 1e-11, 'rtol': 1e-9, 'max_step': b.MAX_STEP,
                                    'nsteps': 10**7}).states[-1]
        self.assertLess((held - exact).norm("tr"), 1e-5)

    def test_dressed_rydberg_input_is_stationary_in_storage(self):
        b = self.direct
        qt = b.qt
        initial = b.retrieval_initial(1, 1j, 'rydberg')
        kets = b.dressed_rydberg_kets(b.electric_field(b.MAP[1]), b.MAP[1])
        self.assertGreater(abs(complex((initial.dag() * qt.tensor(b.g, qt.basis(b.NC, 0), kets[0])))), .7)
        held = b.hold_memory(initial, noisy=False)
        later = b.dressed_rydberg_kets(b.electric_field(b.MAP[1]), b.read_microwave_offset())
        for ket in later:
            projector = qt.tensor(b.g, qt.basis(b.NC, 0), ket).proj()
            # Weak cavity coupling during storage moves a few 1e-3 out of the dressed state.
            self.assertAlmostEqual(float(np.real(qt.expect(projector, held))), .5, delta=.01)

    def test_read_microwave_continues_from_storage(self):
        b = self.direct
        offset = b.read_microwave_offset()
        self.assertAlmostEqual(offset, b.MAP[1] + b.STORAGE)
        read_drive = b.dressing_terms(lambda t: 0., offset)[0][1]
        self.assertAlmostEqual(read_drive(.0123), b.direct_dressing_coefficient(.0123 + offset))

    def test_undressed_model_is_unchanged(self):
        b = self.bare
        self.assertIsInstance(b.storage_solver(), b.ParkedSolver)
        self.assertEqual(b.dressing_terms(lambda t: 0., 1.), [])
        expected = b.qt.tensor(b.g, b.qt.basis(b.NC, 0), (b.r0 + b.r1).unit())
        self.assertLess((b.retrieval_initial(1, 1, 'rydberg') - expected).norm(), 1e-12)


if __name__ == '__main__':
    unittest.main()
