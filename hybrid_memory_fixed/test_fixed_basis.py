"""Fixed simulation basis, resonant transmon drive, and settings compatibility."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import qutip as qt

import backend as b
from hybrid_settings import FIELDS, validate
from pulse_preview import control_preview
import simultaneous_coupling


class FixedBasisTests(unittest.TestCase):
    def test_reduced_basis_keeps_atomic_loss_and_excludes_higher_levels(self):
        with self.assertRaisesRegex(ValueError, "preparation drive requires the full Hilbert basis"):
            validate({"REDUCED_BASIS": 1, "OMEGA_EF": 100})

        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "reduced.json"
            config.write_text(json.dumps({"REDUCED_BASIS": 1}), encoding="utf-8")
            spec = importlib.util.spec_from_file_location("reduced_backend", b.__file__)
            reduced = importlib.util.module_from_spec(spec)
            with patch.object(sys, "argv", [b.__file__, "--config", str(config)]):
                spec.loader.exec_module(reduced)

        self.assertEqual(reduced.Pe.dims[0], [2, 2, 6])
        self.assertIn("2 × 2 × 6", reduced.HILBERT_BASIS_LABEL)
        self.assertEqual(reduced.Plost.tr(), 4)
        _, states = reduced.simulate(0, 1, noisy=True, include_storage=False)
        self.assertAlmostEqual(states[-1].tr(), 1)
        metrics = reduced.multilevel_metrics(states)
        self.assertNotIn("transmon_level_2", metrics)
        self.assertNotIn("cavity_level_2", metrics)

    def test_dimensions_and_controls(self):
        keys = {row[1] for row in FIELDS}
        self.assertNotIn('NC', keys)
        self.assertNotIn('NT', keys)
        self.assertNotIn('RYDBERG_MANIFOLD', keys)
        self.assertEqual((b.NT, b.NC, b.NA), (3, 3, 7))
        self.assertEqual(set(b.ATOM_STATES), {'h0', 'h1', 'r0', 'r1', 'r2', 'lost', 'wrong'})
        ground, excited, higher = (qt.tensor(level, qt.basis(b.NC, 0), b.h0)
                                   for level in (b.g, b.e, b.f))
        self.assertEqual([qt.expect(b.Ptransmon_leakage, state)
                          for state in (ground, excited, higher)], [0, 0, 1])
        self.assertAlmostEqual(qt.expect(b.H_anharm, higher), -b.TWOPI*b.EC)
        self.assertAlmostEqual(excited.overlap(b.sm * higher), 2**0.5)

    def test_legacy_settings_are_not_silently_discarded(self):
        self.assertEqual(validate({'NC': 3, 'NT': 2, 'RYDBERG_MANIFOLD': []}), validate({}))
        for old_count in (2, '5'):
            with self.subTest(NC=old_count), self.assertWarnsRegex(UserWarning, 'exactly three Fock states'):
                self.assertEqual(validate({'NC': old_count}), validate({}))
        self.assertEqual(validate({'NT': 3}), validate({}))
        for invalid in (1, 2.5):
            with self.subTest(NC=invalid), self.assertRaisesRegex(ValueError, 'Invalid legacy cavity level count'):
                validate({'NC': invalid})
        with self.assertRaisesRegex(ValueError, 'exactly 3 transmon levels'):
            validate({'NT': 4})
        with self.assertRaisesRegex(ValueError, 'Additional Rydberg levels'):
            validate({'RYDBERG_MANIFOLD': [{'label': 'extra'}]})

    def test_logical_write_and_read_do_not_populate_higher_fock_states(self):
        _, write = b.simulate(0, 1, noisy=False, include_storage=False)
        _, read, *_ = b.evolve_read(b.retrieval_initial(0, 1), noisy=False)
        for states in (write, read):
            self.assertEqual(states[-1].dims, [[3, 3, 7], [1]])
            self.assertAlmostEqual(states[-1].norm(), 1, places=6)
            self.assertLess(max(qt.expect(b.Ptransmon_leakage, states)), 1e-10)
            metrics = b.multilevel_metrics(states)
            self.assertGreater(max(metrics['cavity_level_1']), 0.1)
            self.assertLess(max(metrics['cavity_multiphoton_population']), 1e-10)
            self.assertLess(max(metrics['atom_rydberg_r2']), 1e-10)
        self.assertGreaterEqual(qt.expect(b.Pwrong, write[-1]), 0)

    def test_cavity_ladder_and_population_diagnostics(self):
        one, two = (qt.tensor(b.g, qt.basis(b.NC, j), b.r0) for j in (1, 2))
        self.assertAlmostEqual(one.overlap(b.a * two), 2**0.5)
        initial = qt.tensor(b.e, qt.basis(b.NC, 1), b.r0)
        self.assertAlmostEqual(two.overlap(b.H_coupling * initial), b.G_TC * 2**0.5)
        rho = .7 * one.proj() + .3 * two.proj()
        metrics = b.multilevel_summary(rho)
        self.assertAlmostEqual(metrics['cavity_level_2']['final'], .3)
        self.assertAlmostEqual(metrics['cavity_multiphoton_population']['final'], .3)

    def test_two_photon_rydberg_ladder_and_decay(self):
        initial, middle, target = (qt.tensor(b.g, qt.basis(b.NC, photons), atom)
                                   for photons, atom in ((2, b.r0), (1, b.r1), (0, b.r2)))
        self.assertAlmostEqual(middle.overlap(b.H_AC * initial), b.G_AC * 2**0.5)
        self.assertAlmostEqual(target.overlap(b.H_AC * middle), b.G_R12)
        self.assertAlmostEqual(target.overlap(b.H(0) * middle), b.G_R12)
        h_read, *_ = b.retrieval_model()
        self.assertAlmostEqual(target.overlap(h_read(0) * middle), b.G_R12)
        self.assertAlmostEqual(target.overlap(b.transfer_couplings('write', .01)[1][0] * middle),
                               b.G_R12)

        resonance = np.hypot(2**0.5*b.G_AC, b.G_R12)
        result = qt.sesolve(b.H_AC, initial, [0, np.pi/resonance], e_ops=[b.Pr2])
        self.assertGreater(result.expect[0][-1], .8)
        self.assertEqual(b.multilevel_summary(target)['atom_rydberg_r2']['final'], 1)

        decay_target = qt.tensor(b.g, qt.basis(b.NC, 0), b.r1)
        generator = qt.liouvillian(0*b.H_AC, b.C_OPS)
        self.assertAlmostEqual(qt.expect(decay_target.proj(), generator(target.proj())), 1/b.TAU_R2)

    def test_legacy_cavity_overrides_load_as_one_harmonic_frequency(self):
        settings = {"NC": 3, "FC": 5000, "CAVITY_TRANSITIONS_MHZ": [4950, None, 4900]}
        with self.assertWarnsRegex(UserWarning, "All cavity transitions now use FC"):
            config = validate(settings)
        self.assertEqual(config, validate({"FC": 5000}))
        self.assertEqual(validate({"CAVITY_TRANSITIONS_MHZ": []}), validate({}))

    def test_resonant_write_pulse_populates_f(self):
        settings = {'OMEGA_EF': 100}
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / 'settings.json'
            config.write_text(json.dumps(settings), encoding='utf-8')
            spec = importlib.util.spec_from_file_location('driven_backend', b.__file__)
            driven = importlib.util.module_from_spec(spec)
            with patch.object(sys, 'argv', [b.__file__, '--config', str(config)]):
                spec.loader.exec_module(driven)

        prep_end = driven.PREP[1]
        preview_times = [0, prep_end/2, prep_end]
        self.assertEqual(control_preview(settings, 'write', preview_times)['transmon_ef'],
                         [0, 100, 0])
        self.assertEqual(control_preview(settings, 'read', preview_times)['transmon_ef'],
                         [0, 0, 0])
        # Exercise the write Hamiltonian rebuild used after timing changes.
        driven.configure_write_atom_start(driven.AC[0], honor_tc=True)
        times, states = driven.simulate(0, 1, noisy=True, include_storage=False)
        metrics = driven.multilevel_metrics(states)
        population = metrics['transmon_level_2']
        self.assertGreater(population[list(times).index(prep_end)], .98)
        self.assertGreater(max(metrics['cavity_level_2']), 1e-6)
        self.assertGreater(max(metrics['atom_rydberg_r2']), 1e-6)

        _, states, *_ = driven.evolve_read(driven.retrieval_initial(0, 1), noisy=False)
        self.assertLess(max(qt.expect(driven.Ptransmon_leakage, states)), 1e-10)

        times, states, _ = simultaneous_coupling.simulate(driven, 0, 1, noisy=False, include_storage=False)
        self.assertGreater(qt.expect(driven.Ptransmon_leakage, states[list(times).index(prep_end)]), .98)


if __name__ == '__main__':
    unittest.main()
