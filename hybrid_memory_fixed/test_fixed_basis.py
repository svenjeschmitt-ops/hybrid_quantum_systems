"""Fixed simulation basis, resonant transmon drive, and settings compatibility."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import qutip as qt

import backend as b
from hybrid_settings import FIELDS, validate
from pulse_preview import control_preview
import simultaneous_coupling


class FixedBasisTests(unittest.TestCase):
    def test_dimensions_and_controls(self):
        keys = {row[1] for row in FIELDS}
        self.assertIn('NC', keys)
        self.assertNotIn('NT', keys)
        self.assertNotIn('RYDBERG_MANIFOLD', keys)
        self.assertEqual((b.NT, b.NC, b.NA), (3, 3, 6))
        self.assertEqual(set(b.ATOM_STATES), {'h0', 'h1', 'r0', 'r1', 'lost', 'wrong'})
        ground, excited, higher = (qt.tensor(level, qt.basis(b.NC, 0), b.h0)
                                   for level in (b.g, b.e, b.f))
        self.assertEqual([qt.expect(b.Ptransmon_leakage, state)
                          for state in (ground, excited, higher)], [0, 0, 1])
        self.assertAlmostEqual(qt.expect(b.H_anharm, higher), -b.TWOPI*b.EC)
        self.assertAlmostEqual(excited.overlap(b.sm * higher), 2**0.5)

    def test_legacy_settings_are_not_silently_discarded(self):
        self.assertEqual(validate({'NC': 2, 'NT': 2, 'RYDBERG_MANIFOLD': []}),
                         validate({'NC': 2}))
        self.assertEqual(validate({'NC': '5'})['NC'], 5)
        self.assertEqual(validate({'NT': 3}), validate({}))
        for invalid in (1, 2.5):
            with self.subTest(NC=invalid), self.assertRaisesRegex(ValueError, 'integer of at least 2'):
                validate({'NC': invalid})
        with self.assertRaisesRegex(ValueError, 'exactly 3 transmon levels'):
            validate({'NT': 4})
        with self.assertRaisesRegex(ValueError, 'Additional Rydberg levels'):
            validate({'RYDBERG_MANIFOLD': [{'label': 'extra'}]})

    def test_logical_write_and_read_do_not_populate_higher_fock_states(self):
        _, write = b.simulate(0, 1, noisy=False, include_storage=False)
        _, read, *_ = b.evolve_read(b.retrieval_initial(0, 1), noisy=False)
        for states in (write, read):
            self.assertEqual(states[-1].dims, [[3, 3, 6], [1]])
            self.assertAlmostEqual(states[-1].norm(), 1, places=6)
            self.assertLess(max(qt.expect(b.Ptransmon_leakage, states)), 1e-10)
            metrics = b.multilevel_metrics(states)
            self.assertGreater(max(metrics['cavity_level_1']), 0.1)
            self.assertLess(max(metrics['cavity_multiphoton_population']), 1e-10)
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

    def test_legacy_cavity_overrides_load_as_one_harmonic_frequency(self):
        settings = {"NC": 5, "FC": 5000, "CAVITY_TRANSITIONS_MHZ": [4950, None, 4900]}
        with self.assertWarnsRegex(UserWarning, "All cavity transitions now use FC"):
            config = validate(settings)
        self.assertEqual(config, validate({"NC": 5, "FC": 5000}))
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

        _, states, *_ = driven.evolve_read(driven.retrieval_initial(0, 1), noisy=False)
        self.assertLess(max(qt.expect(driven.Ptransmon_leakage, states)), 1e-10)

        times, states, _ = simultaneous_coupling.simulate(driven, 0, 1, noisy=False, include_storage=False)
        self.assertGreater(qt.expect(driven.Ptransmon_leakage, states[list(times).index(prep_end)]), .98)


if __name__ == '__main__':
    unittest.main()
