"""Regression checks for control-study planning, rankings and endpoint scores."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import qutip as qt

from assistant_search import load_backend
from control_study import (STATE_LABELS, classify_regimes, evaluate, optimize_pulses,
                           pareto_frontier, pulse_search_space, study_points)
from hybrid_settings import coupling_strengths, validate


class ControlStudyTests(unittest.TestCase):
    def test_ratio_grid_fixes_couplings_and_preserves_noise_and_switch_configuration(self):
        c = validate({'CONSTANT_FIELD': 1, 'COUPLING_SWITCH_MODE': 'manual',
                      'WRITE_COUPLING_START_NS': 12, 'T1_T': 83, 'STORAGE': .2})
        points = study_points(c, 'ratio', ratios=[2, .5], atomic_couplings=[8, 12])
        self.assertEqual([(p['coupling_ratio'], p['g_ac_MHz']) for p in points],
                         [(.5, 8), (2, 8), (.5, 12), (2, 12)])
        for point in points:
            settings = point['settings']
            coupling = coupling_strengths(settings)
            self.assertEqual(coupling['atom_coupling_MHz'], point['g_ac_MHz'])
            self.assertEqual(coupling['transmon_coupling_MHz'], point['g_tc_MHz'])
            for key in ('COUPLING_SWITCH_MODE', 'WRITE_COUPLING_START_NS', 'T1_T', 'STORAGE'):
                self.assertEqual(settings[key], c[key])

    def test_regime_retains_ties_and_uses_best_of_each_protocol(self):
        rows = [{'coupling_ratio': ratio, 'g_ac_MHz': 10, 'protocol': protocol, 'score': score}
                for ratio, protocol, score in [(1, 'pulsed', .7), (1, 'pulsed', .8),
                                               (1, 'constant-flux', .7999999),
                                               (2, 'pulsed', .7), (2, 'constant-flux', .8)]]
        tied, winner = classify_regimes(rows)
        self.assertEqual(tied['winners'], ['pulsed', 'constant-flux'])
        self.assertEqual(tied['protocol_scores']['pulsed'], .8)
        self.assertEqual(winner['winners'], ['constant-flux'])
        self.assertAlmostEqual(winner['fidelity_margin'], .1)

    def test_pareto_removes_slower_equal_and_same_time_lower_scores(self):
        rows = [dict(transfer_us=t, score=f) for t, f in
                [(4, .9), (1, .6), (3, .6), (1, .5), (2, .8), (2, .8), (7, .95)]]
        self.assertEqual(pareto_frontier(rows), [1, 4, 5, 0, 6])

    def test_joint_optimizer_tests_multiple_controls_and_preserves_baseline(self):
        config = study_points({}, 'optimize')[0]['settings']
        trials = []

        def evaluator(settings, protocol):
            trials.append(settings)
            return dict(score=1 if settings == config else .5, transfer_us=.5)

        baseline, best, record = optimize_pulses(config, 'configured', 4, evaluator)
        self.assertEqual(len(trials), 4)
        self.assertEqual(best, baseline)
        self.assertEqual(best['settings'], config)
        self.assertEqual(len(record['trials']), 4)
        for settings in trials[1:]:
            self.assertGreater(sum(settings[k] != config[k] for k in record['bounds']), 1)
            self.assertEqual(coupling_strengths(settings), coupling_strengths(config))
            self.assertEqual(settings['PULSE_SHAPES'], config['PULSE_SHAPES'])
        constant_keys = pulse_search_space(validate({'CONSTANT_FIELD': 1}), 'configured')
        self.assertNotIn('V_SWAP', constant_keys)
        self.assertNotIn('AC_PULSE_SCALE', constant_keys)

    def test_endpoint_matches_direct_cardinal_simulations_with_storage(self):
        c = validate({'STORAGE': .004, 'TC_PULSE_SCALE': .09, 'AC_PULSE_SCALE': .08,
                      'OMEGA': 400, 'OMEGA_1': 350, 'GAP': .001})
        with tempfile.TemporaryDirectory() as scratch:
            b = load_backend(c, Path(scratch))
            result = evaluate(b, 'configured')
            inputs = ((1, 0), (0, 1), (1, 1), (1, -1), (1, 1j), (1, -1j))
            for label, (alpha, beta) in zip(STATE_LABELS, inputs):
                target = (alpha*b.g + beta*b.e).unit()
                _, write = b.simulate(alpha, beta, include_storage=False)
                write_final = b.hold_memory(write[-1])
                _, read, *_ = b.evolve_read(b.stored_retrieval_initial(alpha, beta))
                read_effect = qt.tensor(target, qt.basis(b.NC, 0), b.h0).proj()
                for direction, reference in (
                    ('write', qt.expect(b.atomic_storage_effect(target), write_final)),
                    ('read', qt.expect(read_effect, read[-1])),
                ):
                    self.assertAlmostEqual(result['directions'][direction]['fidelities'][label],
                                           reference, places=7)
            self.assertAlmostEqual(result['transfer_us'], b.MAP[1] + b.retrieval_model()[1][-1])
            self.assertAlmostEqual(result['sequence_us'] - result['transfer_us'], c['STORAGE'])
            self.assertEqual(result['score'], min(np.mean(list(r['fidelities'].values()))
                                                  for r in result['directions'].values()))


if __name__ == '__main__':
    unittest.main()
