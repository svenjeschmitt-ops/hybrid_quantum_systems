"""Nominal, dissipative write/read studies using the standard transfer models."""
import csv
import math
from pathlib import Path
import tempfile

from hybrid_settings import coupling_strengths, derived, validate
from parameter_sweep import atomic_json
import simulation_progress as progress
import simulation_stop as stopping


PROTOCOLS = {
    'configured': ('Configured controls', None, None, None),
    'pulsed': ('Pulsed flux and field', 0, 0, 'always_on'),
    'constant-flux': ('Constant flux', 1, 0, 'always_on'),
    'constant-field': ('Constant field', 0, 1, 'always_on'),
    'constant-both': ('Constant flux and field', 1, 1, 'always_on'),
    'switched-flux': ('Constant flux, switched coupling', 1, 0, 'manual'),
    'switched-field': ('Constant field, switched coupling', 0, 1, 'manual'),
    'switched-both': ('Constant flux and field, switched coupling', 1, 1, 'manual'),
    'simultaneous': ('Simultaneous resonance', 0, 0, 'always_on'),
}
COMPARISON_PROTOCOLS = ('pulsed', 'constant-flux', 'constant-field', 'constant-both')
STATE_LABELS = ('0', '1', '+X', '-X', '+Y', '-Y')
STUDIES = ('ratio', 'optimize', 'speed', 'regime')
TIE_TOLERANCE = 1e-6


def add_arguments(parser):
    parser.add_argument('--control-study', choices=STUDIES,
                        help='Run a coupling-ratio sweep, joint optimization, speed comparison, or regime diagram.')
    parser.add_argument('--ratios', nargs='+', type=float, metavar='R',
                        help='Nominal g_TC/g_AC values.')
    parser.add_argument('--atomic-couplings', nargs='+', type=float, metavar='MHZ',
                        help='Nominal g_AC/(2*pi) values in MHz.')
    parser.add_argument('--protocols', nargs='+', choices=tuple(PROTOCOLS),
                        help='Control protocols to evaluate at each point.')
    parser.add_argument('--duration-scales', nargs='+', type=float, metavar='S',
                        help='Multipliers of the configured exchange pulse duration scales.')
    parser.add_argument('--optimization-budget', type=int,
                        help='Maximum noisy evaluations per point, including baseline (0 disables optimization).')


def study_points(config, study, ratios=None, atomic_couplings=None, protocols=None, duration_scales=None):
    """Resolve the hardware grid and hold both requested couplings fixed at each point."""
    if study not in STUDIES:
        raise ValueError('Unknown control study.')
    base = validate(config)
    strengths = coupling_strengths(base)
    ga = strengths['atom_coupling_MHz']
    ratio = strengths['transmon_coupling_MHz'] / ga
    if study == 'optimize' and any(value is not None for value in (ratios, atomic_couplings, duration_scales)):
        raise ValueError('Use a ratio or speed study to optimize across hardware or duration scales.')
    ratios = sorted(set(ratios or ([.5, 1., 2.] if study in ('ratio', 'regime') else [ratio])))
    atomic_couplings = sorted(set(atomic_couplings or ([ga/2, ga, 2*ga] if study == 'regime' else [ga])))
    scales = sorted(set(duration_scales or ([.75, 1., 1.25] if study == 'speed' else [1.])))
    protocols = tuple(dict.fromkeys(protocols or (COMPARISON_PROTOCOLS if study in ('speed', 'regime')
                                                else ('configured',))))
    if not all(math.isfinite(value) and value > 0 for value in (*ratios, *atomic_couplings, *scales)):
        raise ValueError('Ratios, atomic couplings and duration scales must be finite and positive.')
    if study == 'regime' and (len(protocols) < 2 or len(ratios) < 2 or len(atomic_couplings) < 2):
        raise ValueError('A regime diagram requires at least two ratios, strengths and protocols.')
    if len(ratios)*len(atomic_couplings)*len(scales)*len(protocols) > 501:
        raise ValueError('Use at most 501 combinations of ratios, strengths, durations and protocols.')
    if any(protocol not in PROTOCOLS for protocol in protocols):
        raise ValueError('Unknown control protocol.')
    points = []
    for ga in atomic_couplings:
        for ratio in ratios:
            for protocol in protocols:
                _, constant_flux, constant_field, switch = PROTOCOLS[protocol]
                controls = {} if protocol == 'configured' else {
                    'CONSTANT_FLUX': constant_flux, 'CONSTANT_FIELD': constant_field,
                    'COUPLING_SWITCH_MODE': switch,
                }
                # Durations follow the swap time 1/(4 g), so each scale keeps its meaning across couplings.
                tc_reference = strengths['transmon_coupling_MHz']/(ratio*ga)
                ac_reference = strengths['atom_coupling_MHz']/ga
                for scale in scales:
                    c = validate({
                        **base, **controls, 'DIRECT_COUPLING': 1, 'G_TC_MHZ': ratio*ga, 'G_AC_MHZ': ga,
                        'TC_PULSE_DURATION_NS': base['TC_PULSE_DURATION_NS']*scale*tc_reference,
                        'AC_PULSE_DURATION_NS': base['AC_PULSE_DURATION_NS']*scale*ac_reference,
                        'SIM_HOLD_SCALE': base['SIM_HOLD_SCALE']*scale,
                    })
                    if protocol == 'simultaneous':
                        from simultaneous_coupling import resonance_settings
                        resonance_settings(c)
                    points.append(dict(protocol=protocol, coupling_ratio=ratio, g_ac_MHz=ga,
                                       g_tc_MHz=ratio*ga, duration_scale=scale, settings=c))
    return points


def _endpoint_scores(b, direction, h, times, c_ops, hold, max_step):
    import numpy as np
    import qutip as qt
    from simulation_output import real_probability

    # Four linearly independent input density matrices determine the six
    # cardinal outputs. Every input experiences the same noisy channel.
    options = dict(store_final_state=True, store_states=False, atol=1e-11, rtol=1e-9,
                   method='dop853', max_step=max_step, nsteps=100000)
    vacuum_h0 = (qt.basis(b.NC, 0), b.h0)
    finals = []
    for alpha, beta in ((1, 0), (0, 1), (1, 1), (1, 1j)):
        if direction == 'write':
            initial = qt.tensor((alpha*b.g + beta*b.e).unit(), *vacuum_h0).proj()
        else:
            initial = hold(b.retrieval_initial(alpha, beta).proj())
        final = stopping.solve(qt.mesolve, h, initial, times, c_ops=c_ops,
                               options=options, _capture=False).final_state
        finals.append(hold(final) if direction == 'write' else final)
    fidelities = {label: real_probability(value)
                  for label, value in zip(STATE_LABELS, b._six_state_fidelities(finals, direction))}
    return dict(transfer_us=float(times[-1]), six_state_mean=float(np.mean(list(fidelities.values()))),
                fidelities=fidelities)


def evaluate(b, protocol):
    """Score the ordinary noisy protocols at the transfer endpoint, including storage."""
    import numpy as np

    directions = {}
    # Progress uses equal work per direction. Timing searches, when needed,
    # use the first portion of each direction.
    work = {'start': 0, 'selected': .65}
    # Read storage starts with a fresh parked Hamiltonian, even if the
    # configured write schedule enables a destination switch.
    for i, direction in enumerate(('read', 'write')):
        with progress.scope(i/2, (i+1)/2, f'Calculating {direction}'):
            timing = switch = None
            max_step = b.MAX_STEP
            hold = b.hold_memory
            if protocol == 'simultaneous':
                import simultaneous_coupling as sim
                h, times, info, *_ = sim.model(b, include_storage=False, direction=direction)
                c_ops = sim.collapse_channels(b, include_storage=False, direction=direction)
                intervals = list(info['stages'].values())
                if info['ramp_us']:
                    max_step = min(max_step, info['ramp_us']/4)
                if b.STORAGE:
                    boundary = times[-1] if direction == 'write' else 0.
                    solver = b.ParkedSolver(h(boundary), sim.storage_channels(b, direction=direction))
                    def hold(state):
                        return solver.run(state, [0., b.STORAGE]).states[-1]
            elif direction == 'write':
                switch, timing = b.prepare_write_timing(work)
                h, times, c_ops = b.H, b.time_grid(include_storage=False), b.C_OPS
                intervals = [b.PREP, b.TC, b.AC, b.MAP0, b.MAP1]
            else:
                switch, timing = b.prepare_read_timing(work)
                h, times, stages, *_ = b.retrieval_model()
                c_ops = b.read_c_ops()
                intervals = [interval for _, interval in stages]
            # Retain every control boundary, including the shorter optical
            # arm and the switch discontinuity, on a smaller endpoint grid.
            boundaries = [t for interval in intervals for t in interval]
            if direction == 'read':
                boundaries.extend((b.T_OPT, b.T_OPT_1))
            if switch:
                boundaries.append(switch['time_us'])
            grid = np.unique(np.r_[times[::32], times[-1], boundaries])
            grid = grid[(grid >= 0.) & (grid <= times[-1])]
            durations = [end - start for start, end in intervals if end > start]
            pulse_width = min(b.T_OPT, b.T_OPT_1, *durations)
            progress.update(.55, f'Scoring six {direction} inputs')
            result = _endpoint_scores(b, direction, h, grid, c_ops, hold, min(max_step, pulse_width/8))
            directions[direction] = {**result, 'timing_search': timing, 'coupling_switch': switch}
    directions = {direction: directions[direction] for direction in ('write', 'read')}
    transfer_us = sum(row['transfer_us'] for row in directions.values())
    return dict(directions=directions, score=min(row['six_state_mean'] for row in directions.values()),
                transfer_us=transfer_us, sequence_us=transfer_us + b.STORAGE)


def pulse_search_space(config, protocol):
    """Build bounded coordinates whose controls actually affect the chosen protocol."""
    c = config
    bounds = {}
    if protocol == 'simultaneous':
        bounds['SIM_HOLD_SCALE'] = (.5*c['SIM_HOLD_SCALE'], 1.5*c['SIM_HOLD_SCALE'])
    else:
        if not c['CONSTANT_FLUX']:
            phi = c['PHI_SWAP']
            bounds['PHI_SWAP'] = (max(0., phi - .015), min(.5, phi + .015))
            bounds['TC_PULSE_DURATION_NS'] = (.5*c['TC_PULSE_DURATION_NS'], 1.5*c['TC_PULSE_DURATION_NS'])
        if not c['CONSTANT_FIELD']:
            field = c['E_SWAP']
            excursion = max(.25, .1*abs(field))
            bounds['E_SWAP'] = (field - excursion, field + excursion)
            bounds['AC_PULSE_DURATION_NS'] = (.5*c['AC_PULSE_DURATION_NS'], 1.5*c['AC_PULSE_DURATION_NS'])
        if not c['CONSTANT_FLUX'] and not c['CONSTANT_FIELD']:
            nominal = derived(c)
            delay_range = 500 * (nominal['transmon_pulse_duration_us'] + nominal['atom_pulse_duration_us'])
            for direction in ('write', 'read'):
                delay = nominal[f'{direction}_pulse_delay_ns']
                bounds[f'{direction.upper()}_PULSE_DELAY_NS'] = (delay - delay_range, delay + delay_range)
    for arm in ('OMEGA', 'OMEGA_1'):
        bounds[arm] = (.75*c[arm], 1.25*c[arm])
    bounds['GAP'] = (0., max(.01, 2*c['GAP']))
    return bounds


def optimize_pulses(config, protocol, budget, evaluator):
    """Search joint pulse settings with a reproducible local multivariate design."""
    import numpy as np
    from scipy.stats import qmc

    bounds = pulse_search_space(config, protocol)
    keys = tuple(bounds)
    lower, upper = np.asarray(list(bounds.values())).T
    nominal = derived(config)
    center = np.array([config[key] if config[key] is not None else nominal[key.lower()]
                       for key in keys])
    center = (center - lower) / (upper - lower)
    sampler = qmc.Halton(d=len(keys), scramble=True, seed=17)
    history = []
    baseline = None
    best = None
    best_rank = (-math.inf, -math.inf)
    seen = set()
    attempts = budget*4 - 3
    for index in range(attempts):
        if len(history) >= budget:
            break
        stopping.check()
        settings = config
        if index:
            # Try mixed control perturbations at progressively smaller scales,
            # around the best verified candidate. Preserve the exact auto-delay
            # schedule for the baseline so it is always eligible to win.
            radius = .35 * .02**((index - 1) / max(1, budget - 2))
            coordinates = np.clip(center + radius*(2*sampler.random(1)[0] - 1), 0, 1)
            values = lower + coordinates*(upper - lower)
            code = tuple(values)
            if code in seen:
                continue
            seen.add(code)
            try:
                settings = validate({**config, **dict(zip(keys, map(float, values)))})
            except ValueError as exc:
                history.append(dict(parameters=dict(zip(keys, map(float, values))), invalid=str(exc)))
                continue
        with progress.scope(len(history)/budget, (len(history)+1)/budget,
                            f'Pulse trial {len(history)+1}/{budget}'):
            metrics = evaluator(settings, protocol)
        candidate = {'settings': settings, **metrics}
        history.append(dict(parameters={key: settings[key] for key in keys},
                            **metrics))
        if baseline is None:
            baseline = candidate
        rank = (candidate['score'], -candidate['transfer_us'])
        if rank > best_rank:
            best, best_rank = candidate, rank
            if index:
                center = coordinates
    return baseline, best, dict(bounds=bounds, budget=budget, trials=history)


def pareto_frontier(rows):
    """Return the indices that are undominated in transfer time and fidelity."""
    indices = sorted(range(len(rows)), key=lambda i: (rows[i]['transfer_us'], -rows[i]['score']))
    frontier = []
    best_score = -math.inf
    for index in indices:
        row = rows[index]
        if row['score'] > best_score:
            frontier.append(index)
            best_score = row['score']
        elif (row['score'] == best_score and
              row['transfer_us'] == rows[frontier[-1]]['transfer_us']):
            frontier.append(index)
    return frontier


def classify_regimes(rows):
    """Give each hardware point its highest-scoring protocol(s) and margin."""
    cells = {}
    for row in rows:
        hardware = (row['coupling_ratio'], row['g_ac_MHz'])
        scores = cells.setdefault(hardware, {})
        protocol = row['protocol']
        scores[protocol] = max(scores.get(protocol, -math.inf), row['score'])
    result = []
    for (ratio, ga), scores in cells.items():
        ordered = sorted(scores.values(), reverse=True)
        result.append(dict(coupling_ratio=ratio, g_ac_MHz=ga, protocol_scores=scores,
                           winners=[protocol for protocol, score in scores.items()
                                    if ordered[0]-score <= TIE_TOLERANCE],
                           score=ordered[0], fidelity_margin=ordered[0]-ordered[1]))
    return result


def run(config, study, *, ratios=None, atomic_couplings=None, protocols=None,
        duration_scales=None, optimization_budget=None, save=False, output_directory=None):
    from assistant_search import load_backend

    budget = (24 if study == 'optimize' else 0) if optimization_budget is None else optimization_budget
    if not 0 <= budget <= 10000 or (study == 'optimize' and budget < 2):
        raise ValueError('Use a budget from 0 to 10000, or at least 2 for joint optimization.')
    points = study_points(config, study, ratios, atomic_couplings, protocols, duration_scales)
    if output_directory:
        folder = Path(output_directory)
    else:
        root = Path(__file__).resolve().parent.parent / 'output' / 'control_studies'
        root.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix=f'{study}-', dir=root))
    folder.mkdir(parents=True, exist_ok=True)
    summary_path = folder / f'control_{study}.json'
    report = dict(study=study, status='running', base_settings=validate(config), total_points=len(points),
                  optimization_budget=budget, results=[],
                  fidelity_definition='Minimum of the write and independent read six-state mean '
                                      'unconditional joint fidelities, with configured dissipation '
                                      'and storage at nominal controls. No output phase correction.',
                  timing_definition='Write and retrieval transfer windows summed, excluding the common '
                                    'storage hold. Sequence time adds that hold once. These timing '
                                    'metrics combine two independent transfer tests.',
                  tolerance_definition='Nominal evaluation only. Configured tolerance bounds are retained in settings.')
    atomic_json(summary_path, report)
    try:
        with tempfile.TemporaryDirectory(prefix='hybrid-control-study-') as scratch:
            def evaluator(settings, protocol):
                return evaluate(load_backend(settings, scratch), protocol)

            for index, point in enumerate(points):
                with progress.scope(.95*index/len(points), .95*(index+1)/len(points),
                                    f'{study.capitalize()} point {index+1}/{len(points)}'):
                    settings, protocol = point['settings'], point['protocol']
                    print(f"{protocol}: g_TC/g_AC={point['coupling_ratio']:.6g}, "
                          f"g_AC/(2*pi)={point['g_ac_MHz']:.6g} MHz, "
                          f"duration scale={point['duration_scale']:.6g}", flush=True)
                    if budget:
                        baseline, best, search = optimize_pulses(settings, protocol, budget, evaluator)
                        row = {**point, **best, 'baseline': baseline, 'optimization': search}
                    else:
                        row = {**point, **evaluator(settings, protocol)}
                    report['results'].append(row)
                    atomic_json(summary_path, report)
                    print(f"  Six-state score {row['score']:.6f}; "
                          f"total transfer time {1000*row['transfer_us']:.3f} ns", flush=True)
        rows = comparison_rows(report)
        if study == 'speed':
            report['pareto_indices'] = pareto_frontier(rows)
        if study == 'optimize':
            for row in report['results']:
                name = ('optimized_settings.json' if len(points) == 1
                        else f"optimized_settings_{row['protocol']}.json")
                atomic_json(folder / name, row['settings'])
        if study == 'regime':
            report['regimes'] = classify_regimes(report['results'])
            report['tie_tolerance'] = TIE_TOLERANCE
        write_csv(folder / f'control_{study}.csv', rows, report.get('pareto_indices', ()))
        progress.update(.95, 'Building control study figure')
        from control_study_figure import plot
        figure = plot(report, rows)
        if save:
            figure.savefig(folder / f'control_{study}.png', dpi=170)
    except BaseException:
        report['status'] = 'incomplete'
        atomic_json(summary_path, report)
        raise
    report['status'] = 'complete'
    atomic_json(summary_path, report)
    print(f'Full control study results: {summary_path}', flush=True)
    return report


def comparison_rows(report):
    """Flatten baseline and optimized points in the same order for CSV and plots."""
    rows = []
    for i, row in enumerate(report['results'], 1):
        hardware = {key: row[key] for key in ('protocol', 'coupling_ratio', 'g_tc_MHz', 'g_ac_MHz', 'duration_scale')}
        candidates = [('evaluated', row)]
        if 'baseline' in row:
            candidates = [('baseline', row['baseline']), ('optimized', row)]
            if report['study'] == 'speed':
                candidates.extend(('trial', t) for t in row['optimization']['trials'][1:]
                                  if 'score' in t and t['parameters'] != {
                                      key: row['settings'][key] for key in t['parameters']})
        for variant, candidate in candidates:
            flat = {'point': i, **hardware, 'variant': variant, **{key: candidate[key] for key in
                    ('score', 'transfer_us', 'sequence_us')}}
            for direction, metrics in candidate['directions'].items():
                for key in ('six_state_mean', 'transfer_us'):
                    flat[f'{direction}_{key}'] = metrics[key]
                flat.update({f'{direction}_{key}': value for key, value in metrics['fidelities'].items()})
            rows.append(flat)
    return rows


def write_csv(path, rows, frontier):
    frontier = set(frontier)
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=[*rows[0], 'pareto'])
        writer.writeheader()
        for i, row in enumerate(rows):
            writer.writerow({**row, 'pareto': i in frontier})
