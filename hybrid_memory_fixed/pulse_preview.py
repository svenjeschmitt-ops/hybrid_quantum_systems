"""Nominal pulse controls for the interactive timing preview."""

import numpy as np

from atomic_model import AtomicModel
from pulse_shapes import parse_shapes, pulse_window
from hybrid_settings import (write_mapping_arms, calculated_swap_field, calculated_transmon_frequency,
                             derived, effective_controls, pulse_intervals, validate,
                             constant_field_intervals, fixed_constant_flux_intervals,
                             fixed_control_write_wait, immediate_constant_field_read)


def control_preview(settings, direction='write', times=None, report=None):
    """Show nominal controls or the exact controls from a matching run report."""
    config = validate(settings)
    if direction not in ('write', 'read'):
        raise ValueError('Preview direction must be write or read')
    controls = effective_controls(config)
    values = derived(config)
    optical0 = values['optical_pi_pulse_us']
    optical1 = values['optical_pi_pulse_1_us']
    prep = (0., optical0 if direction == 'write' else max(optical0, optical1))
    tc, ac = pulse_intervals(config, prep[1]+config['GAP'],
                            values['transmon_pulse_duration_us'],
                            values['atom_pulse_duration_us'], direction)
    mapping_start = max(tc[1], ac[1])+config['GAP']
    fixed = fixed_constant_flux_intervals(config, prep[1], values['atom_pulse_duration_us'], direction)
    fixed_timing = fixed is not None
    if fixed_timing:
        tc, ac, mapping_start = fixed
    if config['CONSTANT_FIELD']:
        fixed_write = direction == 'write' and fixed_control_write_wait(config) is not None
        fixed_timing = fixed_write or (direction == 'read' and immediate_constant_field_read(config))
        tc, ac, mapping_start = constant_field_intervals(
            config, prep[1]+config['GAP'] if config['CONSTANT_FLUX'] or direction == 'read' or fixed_write else tc[0],
            values['transmon_pulse_duration_us'], direction)
    mapping = (mapping_start, mapping_start+(max(optical0, optical1) if direction == 'write' else optical0))
    if report is not None:
        if (report.get('schema_version') != 1 or report.get('direction') != direction or
                validate(report.get('settings')) != config):
            raise ValueError('Run report does not match the preview settings and direction')
        actual = report['metadata']['stages_us']
        if direction == 'write':
            prep = tuple(actual['preparation'])
            tc, ac, mapping = (tuple(actual[key]) for key in ('transmon_cavity','atom_cavity','mapping'))
        else:
            prep = tuple(actual.get('Memory to Rydberg', (0., 0.)))
            tc, ac, mapping = (tuple(actual[key]) for key in ('Cavity to transmon','Atom to cavity','Return atom to h0'))
        mapping_start = mapping[0]
        times = np.asarray(report['traces']['controls']['time_us'], dtype=float)
    manual_switch = (config['COUPLING_SWITCH_MODE'] == 'manual' and
                     (config['CONSTANT_FLUX'] or config['CONSTANT_FIELD']))
    nominal_switch = (config[direction.upper()+'_COUPLING_START_NS']/1000 if manual_switch else None)
    finish = (max(mapping[1], nominal_switch * 1.025) if report is None and nominal_switch is not None
              else mapping[1])
    if times is None:
        points = [np.linspace(0, finish, 601),
                  np.array([*prep, *tc, *ac, *mapping, sum(tc)/2, sum(ac)/2])]
        intervals = [tc, ac, (0., optical0), (mapping_start, mapping_start+optical0)]
        if direction == 'write':
            intervals[-1:] = write_mapping_arms(config, mapping_start, optical0, optical1)
        else:
            intervals.append((0., optical1))
        points.extend(np.linspace(*interval, 257) for interval in intervals)
        times = np.unique(np.concatenate(points))
        times = times[times <= finish]
    times = np.asarray(times, dtype=float)

    shapes = parse_shapes(config['PULSE_SHAPES'])
    def window(interval, channel):
        return pulse_window(times, *interval, shapes, channel)
    flux = controls['PHI_PARK']+(controls['PHI_SWAP']-controls['PHI_PARK'])*window(tc, 'flux')
    if config['CONSTANT_FIELD']:
        field = np.full_like(times, controls['E_PARK'])
    else:
        field = controls['E_PARK']+(calculated_swap_field(controls)-controls['E_PARK'])*window(ac, 'voltage')
    start = mapping[0]
    if direction == 'write':
        arm0, arm1 = write_mapping_arms(config, start, optical0, optical1)
        optical_0 = config['OMEGA']*(window((0., optical0), 'optical0') + window(arm0, 'optical0'))
        optical_1 = config['OMEGA_1']*window(arm1, 'optical1')
    else:
        optical_0 = config['OMEGA']*(window((0., optical0), 'optical0') + window((start, start+optical0), 'optical0'))
        optical_1 = config['OMEGA_1']*window((0., optical1), 'optical1')
    transmon_ef = (config['OMEGA_EF'] * pulse_window(times, 0., optical0, {}, 'transmon_ef')
                   if direction == 'write' else np.zeros_like(times))
    transmon = np.array([calculated_transmon_frequency(config, phi)-config['FC'] for phi in flux])
    atom = np.asarray(AtomicModel(config).transition(field))-config['FC']
    if report is not None:
        series = report['traces']['controls']['series']
        flux = np.asarray(series['flux_Phi_over_Phi0'], dtype=float)
        # Reports written before the field-only inputs carry no field trace.
        field = np.asarray(series.get('electric_field_V_per_cm', field), dtype=float)
        transmon = np.asarray(series['transmon_detuning_MHz'], dtype=float)
        atom = np.asarray(series['atom_detuning_MHz'], dtype=float)
        transmon_ef = np.asarray(series.get('transmon_ef_rabi_MHz', transmon_ef), dtype=float)
        if any(values.shape != times.shape for values in (flux, field, transmon, atom, transmon_ef)):
            raise ValueError('Run report control traces do not match their time axis')
    switch = report.get('summary',{}).get('idealized_coupling_switch') if report else None
    return dict(settings=config, direction=direction, source='simulation' if report is not None else 'nominal',
                fixed_timing=fixed_timing,
                coupling_switch_us=(float(switch['time_us']) if switch else nominal_switch if report is None else None),
                time_us=times.tolist(), flux=flux.tolist(), field=field.tolist(),
                optical0=optical_0.tolist(), optical1=optical_1.tolist(),
                transmon_ef=transmon_ef.tolist(),
                transmon_detuning=transmon.tolist(), atom_detuning=atom.tolist(),
                stages=dict(preparation=prep, flux=tc, voltage=ac, mapping=mapping),
                delay_ns=1000*((ac[0]+ac[1])-(tc[0]+tc[1]))/2,
                overlap_ns=1000*max(0., min(tc[1], ac[1])-max(tc[0], ac[0])),
                finish_us=finish)
