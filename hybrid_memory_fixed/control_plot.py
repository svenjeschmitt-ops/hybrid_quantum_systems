"""Shared right-axis control for transfer plots and the live preview."""
import numpy as np


def microwave_label(settings):
    carrier = f"{settings['DRESS_FREQ_MHZ']:.3f}".rstrip('0').rstrip('.')
    return f"MW {carrier} MHz"


def plot_atom_control(axis, times, fields, settings, *, compact=False):
    """Show the dressing carrier on the right axis when the DC field is zero."""
    dressing = settings.get('DRESS_ENABLED')
    if dressing and not np.any(fields):
        carrier = settings['DRESS_FREQ_MHZ']
        rabi = settings['DRESS_RABI_MHZ']
        line, = axis.plot(times, np.full(len(times), carrier), '--', color='tab:orange',
                          label=f'Rabi Ω/2π = {rabi:g} MHz')
        ticks = carrier + np.arange(-2, 3)
        axis.set_yticks(ticks, labels=[f"{tick:.3f}".rstrip('0').rstrip('.') for tick in ticks])
        axis.set_ylim(carrier - 2.2, carrier + 2.2)
        label = 'MW carrier\nMHz' if compact else 'Microwave carrier (MHz)'
        title = 'Flux and microwave dressing'
    else:
        line, = axis.plot(times, fields, '--', color='tab:orange',
                          label='Field' if compact else 'Field (right axis)')
        label = 'Field\nV/cm' if compact else 'Electric field (V/cm)'
        title = 'Flux and electric-field control'
        if dressing:
            title += f" · {microwave_label(settings)}, Ω/2π = {settings['DRESS_RABI_MHZ']:g} MHz"
    if compact:
        axis.tick_params(axis="y", labelsize=8)
        axis.set_ylabel(label, fontsize=8, rotation=0, ha="left", va="center", labelpad=6)
    else:
        axis.set_ylabel(label)
    return line, title
