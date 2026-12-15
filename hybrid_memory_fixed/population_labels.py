"""Labels for individually resolved level populations, including saved sweep data."""


CAVITY_ONE_LABEL = "Cavity |1>"


ATOM_LABEL_ORDER = {label: index for index, label in enumerate(
    ("h0", "h1", "r0", "r1", "dressed r0", "dressed r1", "r2", "d (dressing)", "r0_wrong", "r1_wrong"))}


def resolved_population_labels(series):
    labels = {}
    for key in series:
        if key.startswith("transmon_level_"):
            index = int(key.removeprefix("transmon_level_"))
            if index == 1:  # Already displayed as Transmon e |1>.
                continue
            name = {0: "g", 2: "f", 3: "h"}.get(index)
            labels[key] = f"Transmon {name} |{index}>" if name else f"Transmon |{index}>"
        elif key.startswith("cavity_level_"):
            index = int(key.removeprefix("cavity_level_"))
            if index >= 2:
                labels[key] = f"Cavity |{index}>"
        elif key in ("optical_intermediate_0", "optical_intermediate_1"):
            labels[key] = "Optical intermediate p"+key[-1]
        elif key == "atom_rydberg_r2":
            labels[key] = "r2"
        elif key in ("atom_dressed_r0", "atom_dressed_r1"):
            labels[key] = "dressed " + key[-2:]
        elif key == "atom_dressing_level":
            labels[key] = "d (dressing)"
        elif key.startswith("atom_neighbor_"):
            state = key.removeprefix("atom_neighbor_")
            labels[key] = {"wrong": "r0_wrong", "wrong_upper": "r1_wrong"}.get(state, state)
    return labels


def population_label_order(label):
    level = label.rpartition("|")[-1].removesuffix(">")
    index = int(level) if level.isdecimal() else float("inf")
    if label.startswith("Transmon"):
        return 0, index
    if label.startswith("Cavity"):
        return 1, -1 if label == "Cavity photons" else index
    if label == "Loss":
        return 2, len(ATOM_LABEL_ORDER) + 1
    return 2, ATOM_LABEL_ORDER.get(label, len(ATOM_LABEL_ORDER))


def population_legend(axis):
    """Group transmon, cavity and atomic keys above the population axes."""
    # Keep the internal curve slot for tolerance-series indexing, but display
    # only the individual unwanted levels.
    for line in axis.lines:
        if line.get_label() == "Unwanted Rydberg total":
            line.set_visible(False)
            line.set_label("_nolegend_")
    handles, labels = axis.get_legend_handles_labels()
    ordered = sorted(zip(labels, handles), key=lambda entry: population_label_order(entry[0]))
    columns = min(12, max(1, len(labels)))
    rows = (len(labels) + columns - 1) // columns
    # Matplotlib fills columns first. Pass each column separately so the
    # displayed groups read left to right even when the legend wraps.
    column_order = [entry for column in range(columns) for entry in ordered[column::columns]]
    axis.set_title(axis.get_title(), pad=32 + 9 * max(0, rows - 1))
    return axis.legend([handle for _, handle in column_order],
                       [label for label, _ in column_order], ncol=columns, fontsize=6.5,
                       loc="lower left", bbox_to_anchor=(0, 1.015, 1, .08),
                       mode="expand", borderaxespad=0, frameon=False,
                       handlelength=1.5, handletextpad=.4, columnspacing=.7)
