"""Shared parameter definitions and mathematical checks for the hybrid model."""
import json
import math
import warnings
from pathlib import Path
from atomic_model import AtomicModel, DIPOLE_TO_MHZ
from optical_model import optical_detuning
from pulse_shapes import parse_shapes

# SI constants (e and h are exact; a0 is the Bohr radius in metres).
ELEMENTARY_CHARGE = 1.602176634e-19
PLANCK = 6.62607015e-34
BOHR_RADIUS = 5.29177210544e-11

# Group, key, label, units, default, positive/nonnegative/free/integer.
FIELDS = [
("Cavity and transmon","FC","Cavity frequency","MHz",5000.0,"positive"),
("Cavity and transmon","PHI_SWAP","Transmon flux at pulse peak","Phi/Phi0",0.26588630919611617,"nonnegative"),
("Cavity and transmon","EC","Charging energy E_C / h","MHz",250.0,"positive"),
("Cavity and transmon","EJ_MAX","Maximum Josephson energy / h","MHz",20000.0,"positive"),
("Cavity and transmon","ASYMMETRY","SQUID junction asymmetry","dimensionless",0.10,"nonnegative"),
("Cavity and transmon","CONSTANT_FLUX","Hold flux constant at entered value","",0,"boolean"),
("Cavity and transmon","IMMEDIATE_CONSTANT_FLUX_READ","Start readout electric-field pulse immediately after optical preparation","",0,"boolean"),
("Cavity and transmon","IMMEDIATE_CONSTANT_FLUX_WRITE","Start write optical mapping immediately after electric-field pulse","",0,"boolean"),
("Cavity and transmon","CONSTANT_FLUX_WRITE_WAIT_NS","Write mapping wait after electric-field pulse","ns or auto","auto","optional_nonnegative"),
("Cavity and transmon","PHI_PARK","Parked transmon flux","Phi/Phi0",0.13284821090062188,"nonnegative"),
("Cavity and transmon","OMEGA_EF","Write preparation e ↔ f peak Rabi frequency / 2pi","MHz",0.0,"nonnegative"),
("Coupling parameters","BETA","Capacitive participation beta","dimensionless",0.04,"positive"),
("Coupling parameters","V_ZPF_UV","Cavity zero-point voltage at transmon","uV",0.5,"positive"),
("Coupling parameters","D_01_EA0","Atomic transition dipole magnitude |d_01|","e a0",1000.0,"positive"),
("Coupling parameters","E_ZPF_V_PER_M","Cavity zero-point field at atom","V/m",0.8,"positive"),
("Coupling parameters","DIPOLE_ALIGNMENT","Dipole-field alignment cos(theta)","dimensionless",1.0,"free"),
("Coupling parameters","DIRECT_COUPLING","Use direct coupling inputs","0=calculated, 1=manual",0,"boolean"),
("Coupling parameters","COUPLING_SWITCH_MODE","Destination coupling always on (turn off to set start times; constant-control standard transfers)","", "always_on", "coupling_mode"),
("Coupling parameters","WRITE_COUPLING_START_NS","Manual atom coupling start (transmon to atom)","ns",0.0,"nonnegative"),
("Coupling parameters","READ_COUPLING_START_NS","Manual transmon coupling start (atom to transmon)","ns",0.0,"nonnegative"),
("Coupling parameters","G_TC_MHZ","Transmon-cavity coupling g_TC / (2 pi)","MHz",11.023791568183459,"positive"),
("Coupling parameters","G_AC_MHZ","Atom-cavity coupling g_AC / (2 pi)","MHz",10.236358418015183,"positive"),
("Atom and electrodes","F_A_ZERO","Zero-field Rydberg transition","MHz",5150.0,"positive"),
("Atom and electrodes","K_R0","Lower Rydberg Stark coefficient","MHz/(V/cm)^2",-2.0,"free"),
("Atom and electrodes","K_R1","Upper Rydberg Stark coefficient","MHz/(V/cm)^2",-12.0,"free"),
("Atom and electrodes","K_WRONG","Unwanted-level Stark coefficient","MHz/(V/cm)^2",-2.0,"free"),
("Atom and electrodes","E_SWAP","Total electric field at pulse peak","V/cm",4.123668021130249,"free"),
("Atom and electrodes","CONSTANT_FIELD","Hold electric field constant at entered voltage","",0,"boolean"),
("Atom and electrodes","IMMEDIATE_CONSTANT_FIELD_READ","Start readout flux pulse immediately after optical preparation","",0,"boolean"),
("Atom and electrodes","IMMEDIATE_CONSTANT_FIELD_WRITE","Start write optical mapping immediately after flux pulse","",0,"boolean"),
("Atom and electrodes","CONSTANT_FIELD_WRITE_WAIT_NS","Write mapping wait after flux pulse","ns or auto","auto","optional_nonnegative"),
("Atom and electrodes","E_PARK","Parked total electric field","V/cm",0.0,"free"),
("Atom and electrodes","F_WRONG_SPLIT","Unwanted-level frequency separation","MHz",1320.0,"free"),
("Atom and electrodes","REL_WRONG_DIPOLE","Relative unwanted optical amplitude","dimensionless",1.0,"nonnegative"),
("Microwave dressing","DRESS_ENABLED","Continuous microwave drive between r0 and r1","",0,"boolean"),
("Microwave dressing","DRESS_FIELD_V_PER_M","Peak microwave field at the atom","V/m",None,"optional_nonnegative"),
("Microwave dressing","DRESS_RABI_MHZ","Microwave Rabi frequency (calculated)","MHz",0.0,"nonnegative"),
("Microwave dressing","DRESS_FREQ_MHZ","Microwave frequency","MHz",1000.0,"positive"),
("Microwave dressing","DRESS_EXTRA_R0","Extra r0 shift per squared Rabi frequency","1/MHz",0.0,"free"),
("Microwave dressing","DRESS_EXTRA_R1","Extra r1 shift per squared Rabi frequency","1/MHz",0.0,"free"),
("Loss and coherence","T1_T","Transmon relaxation time","us",100.0,"positive"),
("Loss and coherence","TPHI_T","Transmon PURE dephasing time","us",150.0,"positive"),
("Loss and coherence","T1_C","Cavity photon-number lifetime","us",200.0,"positive"),
("Loss and coherence","TAU_R0","Lower Rydberg lifetime","us",100.0,"positive"),
("Loss and coherence","TAU_R1","Upper Rydberg lifetime","us",100.0,"positive"),
("Loss and coherence","TAU_WRONG","Unwanted Rydberg lifetime","us",100.0,"positive"),
("Loss and coherence","TPHI_R","Rydberg-pair pure dephasing time","us",100.0,"positive"),
("Loss and coherence","TPHI_H","Hyperfine pure dephasing time","us",100000.0,"positive"),
("Pulses and input state","OMEGA","h0 ↔ r0 peak Rabi frequency / 2pi","MHz",100.0,"positive"),
("Pulses and input state","OMEGA_1","h1 ↔ r1 peak Rabi frequency / 2pi","MHz",100.0,"positive"),
("Pulses and input state","OPTICAL_DETUNING_0","h0 ↔ r0 laser detuning at mapping field","MHz",0.0,"free"),
("Pulses and input state","OPTICAL_DETUNING_1","h1 ↔ r1 laser detuning at mapping field","MHz",0.0,"free"),
("Pulses and input state","READ_OPTICAL_PHASE_1_DEG","Readout h1 ↔ r1 laser phase","degrees",0.0,"free"),
("Pulses and input state","WRITE_MAPPING_END_ALIGNED","Write mapping: delay the shorter optical arm so both arms end together","",0,"boolean"),
("Pulses and input state","PULSE_SHAPES","Detailed pulse shapes","", "{}", "pulse_shapes"),
("Pulses and input state","TC_PULSE_DURATION_NS","Transmon flux pulse duration","ns",228.83355418272745,"positive"),
("Pulses and input state","AC_PULSE_DURATION_NS","Atomic electric-field pulse duration","ns",85.38344293015909,"positive"),
("Pulses and input state","WRITE_PULSE_DELAY_NS","Write pulse delay (transmon to atom)","ns or auto","auto","optional_delay"),
("Pulses and input state","READ_PULSE_DELAY_NS","Read pulse delay (atom to transmon)","ns or auto","auto","optional_delay"),
("Pulses and input state","GAP","Delay between operations","us",0.01,"nonnegative"),
("Pulses and input state","STORAGE","Memory storage duration","us",5.0,"nonnegative"),
("Pulses and input state","INPUT_THETA","Input Bloch polar angle","degrees",90.0,"free"),
("Pulses and input state","INPUT_PHI","Input relative phase","degrees",60.0,"free"),
("Experimental tolerances","FC_TOL","Cavity frequency tolerance (+/-)","MHz",0.0,"nonnegative"),
("Experimental tolerances","FT_TOL","Transmon frequency tolerance (+/-)","MHz",0.0,"nonnegative"),
("Experimental tolerances","FA_TOL","Atomic transition frequency tolerance (+/-)","MHz",0.0,"nonnegative"),
("Experimental tolerances","FLUX_TOL","Applied flux tolerance (+/-)","Phi/Phi0",0.0,"nonnegative"),
("Experimental tolerances","EFIELD_TOL","Total electric field tolerance (+/-)","V/cm",0.0,"nonnegative"),
("Simultaneous resonance","SIM_HOLD_SCALE","Simultaneous pulse duration in units of the ideal exchange time","dimensionless",1.0,"positive"),
("Numerics","MAX_STEP","Maximum solver time step","us",0.0005,"positive"),
("Numerics","REDUCED_BASIS","Reduced Hilbert basis (2 × 2 × 6)","",0,"boolean"),
]
DEFAULTS = {key: default for _,key,_,_,default,_ in FIELDS}
PULSE_DELAY_KEYS = ("WRITE_PULSE_DELAY_NS", "READ_PULSE_DELAY_NS")


def hilbert_basis_label(config):
    if config.get("REDUCED_BASIS"):
        return "Reduced Hilbert basis: 2 × 2 × 6 (24 states)"
    return "Full Hilbert basis: 3 × 3 × 6 (54 states)"


def active_delay_keys(mode):
    """Delay controls used by a selected transfer direction."""
    name = mode.lower()
    if name.endswith("transmon to atom"):
        return PULSE_DELAY_KEYS[:1]
    if name.endswith("atom to transmon"):
        return PULSE_DELAY_KEYS[1:]
    return PULSE_DELAY_KEYS


def resonant_flux(config):
    """Positive-branch flux at bare cavity resonance."""
    ratio = (config['FC']+config['EC'])**2/(8*config['EC']*config['EJ_MAX'])
    asymmetry = config['ASYMMETRY']
    if not asymmetry <= ratio <= 1:
        raise ValueError('Cavity resonance is outside the transmon tuning range.')
    cos2 = (ratio**2-asymmetry**2)/(1-asymmetry**2)
    return math.acos(math.sqrt(min(1.0, max(0.0, cos2))))/math.pi


def resonant_field(config):
    """Positive total field in V/cm at bare cavity resonance."""
    return AtomicModel(config).resonance(calculated_swap_field(config))


def effective_controls(config):
    """Resolve optional constant controls without changing the saved inputs."""
    controls = dict(config)
    if config.get('CONSTANT_FLUX', 0):
        controls['PHI_PARK'] = config['PHI_SWAP']
    if config.get('CONSTANT_FIELD', 0):
        controls['E_PARK'] = calculated_swap_field(config)
    return controls


def transmon_operating_point(config):
    """Approximate n_01 from the effective EJ/h at the applied interaction flux."""
    phi = config["PHI_SWAP"]
    ej = config["EJ_MAX"] * math.sqrt(math.cos(math.pi*phi)**2
                                    + config["ASYMMETRY"]**2 * math.sin(math.pi*phi)**2)
    return {
        "transmon_swap_EJ_MHz": ej,
        "transmon_interaction_frequency_MHz": math.sqrt(8*config["EC"]*ej) - config["EC"],
        "transmon_charge_matrix_element": (ej/(32*config["EC"]))**0.25,
    }


def coupling_strengths(config, field=None):
    """Return g/(2*pi) in MHz from validated physical inputs.

    g_TC = 2*e*beta*V_zpf*(EJ_swap/(32*EC))**(1/4)/hbar and
    g_AC = |d_01 dot E_zpf|/hbar. Dividing by 2*pi replaces
    hbar with h; dividing Hz by 1e6 gives MHz.
    V_zpf and E_zpf are local vacuum RMS amplitudes, not peak fields.
    """
    atom_coupling = abs(float(AtomicModel(config).coupling(
        "r1<-r0", calculated_swap_field(config) if field is None else field)))
    if config.get("DIRECT_COUPLING", 0):
        return {"transmon_coupling_MHz": config["G_TC_MHZ"],
                "atom_coupling_MHz": atom_coupling}
    n_01 = transmon_operating_point(config)["transmon_charge_matrix_element"]
    return {
        "transmon_coupling_MHz": (2 * ELEMENTARY_CHARGE / PLANCK
                                  * config["BETA"] * (config["V_ZPF_UV"] * 1e-6)
                                  * n_01 / 1e6),
        "atom_coupling_MHz": atom_coupling,
    }


def calculated_transmon_frequency(config, phi):
    """Return the transmon transition frequency in MHz at applied flux Phi/Phi0."""
    ej = config["EJ_MAX"] * math.hypot(math.cos(math.pi*phi),
                                    config["ASYMMETRY"]*math.sin(math.pi*phi))
    return math.sqrt(8*config["EC"]*ej) - config["EC"]


def calculated_swap_field(config):
    """Total electric field at the atom at the pulse peak."""
    return config["E_SWAP"]


# Former electrode description: E = V/GAP_CM + STRAY_FIELD with these defaults.
LEGACY_GAP_CM = 0.10
LEGACY_STRAY_FIELD = 0.20


def migrate_legacy_electrodes(values):
    """Convert saved V_SWAP/GAP_CM/STRAY_FIELD to the total swap field E_SWAP."""
    if not {"V_SWAP", "GAP_CM", "STRAY_FIELD"} & set(values):
        return values
    values = dict(values)
    voltage = values.pop("V_SWAP", None)
    gap = values.pop("GAP_CM", LEGACY_GAP_CM)
    stray = values.pop("STRAY_FIELD", LEGACY_STRAY_FIELD)
    if voltage is not None and "E_SWAP" not in values:
        try:
            gap, stray, voltage = float(gap), float(stray), float(voltage)
        except (TypeError, ValueError):
            raise ValueError("Invalid legacy electrode voltage, gap or stray field.") from None
        if not gap > 0 or not all(map(math.isfinite, (gap, stray, voltage))):
            raise ValueError("Invalid legacy electrode voltage, gap or stray field.")
        values["E_SWAP"] = voltage / gap + stray
    return values


# Former pulse timing: duration = scale*(2*RAMP + 1/(4 g)), in us, with these defaults.
LEGACY_PULSE_TIMING = {"RAMP": 0.0005, "TC_PULSE_SCALE": 9.664304506350172,
                       "AC_PULSE_SCALE": 3.3585450169623496, "SIM_RAMP": 0.0005}


def _legacy_number(value, label):
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid legacy {label}.") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid legacy {label}.")
    return value


def migrate_legacy_dressing(values):
    """Drop the settings of the removed auxiliary dressing level.

    Files that used it with the drive on described different physics, so they
    are rejected. With the drive off its Rabi and carrier frequencies belonged
    to another transition and are dropped as well.
    """
    auxiliary = [values.pop(key) for key in ("DRESS_UPPER", "DRESS_SPLIT_MHZ", "K_DRESS", "TAU_DRESS")
                 if key in values]
    direct = values.pop("DRESS_DIRECT", 0 if auxiliary else 1)
    try:
        direct, enabled = float(direct), float(values.get("DRESS_ENABLED", 0))
    except (TypeError, ValueError):
        raise ValueError("Invalid legacy microwave dressing switch.") from None
    if direct:
        return
    if enabled:
        raise ValueError("Dressing through an auxiliary Rydberg level was removed; the microwave now "
                         "drives r0 <-> r1 directly. These settings used the auxiliary level and cannot "
                         "be converted. Set DRESS_ENABLED to 0, or enter a direct drive "
                         "(DRESS_FIELD_V_PER_M, DRESS_FREQ_MHZ) and remove DRESS_DIRECT, DRESS_UPPER, "
                         "DRESS_SPLIT_MHZ, K_DRESS and TAU_DRESS.")
    for key in ("DRESS_RABI_MHZ", "DRESS_FREQ_MHZ", "DRESS_FIELD_V_PER_M"):
        values.pop(key, None)


def simultaneous_reference_hold_us(config):
    """Ideal simultaneous exchange time pi/sqrt(g_TC^2+g_AC^2) at the interaction point."""
    phi = config["PHI_SWAP"] if config["CONSTANT_FLUX"] else resonant_flux(config)
    field = calculated_swap_field(config) if config["CONSTANT_FIELD"] else resonant_field(config)
    rates = coupling_strengths(dict(config, PHI_SWAP=phi), field=field)
    return 1/(2*math.hypot(rates["transmon_coupling_MHz"], rates["atom_coupling_MHz"]))


def migrate_legacy_pulse_timing(config, legacy, explicit, couplings):
    """Convert saved pulse multipliers and ramps into the equivalent durations."""
    if {"RAMP", "TC_PULSE_SCALE", "AC_PULSE_SCALE"} & set(legacy):
        ramp = _legacy_number(legacy.get("RAMP", LEGACY_PULSE_TIMING["RAMP"]), "pulse ramp")
        for key, coupling in (("TC", "transmon_coupling_MHz"), ("AC", "atom_coupling_MHz")):
            if f"{key}_PULSE_DURATION_NS" in explicit:
                continue
            scale = _legacy_number(legacy.get(f"{key}_PULSE_SCALE", LEGACY_PULSE_TIMING[f"{key}_PULSE_SCALE"]),
                                   "pulse duration multiplier")
            config[f"{key}_PULSE_DURATION_NS"] = 1000*scale*(2*ramp + 1/(4*couplings[coupling]))
    if "SIM_RAMP" in legacy:
        ramp = _legacy_number(legacy["SIM_RAMP"], "simultaneous ramp")
        if not (config["CONSTANT_FLUX"] and config["CONSTANT_FIELD"]):
            try:
                hold = simultaneous_reference_hold_us(config)
            except ValueError:
                return  # No simultaneous resonance exists; the scale is never used.
            config["SIM_HOLD_SCALE"] *= (2*ramp + hold)/hold


def migrate_legacy_optics(config, legacy):
    """Convert legacy (transition, mapping) frequency pairs to laser detunings.

    The old carrier was mapping - transition - K_r E^2 relative to the
    field-shifted atomic line; it is evaluated at the field where the
    optical pulses run (the effective park field).
    """
    def is_auto(value):
        return value is None or str(value).strip().lower() in ("auto", "none")
    field = effective_controls(config)["E_PARK"]
    for arm, (transition, mapping) in legacy.items():
        if is_auto(transition) and is_auto(mapping):
            continue
        if is_auto(transition) != is_auto(mapping):
            raise ValueError(f"Legacy optical arm {arm} needs both the zero-field transition and mapping "
                             "frequencies, or both set to auto.")
        try:
            transition, mapping = float(transition), float(mapping)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid legacy optical frequency for arm {arm}.") from None
        if not (math.isfinite(transition) and math.isfinite(mapping)):
            raise ValueError(f"Invalid legacy optical frequency for arm {arm}.")
        stark = config["K_R0" if arm == 0 else "K_R1"]
        config[f"OPTICAL_DETUNING_{arm}"] += mapping - transition - stark*field**2


def validate(values):
    if not isinstance(values, dict):
        raise ValueError("Settings must be a JSON object.")
    if "F_SWAP_TARGET" in values:
        raise ValueError("F_SWAP_TARGET has been removed. Remove it from saved settings; "
                         "use PHI_SWAP for the transmon interaction flux. Swap rates come from the couplings.")
    if "F_T_INTERACTION" in values:
        raise ValueError("F_T_INTERACTION is now calculated from PHI_SWAP. "
                         "Replace F_T_INTERACTION with the applied interaction flux PHI_SWAP in saved settings.")
    if "F_T_PARK" in values:
        raise ValueError("F_T_PARK is now calculated from PHI_PARK. "
                         "Replace F_T_PARK with the applied parked flux PHI_PARK in saved settings.")
    if {"G_TC", "G_AC"} & set(values):
        raise ValueError("G_TC/G_AC have ambiguous units. For manual coupling use DIRECT_COUPLING=1 "
                         "and G_TC_MHZ/G_AC_MHZ in g/(2*pi) MHz, or use the physical coupling inputs.")
    if "N_01" in values:
        raise ValueError("N_01 is now calculated from the effective Josephson energy at "
                         "the swap flux and EC. Remove N_01 from saved settings.")
    values = migrate_legacy_electrodes(dict(values))
    migrate_legacy_dressing(values)
    legacy_timing = {key: values.pop(key) for key in LEGACY_PULSE_TIMING if key in values}
    for key in ("F_R12_ZERO", "K_R2", "REL_R12_DIPOLE", "TAU_R2"):
        values.pop(key, None)  # The r2 state was removed from the model.
    if values.pop("CAVITY_TRANSITIONS_MHZ", None):
        warnings.warn("Saved cavity transition overrides were removed. All cavity transitions now use FC.",
                      UserWarning, stacklevel=2)
    try:
        legacy_nc = float(values.pop("NC", 3))
    except (TypeError, ValueError):
        raise ValueError("Invalid legacy cavity level count.") from None
    if not legacy_nc.is_integer() or legacy_nc < 2:
        raise ValueError("Invalid legacy cavity level count.")
    if legacy_nc not in (2, 3):
        warnings.warn("Legacy NC is ignored. Select the cavity and transmon truncation with REDUCED_BASIS.",
                      UserWarning, stacklevel=2)
    has_legacy_switch = 'SWITCH_DESTINATION_COUPLING' in values
    legacy_switch = values.pop('SWITCH_DESTINATION_COUPLING', None)
    if has_legacy_switch:
        try:
            legacy_switch = float(legacy_switch)
        except (TypeError, ValueError):
            raise ValueError('Legacy destination coupling switch must be 0 or 1.') from None
        if legacy_switch not in (0, 1):
            raise ValueError('Legacy destination coupling switch must be 0 or 1.')
        if legacy_switch and 'COUPLING_SWITCH_MODE' not in values:
            warnings.warn('Legacy automatic coupling now uses manual start times; review both times.', UserWarning, stacklevel=2)
        values.setdefault('COUPLING_SWITCH_MODE', 'manual' if legacy_switch else 'always_on')
    if "PULSE_DELAY_NS" in values:
        # Migrate the former shared delay without overwriting explicit new values.
        previous_delay = values.pop("PULSE_DELAY_NS")
        for key in PULSE_DELAY_KEYS:
            values.setdefault(key, previous_delay)
    legacy = values.pop("DISSIPATION", "{}")
    try:
        legacy = json.loads(legacy) if isinstance(legacy, str) else legacy
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid removed DISSIPATION setting.") from exc
    if legacy:
        raise ValueError("DISSIPATION has been removed; remove its nonempty configuration before running.")
    spectrum = values.pop("ATOMIC_SPECTRUM", "{}")
    try:
        spectrum = json.loads(spectrum) if isinstance(spectrum, str) else spectrum
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid removed ATOMIC_SPECTRUM setting.") from exc
    if spectrum:
        raise ValueError("ATOMIC_SPECTRUM has been removed; remove its nonempty configuration before running.")
    optics = values.pop("OPTICAL_SCHEME", "{}")
    try:
        optics = json.loads(optics) if isinstance(optics, str) else optics
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid removed OPTICAL_SCHEME setting.") from exc
    if optics:
        raise ValueError("OPTICAL_SCHEME has been removed; remove its nonempty configuration and set both effective optical frequencies before running.")
    if "OMEGA" in values and "OMEGA_1" not in values:
        values["OMEGA_1"] = values["OMEGA"]
    # Former absolute optical frequencies: only mapping - transition mattered.
    # Converted to OPTICAL_DETUNING_{arm} once the Stark parameters are known;
    # an OPTICAL_DETUNING_{arm} saved with them was an extra carrier offset.
    legacy_optics = {arm: (values.pop(f"OPTICAL_TRANSITION_{arm}", None), values.pop(f"OPTICAL_MAPPING_{arm}", None))
                     for arm in (0, 1)}
    legacy_nt = values.pop("NT", 3)
    try:
        legacy_nt = float(legacy_nt)
    except (TypeError, ValueError):
        raise ValueError("Invalid legacy transmon level count.") from None
    if legacy_nt not in (2, 3):
        raise ValueError("Invalid legacy transmon level count. Expected 2 or 3.")
    legacy_levels = values.pop("RYDBERG_MANIFOLD", [])
    try:
        legacy_levels = json.loads(legacy_levels) if isinstance(legacy_levels, str) else legacy_levels
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid legacy Rydberg manifold.") from exc
    if legacy_levels != []:
        raise ValueError("Additional Rydberg levels configured through RYDBERG_MANIFOLD are unsupported. Remove RYDBERG_MANIFOLD.")
    unknown = set(values) - set(DEFAULTS)
    if unknown:
        raise ValueError("Unknown settings: " + ", ".join(sorted(unknown)))
    config = dict(DEFAULTS)
    config.update(values)
    for _,key,label,_,_,rule in FIELDS:
        if rule == "coupling_mode":
            value = str(config[key]).strip().lower().replace(' ', '_')
            if value == 'automatic':
                warnings.warn('Automatic coupling mode was replaced by manual start times; review both times.', UserWarning, stacklevel=2)
                value = 'manual'  # Legacy automatic mode has no equivalent on/off setting.
            if value not in ('always_on','manual'):
                raise ValueError('Destination coupling must be always_on or manual.')
            config[key] = value
            continue
        if rule == "pulse_shapes":
            config[key] = json.dumps(parse_shapes(config[key]), sort_keys=True)
            continue
        if rule in ("optional_delay", "optional_nonnegative") and (config[key] is None or str(config[key]).strip().lower() in ("auto", "none")):
            config[key] = None
            continue
        try:
            value = float(config[key])
        except (TypeError,ValueError):
            raise ValueError(label + " must be a number.") from None
        if not math.isfinite(value):
            raise ValueError(label + " must be finite.")
        if rule == "positive" and value <= 0:
            raise ValueError(label + " must be greater than zero.")
        if rule in ("nonnegative", "optional_nonnegative") and value < 0:
            raise ValueError(label + " cannot be negative.")
        if rule == "boolean":
            if value not in (0, 1):
                raise ValueError(label + " must be 0 (calculated) or 1 (manual).")
            value = int(value)
        config[key] = value
    migrate_legacy_optics(config, legacy_optics)
    if config["REDUCED_BASIS"] and config["OMEGA_EF"]:
        raise ValueError("The e ↔ f preparation drive requires the full Hilbert basis. "
                         "Turn off Reduced Hilbert basis or set OMEGA_EF to zero.")
    # Peak amplitude in the transition polarization. DIPOLE_ALIGNMENT
    # applies to the cavity field only. Legacy files specify the Rabi frequency.
    rate = DIPOLE_TO_MHZ * config["D_01_EA0"]
    if config["DRESS_FIELD_V_PER_M"] is None:
        config["DRESS_FIELD_V_PER_M"] = config["DRESS_RABI_MHZ"] / rate
    config["DRESS_RABI_MHZ"] = rate * config["DRESS_FIELD_V_PER_M"]
    if not math.isfinite(config["DRESS_RABI_MHZ"]):
        raise ValueError("Microwave amplitude and dipole give a nonfinite Rabi frequency.")
    if not 0 <= config["ASYMMETRY"] < 1:
        raise ValueError("SQUID asymmetry must be between 0 (inclusive) and 1 (exclusive).")
    if config["BETA"] > 1:
        raise ValueError("Capacitive participation beta must be at most 1.")
    if not -1 <= config["DIPOLE_ALIGNMENT"] <= 1:
        raise ValueError("Dipole-field alignment cos(theta) must be between -1 and 1.")
    if not 0 <= config["INPUT_THETA"] <= 180:
        raise ValueError("Input polar angle must be between 0 and 180 degrees.")
    for key, label in (("PHI_SWAP", "Interaction"), ("PHI_PARK", "Parked")):
        if not 0 <= config[key] <= 0.5:
            raise ValueError(label + " transmon flux must be between 0 and 0.5 Phi/Phi0.")
        if calculated_transmon_frequency(config, config[key]) <= 0:
            raise ValueError(label + " flux gives a nonpositive transmon frequency; use a transmon operating point with EJ >> EC.")
    preparation_flux = config["PHI_SWAP"] if config["CONSTANT_FLUX"] else config["PHI_PARK"]
    if (config["OMEGA_EF"] and
            calculated_transmon_frequency(config, preparation_flux) <= config["EC"]):
        raise ValueError("Write preparation flux must give a positive e ↔ f transition frequency when OMEGA_EF is enabled.")
    couplings = coupling_strengths(config)
    for label, value in couplings.items():
        if not math.isfinite(value) or value <= 0:
            raise ValueError(label + " must be finite and greater than zero for swap timing.")
    if legacy_timing:
        migrate_legacy_pulse_timing(config, legacy_timing, values, couplings)
    return config


def pulse_intervals(config, start, transmon_duration, atom_duration, direction="write"):
    """Place rounded pulses with delay = voltage center minus flux center.

    Missing/auto delay preserves historical sequential timing for saved settings.
    Explicit zero aligns centers even when the two pulse widths differ.
    """
    if direction not in ("write", "read"):
        raise ValueError("direction must be write or read")
    delay = config.get(direction.upper()+"_PULSE_DELAY_NS", config.get("PULSE_DELAY_NS"))
    if delay is None or str(delay).strip().lower() == "auto":
        if direction == "write":
            tc = (start, start+transmon_duration)
            ac = (tc[1]+config["GAP"], tc[1]+config["GAP"]+atom_duration)
        else:
            ac = (start, start+atom_duration)
            tc = (ac[1]+config["GAP"], ac[1]+config["GAP"]+transmon_duration)
        return tc, ac
    # Normalize the common time origin so neither pulse overlaps preparation.
    tc_start = -transmon_duration/2
    ac_start = float(delay)/1000-atom_duration/2
    origin = start-min(tc_start, ac_start)
    return ((origin+tc_start, origin+tc_start+transmon_duration),
            (origin+ac_start, origin+ac_start+atom_duration))


def immediate_constant_field_read(config):
    """Whether readout uses a pulsed transmon with no wait after preparation."""
    return (config['CONSTANT_FIELD'] and not config['CONSTANT_FLUX']
            and config.get('IMMEDIATE_CONSTANT_FIELD_READ', 0))


def immediate_constant_flux_read(config):
    """Whether readout starts the electric-field pulse as soon as preparation ends."""
    return (config['CONSTANT_FLUX'] and not config['CONSTANT_FIELD']
            and config.get('IMMEDIATE_CONSTANT_FLUX_READ', 0))


def fixed_control_write_wait(config):
    """Return the fixed wait in ns after the single active exchange pulse."""
    if bool(config['CONSTANT_FIELD']) == bool(config['CONSTANT_FLUX']):
        return None
    constant = 'CONSTANT_FLUX' if config['CONSTANT_FLUX'] else 'CONSTANT_FIELD'
    if config.get(f'IMMEDIATE_{constant}_WRITE'):
        return 0.0
    return config.get(f'{constant}_WRITE_WAIT_NS')


def fixed_constant_field_write_wait(config):
    """Return the fixed write wait when the flux is the only pulsed control."""
    return fixed_control_write_wait(config) if config['CONSTANT_FIELD'] else None


def fixed_constant_flux_intervals(config, preparation_end, atom_duration, direction):
    """Return fixed timing for the electric-field pulse, when requested."""
    if not config['CONSTANT_FLUX'] or config['CONSTANT_FIELD']:
        return None
    if direction == 'write':
        wait = fixed_control_write_wait(config)
        if wait is None:
            return None
        gap = wait/1000
    elif direction == 'read':
        if not immediate_constant_flux_read(config):
            return None
        gap = config['GAP']
    else:
        raise ValueError('direction must be write or read')
    end = preparation_end + atom_duration
    flux_marker = preparation_end if direction == 'write' else end
    return (flux_marker, flux_marker), (preparation_end, end), end + gap


def constant_field_intervals(config, start, transmon_duration, direction):
    """Estimate exchange timing when the atomic field has no voltage pulse."""
    couplings = coupling_strengths(config)
    field = calculated_swap_field(config)
    atom_detuning = float(AtomicModel(config).transition(field)) - config['FC']
    atom_frequency = math.hypot(atom_detuning, 2 * couplings['atom_coupling_MHz'])
    atom_half_swap = 1 / (2 * atom_frequency) if atom_frequency else 0.
    transmon_detuning = calculated_transmon_frequency(config, config['PHI_SWAP']) - config['FC']
    transmon_frequency = math.hypot(transmon_detuning, 2 * couplings['transmon_coupling_MHz'])
    transmon_half_swap = 1 / (2 * transmon_frequency) if transmon_frequency else 0.
    if direction == 'write':
        fixed_wait = fixed_constant_field_write_wait(config)
        if fixed_wait is not None:
            flux_start = max(0., start - config['GAP'])
            flux_end = flux_start + transmon_duration
            return (flux_start, flux_end), (flux_end, flux_end), flux_end + fixed_wait/1000
        if config['CONSTANT_FLUX']:
            first = transmon_half_swap
            period = 1 / transmon_frequency if transmon_frequency else 0.
            atom_start = (first + max(0, math.ceil((start - first) / period)) * period
                          if period else start)
            tc = (start, atom_start)
        else:
            tc = (start, start + transmon_duration)
            atom_start = tc[1] + config['GAP']
        ac = (atom_start, atom_start + atom_half_swap)
    elif direction == 'read':
        if immediate_constant_field_read(config):
            tc_start = max(0., start - config['GAP'])
            ac = (tc_start, tc_start)
            tc = (tc_start, tc_start + transmon_duration)
        else:
            ac = (start, start + atom_half_swap)
            tc_start = ac[1] + config['GAP']
            tc = (tc_start, tc_start + (transmon_half_swap if config['CONSTANT_FLUX'] else transmon_duration))
    else:
        raise ValueError('direction must be write or read')
    return tc, ac, max(tc[1], ac[1]) + config['GAP']


def write_mapping_arms(config, start, optical0, optical1):
    """Write-mapping intervals of the h0-r0 and h1-r1 arms.

    By default both arms start together. With WRITE_MAPPING_END_ALIGNED the
    shorter arm is delayed so both end together: the time reverse of the
    readout, whose arms start together. With an always-on atom-cavity
    coupling this keeps the h0-r0 arm from mapping r0 while the photon is
    still being absorbed.
    """
    if config.get("WRITE_MAPPING_END_ALIGNED", 0):
        end = start + max(optical0, optical1)
        return (end-optical0, end), (end-optical1, end)
    return (start, start+optical0), (start, start+optical1)


def derived(config):
    c=effective_controls(validate(config))
    couplings=coupling_strengths(c)
    operating_point=transmon_operating_point(c)
    park_frequency = calculated_transmon_frequency(c, c["PHI_PARK"])
    swap_field = calculated_swap_field(c)
    swap_flux = c["PHI_SWAP"]
    tc_duration = c["TC_PULSE_DURATION_NS"]/1000
    ac_duration = c["AC_PULSE_DURATION_NS"]/1000
    delays = {}
    for direction in ("write", "read"):
        tc, ac = pulse_intervals(c, 0., tc_duration, ac_duration, direction)
        delays[direction+"_pulse_delay_ns"] = 1000*((ac[0]+ac[1])/2-(tc[0]+tc[1])/2)
    return {
        **delays,
        **couplings,
        **operating_point,
        "transmon_park_frequency_MHz": park_frequency,
        "transmon_ef_drive_frequency_MHz": park_frequency - c["EC"],
        "swap_field_V_per_cm": swap_field,
        "swap_flux": swap_flux,
        "transmon_swap_detuning_MHz": (
            operating_point["transmon_interaction_frequency_MHz"] - c["FC"]),
        "atom_swap_detuning_MHz": float(AtomicModel(c).transition(swap_field))-c["FC"],
        "optical_detuning_0_MHz": optical_detuning(c, 0),
        "optical_detuning_1_MHz": optical_detuning(c, 1),
        "optical_pi_pulse_us": 1/c["OMEGA"],
        "optical_pi_pulse_1_us": 1/c["OMEGA_1"],
        "transmon_swap_frequency_MHz": 2*couplings["transmon_coupling_MHz"],
        "atom_swap_frequency_MHz": 2*couplings["atom_coupling_MHz"],
        "transmon_swap_hold_us": 1/(4*couplings["transmon_coupling_MHz"]),
        "atom_swap_hold_us": 1/(4*couplings["atom_coupling_MHz"]),
        "transmon_pulse_duration_us": tc_duration,
        "atom_pulse_duration_us": ac_duration,
        "cavity_Q": 2*math.pi*c["FC"]*c["T1_C"],
        **dressing_diagnostics(c, swap_field),
    }


def dressing_diagnostics(config, field):
    """Dressing shift, admixture and DC-field sensitivity at the swap field."""
    atom = AtomicModel(config)
    step = 1e-4
    slope = float(atom.transition(field+step)-atom.transition(field-step))/(2*step)
    curvature = float(atom.transition(field+step)-2*atom.transition(field)
                      + atom.transition(field-step))/step**2
    result = {"atom_field_slope_MHz_per_V_per_cm": slope,
              "atom_field_curvature_MHz_per_V2_per_cm2": curvature}
    if atom.microwave:
        result.update({
            "dressing_rabi_MHz": config["DRESS_RABI_MHZ"],
            "dressing_detuning_MHz": float(atom.dressing_detuning(field)),
            "dressing_shift_MHz": float(atom.dressing_shift(field)),
            "dressing_admixture": float(atom.dressing_admixture(field)),
        })
    return result


def load(path):
    return validate(json.loads(Path(path).read_text()))
