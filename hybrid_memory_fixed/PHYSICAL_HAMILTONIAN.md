# Atomic and optical Hamiltonian inputs

Atomic energies use quadratic Stark shifts and atom–cavity couplings remain
constant during each run. The optical model uses independent effective
h0/r0 and h1/r1 Rabi frequencies (OMEGA and OMEGA_1, in MHz) with separate
carrier frequencies and sin-squared pulse durations 1/OMEGA and 1/OMEGA_1
in microseconds. Both mapping pulses start together and the stage ends after
the longer pulse.

For each arm, OPTICAL_DETUNING_0/1 (MHz, default 0) is the effective
two-photon laser frequency minus the h-to-Rydberg transition, evaluated at the
field where the optical pulses run (the park field, or the interaction field
with a constant field). Zero means resonant. Only this difference enters the
rotating-frame Hamiltonian, so no absolute optical frequency is needed.
Saved settings with the former OPTICAL_TRANSITION_0/1 and OPTICAL_MAPPING_0/1
pairs load as mapping - transition - K_Rj E_park^2 (plus any legacy offset).

The same effective detuning applies to preparation, write and read. The
solver removes absolute carrier frequencies using a rotating frame. Entered
frequencies do not identify the atom, calculate the two individual lasers, or
include hyperfine field shifts, intermediate-state light shifts or spontaneous
optical scattering. The existing Rydberg splitting and energy model remain
separate inputs and should be checked for consistency with the chosen states.

Saved settings with only OMEGA assign that value to both arms. Empty legacy
OPTICAL_SCHEME and ATOMIC_SPECTRUM settings are accepted; nonempty settings
are rejected because those advanced models have been removed.
