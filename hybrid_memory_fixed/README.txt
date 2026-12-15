Simulation basis
================
The full basis uses transmon g, e and f, cavity Fock states |0>, |1> and
|2>, and six atomic states (h0, h1, r0, r1, loss and one unwanted Rydberg
state). The joint Hilbert space has dimension 54. In Numerics, Reduced
Hilbert basis (REDUCED_BASIS=1 in JSON) keeps g/e, cavity |0>/|1>, and all
six atomic states for a dimension of 24. Transfer plots show the basis.
The v20 preset enables the reduced basis.
Microwave dressing (DRESS_ENABLED) couples r0 and r1 directly with a continuous
microwave and adds no atomic state. Every Rydberg level (r0, r1, unwanted)
decays to loss with its lifetime; r1 does not relax into r0.
With both microwave drives off, the SWAP and optical mapping terms keep
logical inputs in the zero- and one-excitation sectors. With dressing on,
check reduced-basis fidelity against the full basis.

A nonzero e-f preparation drive requires the full basis. The e-f frequency is
approximately the flux-dependent g-e frequency minus EC (E_C/h in MHz).
The oscillator ladder gives the f-to-e matrix element a factor of sqrt(2)
in cavity exchange and relaxation. Cavity frequency (FC) sets each adjacent
Fock transition. Report peaks are maxima over the sampled times.

In Cavity & transmon, set the write preparation e ↔ f Rabi frequency (OMEGA_EF
in JSON, in MHz) to enable the selective microwave drive. Its sin-squared
envelope lasts as long as the first optical preparation pulse, 1/OMEGA us.
Its carrier is resonant at nominal PHI_PARK, or PHI_SWAP with CONSTANT_FLUX.
For a nominal pi pulse, set OMEGA_EF equal to OMEGA (100 MHz by default).
To see the excitation from an initially excited transmon, set INPUT_THETA
to 180 degrees and run Transmon to atom. The transfer plots and reports show
the f population as leakage from the logical g/e subspace.

OMEGA_EF defaults to zero. Saved NC and NT values of 2 or 3 load without
changing basis selection.
Saved F_R12_ZERO, K_R2, REL_R12_DIPOLE, and TAU_R2 entries are ignored.

Previous workflow notes and original six-state calibration follow.
----------------------------------------------------------------

Keep backend.py, hybrid_panel.py and hybrid_settings.py in the same folder.
Start the parameter panel: python backend.py
Direct plots without the panel: python backend.py --run

Flux and electric-field pulses now make a rounded excursion with no plateau:
w(t) = sin^2(pi*(t-start)/T) inside each swap interval, zero outside.
The applied flux is PHI_PARK + (PHI_SWAP-PHI_PARK)*w(t); the total electric
field is E_PARK + (E_SWAP-E_PARK)*w(t). Stray-field compensation is retained.
Both controls reach their interaction value at the midpoint and return to park
with zero endpoint slopes. Readout uses the same shapes; timing is controlled
by the relative pulse delay below.
Optical pulses retain their existing sin-squared envelopes.
Readout h1 ↔ r1 laser phase (READ_OPTICAL_PHASE_1_DEG) sets the relative
phase of the second optical arm when preparing sequential readout. The
v20 preset calibrates it for zero delay between operations.
These finite pulses have a nonzero spectral width, not exactly one frequency.
Stage durations are T_TC = TC_PULSE_SCALE*(pi/(2*g_TC) + 2*RAMP) and
T_AC = AC_PULSE_SCALE*(pi/(2*g_AC) + 2*RAMP). The multipliers independently
stretch the rounded pulses; RAMP contributes to the reference time before scaling.
The resonant hold time is only a reference: the pulse peaks pass beyond bare
resonance, producing two coherent passages through resonance per pulse.
The couplings, peak controls and durations have been calibrated using the full,
always-on-coupling Hamiltonian for writing and independent readout. The rounded
shape, 5 us storage, lifetimes and dephasing rates are retained. This is a local
numerical calibration of an illustrative model, not an experimental calibration
or proof of a global optimum. The idealized destination-switch option changes
that Hamiltonian for selected constant-control runs, so the original
calibration does not carry over unchanged. Residual coherent errors and finite dissipation
prevent exactly 100% fidelity. Changing device inputs requires recalibration.
Restart the panel and select Reset defaults to use the new values. Loading old
settings retains saved values; absent pulse multipliers take the new defaults.
For the former unscaled rounded pulses, explicitly set both multipliers to 1.

Rounded-pulse calibration (default parameters in hybrid_settings.py):
PHI_SWAP=0.26588630919611617, V_SWAP=0.3923668021130249 V,
BETA=0.04, E_ZPF_V_PER_M=0.8 V/m, OMEGA/(2*pi)=100 MHz,
TC_PULSE_SCALE=9.664304506350172, AC_PULSE_SCALE=3.3585450169623496.
The TC pulse lasts 228.834 ns, the AC pulse 85.383 ns, and each optical
pulse 10 ns. Peak detunings are -53.7114 MHz (TC) and -20.0464 MHz (AC).
The optical envelopes remain sin-squared; faster optical pulses reduce exposure
to loss and unwanted exchange while mapping. All loss rates are unchanged.

Fidelities are unconditional joint overlaps with the intended input encoded
in the destination qubit. No ideal-|+> phase calibration or output phase
correction is applied. Deterministic relative-phase errors count as transfer
errors. Earlier phase-corrected superposition benchmarks no longer describe
these scores; rerun simulations to obtain current fidelities.

The default output is two independent state-transfer windows:
transmon to atom and atom to transmon. The write figure summarizes total write
time, rounded swap pulse durations, final joint fidelities for g/e/+,
and selected-input coherence and residual populations in a table. The selected
input is identified by its Bloch angles below the figure. The read figure has
a matching table of storage hold, readout and combined duration, rounded pulse durations, final joint fidelities for
the two logical basis inputs and +, selected-input transmon coherence, cavity
photons, atom reset h0 population, and residual atomic populations. Metrics include
configured noise; fidelity uses no phase correction or postselection.
For writing, the input is (alpha|g> + beta|e>) tensor |0,h0>, and the
target is |g,0> tensor (alpha|h0> + beta|h1>).
For reading, the input is |g,0> tensor (alpha|h0> + beta|h1>), prepared
independently of writing, then evolved at the parked operating point for
STORAGE before retrieval. The target is (alpha|g> + beta|e>) tensor |0,h0>.
All read fidelities, output columns, residual populations and CSV traces include
this hold, without resetting or renormalizing the stored state. The plotted
retrieval time starts at zero AFTER the hold. No phase correction is applied. Set STORAGE=0 for readout only.
Fidelity is <target|rho|target>, including the required empty source and
cavity vacuum. Residual excitation, loss and decoherence count as errors.
The + target tests coherence as well as population, including deterministic
relative-phase errors. No output phase correction is applied.
No conditioning on successful transfer or postselection is applied.
The write summary and output columns include writing followed by STORAGE.
It separately reports the selected input's fidelity immediately after writing
and after storage. The write dynamics plot still shows only the short transfer
sequence. All other write-table state metrics are evaluated after storage.
The read figure measures storage plus readout from an independently prepared atom.
With --save, hybrid_transfer_write_fidelity.csv and
hybrid_transfer_read_fidelity.csv contain time and the three fidelities.

Use --roundtrip explicitly for the separate write/store/read diagnostic.
That mode retains the hold-time sweep, atomic storage curves, transmon
return and direct-transmon reference. A high return overlap can result
from an excitation that never entered the atom. Its six-state atomic mean
approaches 1/3 for an unchanged-transmon bypass. With --save, that sweep
is exported to hybrid_storage_fidelity.csv.
Run python backend.py --leakage-scan for the separate preparation diagnostic.
Both retain the original 3D basis-output columns: input state, joint output
state, and probability.
Each input/output plot includes the two logical basis inputs and the coherent
equal superposition "+". Olive columns show intended logical outputs; gold
columns show other outputs. "Other" includes wrong Rydberg, residual excitation,
and loss. Uncorrected joint fidelities for all three inputs are printed
below each figure; populations alone do not establish superposition fidelity.
Write columns are evaluated after mapping and the STORAGE hold. Round-trip columns use
the complete state after writing and storage, and are labeled by the ORIGINAL
TRANSMON input (g/e/+), not an independently prepared memory input.
Read columns use an independently prepared atomic input after the STORAGE hold. The selected
superposition's uncorrected overlap is reported below each figure.

Requires a Python installation with Tk, plus:
python -m pip install "qutip>=5,<6" numpy matplotlib

The panel starts the backend path supplied by backend.py, so it does not
depend on the old codetest.py filename. Plot exports remain optional.

Couplings default to calculation from physical inputs. Direct information for
coupling enables optional manual input. The Coupling
parameters tab takes beta (capacitive participation), V_ZPF_UV (local cavity
zero-point voltage in microvolts), D_01_EA0 (transition dipole magnitude in elementary charge times
Bohr radius), E_ZPF_V_PER_M (local cavity zero-point electric field in V/m),
and DIPOLE_ALIGNMENT (cosine of the dipole/field angle).

The approximate transmon formula is n_01 = [EJ(Phi_swap)/(32 EC)]^(1/4),
where EJ(Phi) = EJ_MAX * sqrt(cos(pi Phi/Phi0)^2 + ASYMMETRY^2 sin(pi Phi/Phi0)^2).
EC and EJ are both entered in frequency units. The applied swap flux
sets the effective EJ and the resulting n_01.
The formulas are g_TC = 2 e beta V_zpf [EJ(Phi_swap)/(32 EC)]^(1/4) / hbar and
g_AC = |d_01| E_zpf |cos(theta)| / hbar. The calculated couplings are g/(2*pi) in MHz;
the Hamiltonian uses g in rad/us. Swap hold times use these same calculated
couplings. The current defaults give approximately 11.0 MHz and 10.2 MHz, respectively.
Voltage and field inputs are local vacuum RMS amplitudes; the static electrode
field used for Stark tuning is separate. No cavity geometry or atomic wave
functions are solved. Supply the selected atomic transition dipole. The
transmon coupling is evaluated at the swap point and remains constant during
flux ramps; the atomic coupling also remains constant during a run.
Zero coupling (including perpendicular alignment) is rejected because the
transfer schedule requires finite swap times. Defaults remain illustrative.

Settings JSON stores the physical inputs. Older files containing G_TC/G_AC
must be updated to the physical inputs above; old coupling values are
rejected with an explanation rather than used as overrides. Saved settings
containing N_01 must remove that key; it is now derived from the device inputs.

Verify the coupling calculation and backend integration:
python -m unittest discover -s hybrid_memory_fixed -p 'test_*.py'
(Run from the repository root.)

Swap frequencies are calculated from the couplings: f_swap = 2*g/(2*pi).
The coupling tab displays both TC and AC swap frequencies and nominal holds,
updated when parameters change. There is no editable swap-frequency input.
The applied interaction flux PHI_SWAP (Phi/Phi0) is an independent input on
0 <= PHI_SWAP <= 0.5. The transmon resonance is calculated from it:
EJ(phi) = EJ_MAX*sqrt(cos(pi*phi)^2 + d^2*sin(pi*phi)^2),
f_T(phi) = sqrt(8*EC*EJ(phi)) - EC, with EC and EJ in MHz.
The default peak flux passes beyond the 5000 MHz interaction resonance.
The parked flux PHI_PARK is also an input on 0 <= PHI_PARK <= 0.5;
its resonance frequency is calculated with the same forward relation.
The default parked flux preserves the previous 5800 MHz parked resonance.
The interaction frequency is displayed live and can be detuned from the cavity.
The coupling is evaluated at this transmon operating point and determines
the nominal resonant reference time pi/(2*g_TC). Read and write use the same rounded shape.
The atomic swap voltage V_SWAP remains an independent input. Its field is
E_swap = V_SWAP/GAP_CM + STRAY_FIELD; the atomic transition can be detuned.
Reducing FC by 100 MHz increases both peak detunings by +100 MHz. Changing FC alone
does not retune either transition or change the nominal swap holds.
The panel reports both detunings. Detuning reduces excitation transfer.
When Hold flux constant or Hold electric field constant is enabled, write and
read use sampled timing searches. The objective is the mean unconditional
joint fidelity over the six cardinal input states, with no phase correction.
The Couplings tab has a destination coupling on/off control for standard
transfers with at least one constant control. On keeps the coupling active
throughout. Off enables separate write/read coupling start times in ns, measured
from the start of the respective transfer. The destination coupling is then
zero until that time and turns on instantaneously. This idealized model assumes
suitable switchable hardware and is not implied by a constant flux or field.
The red line marks the switch; it is not a photon measurement. Legacy automatic
switch settings load as manual with the saved manual times (zero if missing);
review these times before running. With neither control constant, this control
does not change the standard fully pulsed model.
With constant flux only and a destination switch enabled, the atomic voltage
pulse begins at the switch time, or after preparation if that is later; writing
then searches the final mapping start. With always_on, writing varies the
atom-pulse start. Reading varies
the final cleanup start. With constant field, writing varies the mapping
start; reading varies the flux-pulse start, or the cleanup start when flux is
also constant. Constant controls retain their entered values. The result shows
the sampled window and whether the best result is at its boundary. This is
not a global optimum or a guarantee for every input. Before a matching run the
preview shows nominal timing; afterward it shows the actual searched controls.
Round-trip return can reward states that
never left the transmon. Fully pulsed controls retain configured timings.
The Cavity and transmon tab also displays the interaction and parked
detunings live, and identifies whether the interaction is resonant or detuned.
Old F_SWAP_TARGET JSON entries must be removed. Replace F_T_INTERACTION
with PHI_SWAP, and F_T_PARK with PHI_PARK, in saved settings; frequency
overrides are rejected explicitly.

Parking applies PHI_PARK and compensates the specified stray field at
E_PARK; optical carrier phases remain calibrated to the parked energies.
Swap reference durations are recomputed from the couplings.
Output phases are not corrected; phase errors reduce the reported fidelity.

Each parameter tab includes typeset equations describing its implemented
model and units. The larger panel shows inputs and equations side by side
without parameter scrolling and with the initial window sized to the screen.
Run/Stop and settings controls stay visible below the compact parameter tabs.
Numerics has a separate Parameter sweep subtab. Equations resize to the available width. The numerical tab documents the
master equation, state-space truncation, and integration-step setting.

Historical plateau-pulse benchmark (does not apply to the rounded pulses):
BETA=0.01, E_ZPF_V_PER_M=0.08, OMEGA=20 MHz, RAMP=0.0005 us.
The previous BETA=0.1 gave g_TC/(2*pi)=27.70 MHz. At the 800 MHz park
detuning its spectator interaction shifted the cavity by roughly 0.96 MHz,
comparable to or larger than the old g_AC/(2*pi)=0.512 MHz. Bare atomic
resonance therefore did not produce a complete swap. Smaller participation
reduces this shift to about 0.0096 MHz; the larger local atomic vacuum field
and shorter optical pulses reduce time exposed to loss. Coherence times,
unwanted-level coupling, the full Hamiltonian, and joint fidelity definitions
are retained. These are illustrative model defaults, not a calibrated device.
Finite losses and residual coherent errors prevent exactly unit fidelity.
Restart the panel and choose Reset defaults; loaded older settings retain
their own parameter values.
Round-trip return and atomic storage are scored against uncorrected joint
targets, using the full state and no postselection. Historical results using
a calibrated phase correction must be regenerated for comparison.

Detuning diagnostic: inspect the atomic storage curves and the excited-input
write probability, as well as retrieval from independently prepared atomic h1.
The red excited-input transfer curve shows the joint probability of
|g,0,h1> after writing and holding; it approaches zero when transfer fails.
The round-trip figure and console also report the selected input's atomic
joint fidelity BEFORE retrieval, ahead of the transmon return overlaps.
Round-trip return alone does not prove transfer: an excitation can remain on
the transmon throughout write/store/read and return a large overlap.
The atomic target excludes that excited-transmon bypass. A six-state average
need not vanish when writing fails: an unchanged |g,0,h0> component still
overlaps some intended targets. For the exact unchanged-input bypass the joint
atomic six-state mean is 1/3, while excited-input write fidelity is zero and
round-trip return fidelity is one. No values are forced to zero or normalized
by transfer success. These curves characterize the configured write-and-hold
protocol; failed writing cannot establish the intrinsic atomic memory lifetime.

Codex assistant:
Install the Codex CLI if it is not already on PATH, then run codex login in a
terminal and sign in with ChatGPT. Restart the panel from that terminal. In the
Assistant tab click Check Codex, then ask your question. Each request
uses a separate codex exec session and the CLI's built-in default model.
No MCP server, Python dependency, or API key is required.
For macOS GUI launches with a limited PATH, the panel also searches common CLI
installation directories and the architecture-matching Codex executable bundled
with the OpenAI VS Code/VS Code Insiders extension. PATH installations take
precedence; the newest executable extension version is selected as a fallback.
An existing signed-in extension installation does not need a separate CLI install.

Clear chat and cavity-frequency permission:
Clear chat removes the assistant conversation, draft question, pending proposal,
preview and old run context. It cancels any pending assistant answer or search
and ignores late replies. Current panel settings, main simulations, plot windows
and saved files remain unchanged. New questions use current panel values; a new
simulation automatically attaches fresh numerical reports again.
Vary cavity frequency is enabled by default in the Assistant tab. Target searches
can then vary FC within a declared positive interval compatible with the transmon
and atom model, while retaining constant field/flux locks. Uncheck it to hold the
current entered FC fixed for the search. Old FC values in chat do not lock it.
A fixed field that predicts a nonpositive atomic transition remains outside the
assumed level ordering; allowing FC to vary does not remove that model issue.

Fixed field/flux constraints:
Enabling Hold electric field constant locks V_SWAP, electrode gap, stray field,
E_PARK and the constant-field switch for assistant proposals and searches.
Likewise, constant flux locks the entered flux and parked-flux settings.
You can still edit these fields manually. The assistant cannot silently retune
them across trials. Search results list the preserved controls and actual
atomic/cavity detuning. A request to keep the field constant requires the
constant-field option to be enabled first.
When the quadratic Stark model predicts a nonpositive atomic transition at the
locked field, target searches report the model-validity problem and preserve
all constraints instead of searching for an artifact or claiming success.
Tiny imaginary roundoff in fidelity expectations is accepted, while significant
imaginary components, nonfinite values and out-of-range probabilities are rejected.

Target fidelity search:
Write an explicit goal in Your question, such as "Find settings reaching at least
80% fidelity", then click Ask assistant. The question starts a local multi-parameter
search directly, without a Codex request. Cancel answer stops the search worker.
Sequential searches jointly explore PHI_SWAP, V_SWAP, TC_PULSE_SCALE and
AC_PULSE_SCALE. Bounds cover reachable resonance-crossing peaks within 200 MHz
and pulse multipliers 0.4 to 25. Physics-based transferred-calibration seeds,
staged Powell searches and a bounded differential-evolution fallback are used,
with at most 320 screening evaluations. Simultaneous searches vary shared pulse duration,
optical rate, gap and applicable ramp. Constant entered peak controls are locked.
Noiseless endpoint populations screen candidates efficiently. The application
then validates up to three candidates using the full ordinary noisy calculations,
including the requested storage, uncorrected logical 0/1/+ fidelities and
configured tolerance grid. Device inputs, noise, storage, logical input and basis/solver settings remain
fixed. Cavity frequency may vary when its Assistant checkbox is enabled. Only a fully validated
minimum fidelity meeting the requested target produces an Apply proposal.
A budget limit or a failed candidate is never reported as achieving the target.
This is a bounded search, not a global optimum or proof for all qubit inputs or
unsampled errors. Logs, screening trace, full reports and result.json are stored
under output/assistant_searches. Searches may take several minutes; the worker
timeout is 40 minutes. Applying found values remains a separate preview/action.

Numerical checks before trial suggestions:
Test trial values is enabled by default in the Assistant tab. When the assistant
proposes a concrete control change, the application simulates the captured current
and proposed configurations in separate background workers before displaying the
answer. Exact bare-resonance references are already calculated from the model and
do not require a transfer-performance test.
The comparison uses the same ordinary or simultaneous model, requested direction(s),
noise, storage, input, basis, solver settings and tolerance bounds as the panel.
The score is the minimum logical 0/1/+ joint fidelity across requested directions,
using sampled tolerance minima if bounds are nonzero. Selected-input fidelities
are also shown. No output phase correction is applied.
Only a score increase above 0.001 percentage points enables a tested Apply proposal.
A worse or effectively unchanged candidate is reported without an Apply proposal.
This compares two configurations; it is not an optimizer or a guarantee for every
qubit input. Changing device/noise/storage/input/basis/tolerance assumptions is
excluded from this automated control comparison. Turn the checkbox off for manual,
explicitly untested advice. Numerical checks can take minutes; Cancel answer stops
the worker. Logs, full numerical reports and comparison.json are saved to unique
output/assistant_checks folders. The numerical timeout is 20 minutes per configuration;
the separate Codex response timeout remains three minutes. No panel values change
and no result windows open during testing. Preview/apply remains a separate action.

Applying assistant suggestions:
When an answer proposes one concrete set of changes, Apply suggested values is
enabled. Click it to review parameter names, current/proposed values, units,
reason and evidence category. Click Apply values in that preview to update the
panel. This does not run a simulation or rewrite previous numerical results.
Invalid or inactive controls are rejected. Editing settings or changing Output
since the answer requires a fresh proposal. Values cannot be applied while a
calculation is active. The assistant CLI still has read-only file access.
Valid parameter values are not proof of improved transfer; evaluate the proposal
with Run simulation. Answers without an explicit proposal leave Apply disabled.

The assistant retains the last six completed questions/answers with their captured
settings for follow-ups. It receives protocol-specific active controls and exact
bare-resonance references computed by the model. These references are not optimized
pulse settings. Sequential pulse multipliers are unused in simultaneous mode.
When the latest run is a sequential parameter sweep, verified point reports with
matching fixed settings provide the best tested values, ranked by the lowest
logical 0/1/+ fidelity across the requested directions. Partial sweeps are labeled
incomplete. These results are not global optima or tolerance worst-case rankings.
The language model cannot run optimization itself: without matching numerical evidence it
must distinguish untested trials from measured improvements. Suggested pulse
changes still require simulation; restoring pulse scales to 1 is not a calibration.

Each question includes validated current inputs, units, calculated quantities,
and the latest simulation's original settings, mode, status and last 3,000
characters of console output, separately from current edits. New panel runs
also automatically export full numerical reports to unique folders under
output/assistant_runs, even when Also save plots/data is unchecked. Reports
include selected-input joint-fidelity and coherence traces, all eight population/
photon-number traces, flux and voltage controls, detunings, stage timing, exact
summary values, displayed tables and logical basis-output probabilities/fidelities.
Write dynamics end before storage; after-storage values are reported separately.
Read dynamics start after the storage hold, from an independently prepared atom.
Every basis-output column is labeled, including wrong Rydberg and remaining other.

Each assistant question includes a preview of up to 33 points per trace, full-grid
sampled minima/maxima with their times, and paths to full-resolution JSON files
which Codex may read for closer inspection. Previews can miss narrow features;
extrema describe the exported grid rather than continuous time. The assistant
does not receive screenshot images. Reports are published atomically as each
direction finishes computing, before the blocking plot windows close. The panel
shows when reports are available; ask again after another direction finishes.
New runs use new folders, and report settings must match the original run.
Stopped/failed runs may have partial reports, which retain that run's status.
Old runs made before this feature have no numerical reports; run a new simulation.
Reports remain on disk after closing the panel for inspection.

Codex may read
relevant project source and documentation. It cannot see the screen or automatically
inherit this chat. Context and files read by Codex are sent to OpenAI; internet
access is required and your ChatGPT plan's Codex usage limits apply. This is not
free offline inference. API-key authentication is rejected, inherited OpenAI API
key variables are removed, and ChatGPT authentication is required for execution.

The CLI runs with a read-only sandbox and no interactive approvals. It is
instructed not to edit files or run simulations. User CLI configuration is not
loaded for these requests (authentication is retained), so personal MCP servers
and custom model settings are not inherited. The final answer appears when Codex
finishes; a three-minute timeout and Cancel answer terminate the request's
process group. Existing Codex sessions are not stopped. Connection checks and answers
run in background workers so the panel remains usable.

Check the assistant without making network requests:
  python -m unittest discover -s hybrid_memory_fixed -p 'test_*assistant.py'
  python -m unittest discover -s hybrid_memory_fixed -p 'test_simulation_output.py'

Fixed experimental tolerances:
The Experimental tolerances tab accepts absolute +/- bounds FC_TOL, FT_TOL,
FA_TOL (MHz), FLUX_TOL (Phi/Phi0), and EFIELD_TOL (V/cm). Defaults are zero.
Nonzero tolerances automatically add shaded sampled ranges to the ordinary
Both transfer directions, Transmon to atom and Atom to transmon figures.
A standalone scan comparing final results remains available through the CLI:
python hybrid_memory_fixed/backend.py --tolerance-scan --config settings.json
Use --no-show for unattended runs; --save also exports the summary plot.

The scan tests all combinations of -bound, zero and +bound for each nonzero
axis: 3^N points, up to 243. Each error remains fixed throughout a scenario.
Flux and total-field errors apply at park and during both transfer pulses;
field error is an uncompensated residual, not a changed voltage command.
The flux relation remains periodic and is not clipped at the nominal 0-0.5
input range. FT_TOL and FA_TOL add residual transition-frequency shifts on top
of flux/Stark shifts; avoid double-counting one physical source of error.
FC_TOL shifts cavity photon energy in the fixed nominal rotating frame.
Optical carriers, couplings and pulse timings retain their nominal calibration.
No phase correction is applied. There is no random sampling or per-point
retuning. Dissipation remains enabled and separate from these static errors.

The chart and console show nominal, best sampled and worst sampled joint
fidelities for the selected Bloch-angle input, independently for write+storage
and storage+read. Read starts from an independently prepared atomic input.
These are NOT guaranteed global extrema or statistical confidence bounds:
interior/off-grid extrema can be missed. Different directions may have their
best/worst at different offsets. All offsets and results are saved automatically
to a unique output/tolerance_runs folder (or the panel's run report folder),
in tolerance_scan.json.

Ordinary transfer figures show nominal population/control lines with shaded
sampled pointwise min/max ranges. Summary tables have Metric, Nominal and
With tolerances columns. Outcome metrics have sampled min/max ranges, including
the three logical-input fidelities, selected-input coherence and residual
populations. Write end-state metrics include storage; read includes storage
before retrieval. All input fidelities use uncorrected output states.
Pulse timings remain fixed, so their tolerance cells show a dash.
Combined populations are summed within each realization before taking extrema.
The nominal comparison retains configured loss and dephasing. Basis-output
columns in the 3D plot remain nominal. Exported write fidelity
traces end before storage; the summary uses the final state after the
storage hold. Read trajectories include the hold before retrieval time zero.
The detuning bands subtract the ACTUAL cavity frequency, including FC error.
Electrode voltage is the commanded voltage and does not change with residual
field error; that error affects field, Stark detunings and quantum dynamics.
A pointwise envelope can switch between different fixed-error realizations;
it is not one physical trajectory, a confidence interval or a guaranteed bound.
Panel numerical reports include full-resolution selected_input_tolerance_ranges
traces and the final best/worst offsets under summary.tolerance_ranges.
With zero tolerances, no extra simulations are run and outcome intervals
collapse to their nominal values; timing cells still show a dash.


Interactive pulse preview:
The Pulses and input state tab has a Live preview beside the parameter fields.
The Equations and notes subtab retains the model reference. Choose Write or Read;
selecting one direction in the main Output selector also selects it in the preview.
Control pulses and detunings update as parameters change. Set timing with the
write/read pulse-delay fields; there is no separate delay slider in the preview.
Before a run the preview shows nominal controls, which can differ from searched
constant-control timing. Once a matching write or read report is produced, the
preview displays that run's actual control traces, pulse times and idealized
coupling-switch marker. For Both transfer directions it selects the direction
of the most recently produced plot; use the selector to inspect the other.
With constant electric field and pulsed flux, enable Start readout flux pulse
immediately after optical preparation to bypass the readout timing search.
The configured operation gap still applies between the flux pulse and cleanup.
Enable Start write optical mapping immediately after flux pulse to bypass the
write timing search and apply the final optical pulses as the flux pulse ends.
With that option off, enter a fixed Write mapping wait after flux pulse or use
auto for the sampled mapping-time search.
With constant flux and a pulsed electric field, the Cavity & transmon tab
offers the equivalent controls. Start the readout electric-field pulse
immediately after optical preparation to use a fixed readout schedule.
The operation gap still applies between the field pulse and readout cleanup.
Start write optical mapping immediately after the electric-field pulse, or
enter a fixed Write mapping wait in ns with that option off. Both fixed
write schedules start the field pulse at the end of preparation. Use auto
with the write checkbox off for sampled write timing. Manual coupling
switch times are applied independently of the fixed pulse schedule.
Changing settings returns the preview to nominal until a matching run exists.
In Manual coupling mode the preview also marks the entered switch time in red;
the remaining nominal pulse timings are finalized by the simulation.
For pulsed controls, pulse overlap and peak-to-peak delay are displayed in ns.
Drag the time cursor or click a plot to inspect flux, voltage, and detunings.
The preview contains only control and detuning plots; it does not run a background
population simulation. The plot toolbar supports zoom and export. The preview timeline ends after
optical mapping and excludes the storage hold. Use Run simulation for populations, loss,
coherence, calibrated fidelity and the full tolerance analysis.

Relative pulse delay (replaces the panel's Simultaneous resonance checkbox):
The Pulses and input state tab has two independent fields, in nanoseconds:
- WRITE_PULSE_DELAY_NS: transmon to atom.
- READ_PULSE_DELAY_NS: atom to transmon.
Each is defined as
    delay = voltage pulse center - flux pulse center.
0 aligns the centers; positive delays voltage relative to flux; negative
puts voltage first. The sign convention is the same for write and read.
Both controls keep their sin-squared shape. Their existing width multipliers
and entered peak flux/voltage remain independently adjustable. No automatic
resonance retuning occurs when editing the delay. Zero delay recovers the
previous simultaneous-resonance waveform when both widths match its shared
duration and both peak values are set to cavity resonance.
The first control pulse starts after optical preparation plus GAP; the entire
pair is shifted to keep both pulses after preparation, including negative
delays. Optical mapping starts after BOTH pulses have ended plus GAP.
Thus overlapping, separated, and reversed-order pulses use the same full
Hamiltonian, dissipation model, plots, and tolerance calculations.

Each field independently accepts auto (the default), preserving calibrated sequential timing: flux then
voltage for writing, voltage then flux for reading, separated by GAP. Old
settings files without delay fields retain this behavior. The former shared
PULSE_DELAY_NS setting is copied to both fields when loading; explicit new
write/read values take precedence. Numeric delays
are saved with settings, supported by parameter sweeps and assistant comparisons,
and reported as actual peak offsets for each direction. This is a timing delay,
not the optical carrier phase or input quantum-state phase.
The Output menu selects only the transfer direction; there is no separate
simultaneous mode or checkbox in the panel. The historical --simultaneous CLI
and SIM_HOLD_SCALE/SIM_RAMP settings remain available for old scripts only;
The two delay fields apply to ordinary write/read runs, not that legacy CLI mode.

Legacy simultaneous shared-cavity resonance (CLI only):
Use --simultaneous and optionally --simultaneous-direction write/read/both.
The Simultaneous resonance controls set the pulse duration multiplier (default 1)
and ramp reference (default 0.0005 us). Both controls use aligned sin-squared
excursions, just like sequential mode, with no flat hold. Each starts and ends
at park with zero slope and reaches cavity resonance only at the midpoint.
The shared duration is SIM_HOLD_SCALE*(2*SIM_RAMP+pi/sqrt(g_TC^2+g_AC^2)).
SIM_RAMP contributes to the duration; it is not a separate rise/fall segment.

Optional constant controls (available for sequential and simultaneous modes):
- Cavity and transmon: enable Hold flux constant at entered value (CONSTANT_FLUX=1).
- Atom and electrodes: enable Hold electric field constant at entered voltage
  (CONSTANT_FIELD=1).
These options are independent and default to off. Enable either or both.
Constant flux uses the entered PHI_SWAP. Constant electric field uses the
entered V_SWAP / GAP_CM + STRAY_FIELD, so the voltage stays at V_SWAP.
These values are held during preparation, exchange, mapping and storage,
including when detuned from the cavity. No automatic retuning is performed.
Only the corresponding parking input is disabled; the constant value stays editable.
Optical carriers follow the actual preparation/mapping field. Couplings use
the active interaction flux. The nominal field includes stray-field compensation.
In simultaneous mode a control whose option is off retains its rounded sin-squared
waveform; if both options are on, SIM_RAMP is unused and disabled.
Only controls that remain pulsed in simultaneous mode require reachable cavity resonance.
Turning options off restores pulsed controls.
Both cavity couplings remain active throughout. The cavity is explicitly
simulated; there is no direct transmon-atom exchange term.

The ideal exchange reference time is pi/sqrt(g_TC^2+g_AC^2), with angular
g in rad/us, starting from |e,0,r0>. This is a constant-resonance
reference, not a guaranteed swap time for rounded pulses. The multiplier
stretches the entire rounded pulse, including the ramp-reference contribution.
With both controls constant the ramp reference is omitted. Rounded tuning and
exchange during optical pulses and gaps can shift the full protocol optimum. Sequential timing retains the existing scales.
Even at exact resonance, unequal coupling magnitudes limit ideal exchange
to 4*g_TC^2*g_AC^2/(g_TC^2+g_AC^2)^2; full exchange requires equal magnitudes.
The reported limit excludes optical preparation/mapping, dissipation and storage.
The legacy CLI supports transmon to atom, atom to transmon, or both independent
directions. The panel uses the relative-delay control described above instead of
a protocol checkbox.
Write starts with a transmon input, maps to the atom, and then applies STORAGE.
Read starts with an independently prepared atomic input, applies STORAGE first,
excites both memory arms to Rydberg states, exchanges through the shared cavity,
and returns the atom to h0. Both couplings remain active throughout.
Fidelity is the unconditional joint overlap with |g,0,atomic target> for write
or |transmon target,0,h0> for read. No output phase correction is applied.
Each direction has its own controls, detuning, dynamics, summary and 3D joint
output figure. Read trace time starts after storage. Nonzero experimental
tolerances add sampled shaded ranges and a With tolerances summary column
in both directions. The same fixed-error grid as sequential transfer is used;
pulse timings, couplings and optical carriers remain nominal.
Ranges are sampled extrema, not confidence intervals or guaranteed bounds.
Assistant numerical reports use write.json and read.json. Optional saved exports
use hybrid_simultaneous.png/json for write and hybrid_simultaneous_read.png/json
for read, so running both does not overwrite the first direction.
CLI: python hybrid_memory_fixed/backend.py --run --simultaneous
Add --simultaneous-direction read or --simultaneous-direction both as needed.
Unattended: add --no-show; numerical exports: add --save.
Checks: python -m unittest discover -s hybrid_memory_fixed -p 'test_simultaneous.py'

Parameter sweeps:
In Numerics, find Optional and set Parameter sweep to On. Select a parameter
(PHI_SWAP by default) and set start, stop and step. Choose Both transfer
directions, Transmon to atom, or Atom to transmon in Output, then click
Run simulation. Set Parameter sweep to Off for ordinary single runs. The
sweep controls are hidden while off; Reset defaults also turns sweeping off.
Simultaneous resonance and the separate tolerance scan output are available
while sweeping is off. The current
inputs in all other tabs form the baseline. PHI_SWAP sweeps the pulse peak;
PHI_PARK sweeps the parked flux. A negative step runs a descending sweep.
Points follow start+n*step; stop is included only when reached. All points
are validated before starting; the limit is 501 points. Stop calculation
terminates the sweep and its active solver process on macOS/Linux.

Each point uses a freshly loaded model, including recalculated frequencies,
couplings and derived pulse durations. No output phase correction is applied. No pulse optimization is performed. Configured experimental tolerances are
scanned at each sweep point, holding that point's nominal calibration fixed. The summary
metric is selected-input unconditional joint fidelity with configured noise.
Write includes subsequent storage; read uses an independently prepared atomic
input with storage before retrieval. Write traces end before storage; final
write fidelity includes storage. Read trace time starts after storage.

CSV/JSON summaries and per-point JSON dynamics (fidelities and populations)
are always saved to a unique output folder. Completed points survive a stopped
run; check status and completed count against total_points before use.
Sweep figures use the ordinary transfer layout, including controls, detunings,
populations, summary table and 3D basis outputs. An in-figure slider and
Previous/Next buttons select the precomputed sweep point and update every
panel together. Each direction has its own figure. Click Export summary in
either figure to save parameter_sweep_summary.json in the run folder. It
includes the summary table, numerical metrics, configured tolerance results
and 3D basis probabilities for every completed point and direction. The
figure shows the saved path. Also save plots/data adds
a PNG of the initial point for each direction; use the figure toolbar to save
other selected points. Per-point files include the full figure report. Panel output is saved under
output/assistant_runs; CLI output defaults to output/sweep_runs.

CLI example:
python hybrid_memory_fixed/backend.py --parameter-sweep --sweep-parameter PHI_SWAP --sweep-start 0.26 --sweep-stop 0.27 --sweep-step 0.001 --sweep-direction both --no-show --save

Sweep tolerances:
Nonzero bounds in Experimental tolerances also apply during parameter sweeps.
Each point tests the Cartesian -bound/zero/+bound grid around its own nominal
model, using fixed nominal couplings and timing within that point, without phase correction.
The sweep slider updates shaded flux/detuning/population ranges and the
With tolerances summary column. 3D output columns remain nominal. These are
sampled extrema, not guaranteed continuous bounds or statistical confidence
intervals. All-zero bounds retain nominal output without extra simulations.
CSV and summary JSON also include final fidelity low/high columns per direction.
The cost multiplies by 3^N scenarios per point per direction for N nonzero bounds.

Direct coupling inputs:
In Coupling parameters, enable Direct information for coupling to enter
transmon–cavity and atom–cavity coupling magnitudes directly as g/(2*pi) in
MHz. Both must be finite and positive. Physical coupling fields are disabled
while manual mode is selected. Turn the button off to restore calculated
couplings. The equations and live coupling/timing display follow the mode.
The mode and values are saved with settings and numerical reports.
CLI/config keys: DIRECT_COUPLING=1, G_TC_MHZ and G_AC_MHZ; the default
DIRECT_COUPLING=0 retains the physical-input formulas. Older settings without
these keys continue to use calculated couplings. Ambiguous legacy G_TC/G_AC
keys remain rejected. Manual values apply to sequential and simultaneous
Hamiltonians, swap timing, tolerance scans and parameter sweeps. Flux and
voltage continue to set detuning; changing coupling does not retune resonance
or optimize pulses. Manual-coupling sweeps require manual mode enabled.

Enable Simultaneous resonance in Coupling parameters to reveal its hold
multiplier and ramp duration in the same tab. The separate constant-control options are in the transmon and atom tabs. The equations, live resonance
summary and Output selection follow the toggle. There is no separate
Simultaneous resonance tab. Calculated/manual coupling selection and manual
strengths are retained. Turning the toggle off selects sequential writing.
If parameter sweeping was on, enabling simultaneous resonance turns it off
and reports this in the status line. Click Run simulation when ready.

Simulation progress:
The panel shows a 0–100% bar based on completed calculation stages, including
logical inputs, tolerance scenarios, transfer directions and sweep points.
Stages are weighted work units, not a wall-clock estimate; a percentage can
pause during a long solver call. The bar reaches 100% when results and figures
are ready, before blocking plot windows close. New runs reset it to zero.
Stopping or failing a calculation preserves its last percentage.
CLI --progress emits structured HYBRID_PROGRESS events for panel consumption.

Stopping a calculation:
The panel Stop calculation button requests a cooperative stop at the next
solver output sample or calculation stage. Completed figures remain open,
and the latest available trajectory is plotted through its last calculated
sample, with the calculation stage and stopped status in the title. This
may be a calibration or logical-input trajectory, as identified by the stage.
Partial trajectories are not final transfer fidelities. The report folder
contains stopped_trajectory.png and stopped_trajectory.json when available.
Parameter sweeps retain completed points and show the interrupted trajectory.
If stopped before any samples are available, the console reports that fact.
Run becomes available again as soon as calculation stops or finishes. Starting
a new simulation automatically closes the previous run's plot windows. Closing
the panel also closes its active simulation and result windows.

The standard lifetime and pure-dephasing channels are included. Additional loss and noise settings have been removed.

Physical Hamiltonian: see PHYSICAL_HAMILTONIAN.md and physical_hamiltonian_example.json.
The atomic model uses quadratic Stark shifts and constant coupling. The main
panel sets separate effective optical Rabi frequencies for h0/r0 and h1/r1.
Their sin-squared pulses have separate durations and carrier frequencies. The
panel accepts measured zero-field transition frequencies and fixed effective
two-photon mapping frequencies for each arm, in MHz. Existing Stark coefficients
shift the transition with electric field. Set both frequencies for an arm to
auto to use the nominal transition instead. The model does not calculate
intermediate-state light shifts or scattering.

Phase-sensitive assistant search
-------------------------------
Explicit numerical fidelity targets are screened against logical 0, 1 and +
inputs in each requested direction, including noiseless storage. Excited-state
population alone is insufficient: a phase-flipped superposition must fail.
For the ordinary quadratic sequential model the search now varies optical
Rabi frequency and idle time as well as exchange peaks and duration scales.
A fast isolated two-level calculation supplies pulse seeds only; it never
certifies fidelity. A carrier-cycle seed for the optical duration helps avoid
incompatible write/read phases. All proposals still require full noisy model
validation with the original storage, noise, basis, and tolerance settings.
No output phase rotation, population renormalization, or omitted unwanted
Rydberg levels are used to improve the reported scores.

For nonoverlapping sequential pulses, noiseless screening composes exact
pulse propagators in the invariant zero/one-excitation sectors and reuses
unchanged pulses during timing searches. Overlapping pulses use the direct
solver. Standard figure calculations remain the independent full-model
validation. Parked Lindblad blocks up to dimension 256 use dense exponentials,
which avoid the measured sparse exponential-action bottleneck at large detuning.


Detailed pulse shapes
---------------------
Use Edit pulse shapes on Pulses & input to customize optical arm 0, optical
arm 1, transmon flux and atomic voltage separately. Add, update, or remove
peaks in the table, or load the two-peak example as a starting point. Each is a sin² window
multiplied by a baseline plus any Gaussian peaks and a seeded sampled noise
waveform. Gaussian centers and widths are fractions of pulse duration; their
amplitudes and the noise amplitude are relative to the corresponding nominal
control amplitude. Negative values reverse the signed envelope or excursion.
The 65 noise samples are linearly interpolated and tapered to zero at the pulse
boundaries. A seed makes a channel repeatable; each pulse of a channel uses the
same normalized waveform. This is a fixed waveform imperfection, not a stochastic
bath or a new noise realization per run.

Shapes are not renormalized: the peak and area change, and nominal pi-pulse and
swap timing are not automatically recalibrated. Shapes apply in write, read,
and simultaneous modes; held-constant flux or voltage bypasses its pulse shape.
The solver may reduce its maximum step to resolve narrow peaks or noise samples.
Compare further solver-step reductions for quantitative convergence.


Control studies
===============

Run from the repository root with the same Python environment as backend.py.
Pass --config settings.json to use saved device and pulse settings.

  python hybrid_memory_fixed/backend.py --control-study ratio --ratios 0.5 1 2 --save
  python hybrid_memory_fixed/backend.py --control-study optimize --optimization-budget 24 --save
  python hybrid_memory_fixed/backend.py --control-study speed --duration-scales 0.75 1 1.25 --save
  python hybrid_memory_fixed/backend.py --control-study regime --ratios 0.5 1 2 --atomic-couplings 5 10 20 --save

Ratio and optimize use the configured protocol by default. Speed and regime
compare pulsed flux and field, constant flux, constant field, and both controls
constant, all with always-on coupling. Use --protocols to choose modes. The
choices are configured, pulsed, constant-flux, constant-field, constant-both,
switched-flux, switched-field, switched-both, and simultaneous. The switched
modes use the configured manual switch times. Simultaneous tunes both pulsed
controls to bare resonance and requires both transitions to reach the cavity
frequency. Constant modes use the entered flux or voltage and existing timing
rules, including fixed or immediate timing options.

The sweep holds g_AC/(2*pi) at its configured strength unless --atomic-couplings
is supplied in MHz. The regime default samples half, equal and twice that
strength. At each point the backend uses explicit couplings with
g_TC = ratio * g_AC so the hardware point stays fixed while pulse controls vary.
Duration scales multiply the configured exchange pulse scales. Constant
controls have no pulse envelope to stretch, and their existing timing rules
can yield the same duration at several scales.

Joint optimization uses bounded local trials of the active flux and voltage
peaks, their widths, write/read center delays when both are pulsed, optical
Rabi frequencies and the inter-operation gap. The simultaneous protocol
varies the common exchange duration, optical Rabi frequencies and gap.
Entered constant control values, pulse shape definitions, manual switch
times, storage, and the dissipation model are retained. Each valid trial
uses the noisy backend, and the configured pulse schedule is included as the
baseline. The search maximizes the lower of the write and read six-state means,
breaking exact score ties by the shorter total transfer time. The returned
settings can be loaded directly for a standard run. For a simultaneous
optimization, load the settings with --simultaneous --simultaneous-direction both.
Add --optimization-budget N to a ratio, speed, or regime study to optimize each
point with the same local evaluation budget.

Fidelities are uncorrected, unconditional joint overlaps. Write is scored after
storage, and independent read is scored after retrieval from a separately
prepared atomic input that experienced the same hold. The speed figure sums
the two active transfer windows and excludes storage. Its Pareto frontier
compares the sampled points, including valid pulse trials when optimization is
enabled. The regime diagram ranks the best sampled score per protocol at each
hardware point and reports tied winners within 0.000001 fidelity. Its cells
represent sampled settings. Dissipation is included at nominal controls.
Tolerance bounds stay in the settings for separate tolerance studies.

Reports include individual cardinal fidelities, transfer times, the chosen
settings, and optimization trials where applicable. JSON and CSV go to a
unique folder under output/control_studies by default. Use --assistant-output
DIR for a specific destination, --save for PNG export, and --no-show to run
without plot windows. The optimization also exports loadable settings JSON.
