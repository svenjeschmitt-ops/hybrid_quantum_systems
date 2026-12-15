"""Select a 87Rb Rydberg pair for the hybrid memory with ARC.

The memory model (atomic_model.py) needs, for its lower/upper Rydberg pair
r0 -> r1 and one optically co-excited neighbour ("wrong"):

    F_A_ZERO       zero-field r0 -> r1 frequency (MHz, r1 above r0)
    K_R0, K_R1     quadratic Stark coefficients, shift/h = K E^2, MHz/(V/cm)^2
    K_WRONG        same for the neighbour
    F_WRONG_SPLIT  E(wrong) - E(r0) (MHz)
    REL_WRONG_DIPOLE  optical amplitude ratio wrong/r0 for the r0 laser
    D_01_EA0       |<r1|d_q|r0>| for the cavity polarisation (e a0)
    TAU_R0, TAU_R1, TAU_WRONG  lifetimes including blackbody decay (us)
    E_SWAP         total electric field that puts r0 -> r1 on cavity resonance

ARC (Alkali.ne Rydberg Calculator, Sibalic et al., CPC 220, 319 (2017))
supplies energies, dipole matrix elements and lifetimes. Stark coefficients
are second-order perturbation sums for the chosen m_j with a static field
along z; they are valid only well below the field where neighbouring levels
mix, which the script reports and checks (E_res / E_valid).

Run:  python rydberg_arc.py [--config base.json] [--output pair.json]
The written JSON is a complete settings file for ``backend.py --config``.
"""
import argparse
import csv
import json
import math
from pathlib import Path

from hybrid_settings import DEFAULTS, validate, derived
from atomic_model import DIPOLE_TO_MHZ

L_NAMES = "SPDF"
# Lowest physical n of each l for rubidium (ARC rejects lower ones).
MIN_N = {0: 5, 1: 5, 2: 4, 3: 4}


def label(n, l, j):
    return f"{n}{L_NAMES[l]}{int(2*j)}/2"


def j_values(l):
    return (0.5,) if l == 0 else (l - 0.5, l + 0.5)


class PairFinder:
    def __init__(self, mj=0.5, q=0, temperature=4.0, sum_range=20):
        from arc import Rubidium87  # slow first import; keep local
        self.atom = Rubidium87()
        self.mj, self.q = mj, q
        self.temperature = temperature
        self.sum_range = sum_range
        self._stark = {}

    # -- elementary quantities -------------------------------------------
    def frequency_MHz(self, lower, upper):
        return self.atom.getTransitionFrequency(*lower, *upper) / 1e6

    def dipole(self, a, mja, b, mjb, q):
        return self.atom.getDipoleMatrixElement(*a, mja, *b, mjb, q)

    def stark(self, state, mj=None):
        """Return (K in MHz/(V/cm)^2, E_valid in V/cm) for state at m_j (default self.mj).

        Delta nu = sum_k (d_k e a0 F / h)^2 / (nu_state - nu_k), F along z.
        E_valid: field where the largest |V_k| / |Delta nu_k| reaches 0.2,
        beyond which the quadratic (perturbative) Stark model fails.
        """
        mj = self.mj if mj is None else mj
        if (state, mj) in self._stark:
            return self._stark[(state, mj)]
        n, l, j = state
        if abs(mj) > j:
            raise ValueError(f"m_j={mj} not allowed for {label(*state)}")
        per_vcm = DIPOLE_TO_MHZ * 100.0  # MHz per (e a0 * V/cm)
        total, mixing = 0.0, 0.0
        for lk in (l - 1, l + 1):
            if lk < 0 or lk > 3:
                continue
            for jk in j_values(lk):
                if abs(jk - j) > 1 or abs(mj) > jk:
                    continue
                for nk in range(max(MIN_N[lk], n - self.sum_range), n + self.sum_range + 1):
                    d = self.dipole(state, mj, (nk, lk, jk), mj, 0)
                    if d == 0:
                        continue
                    gap = -self.frequency_MHz(state, (nk, lk, jk))  # nu_state - nu_k
                    total += (d * per_vcm) ** 2 / gap
                    mixing = max(mixing, abs(d) * per_vcm / abs(gap))
        result = (total, 0.2 / mixing if mixing else math.inf)
        self._stark[(state, mj)] = result
        return result

    def lifetime_us(self, state, temperature=None):
        t = self.temperature if temperature is None else temperature
        return 1e6 * self.atom.getStateLifetime(*state, temperature=t,
                                                includeLevelsUpTo=state[0] + 15)

    # -- optical access ------------------------------------------------------
    def optical_route(self, state):
        """Laser route from 5S1/2 and the amplitude of that final step."""
        n, l, j = state
        if l == 1:
            return "1-photon 5S1/2 (UV)", self.dipole((5, 0, .5), self.mj, state, self.mj, 0)
        # S and D: ladder through 5P3/2 (780 nm + ~480 nm), same m_j / pi light.
        return "2-photon via 5P3/2", self.dipole((5, 1, 1.5), self.mj, state, self.mj, 0)

    def wrong_level(self, r0, r1):
        """Nearest other level excited by the r0 laser (same route and parity)."""
        n, l, _ = r0
        if l == 1:
            pool = [(m, 1, jj) for m in range(n - 2, n + 3) for jj in j_values(1)]
        else:
            pool = [(m, ll, jj) for m in range(n - 3, n + 4) for ll in (0, 2)
                    for jj in j_values(ll) if m >= MIN_N[ll]]
        pool = [s for s in pool if s not in (r0, r1) and abs(self.mj) <= s[2]]
        _, a0 = self.optical_route(r0)
        best = None
        for s in pool:
            _, a = self.optical_route(s)
            if abs(a) < 1e-12 * max(abs(a0), 1e-300):
                continue  # dipole-forbidden for this polarisation
            split = self.frequency_MHz(r0, s)
            if best is None or abs(split) < abs(best[1]):
                best = (s, split, abs(a / a0))
        return best

    # -- candidate search ----------------------------------------------------
    def candidates(self, fc, n_range, window, min_park, field_margin, detuning=0.0):
        """Pairs Stark-tunable to fc + detuning within the perturbative regime."""
        found = []
        for n in range(*n_range):
            for l in (0, 1, 2):
                for j in j_values(l):
                    r0 = (n, l, j)
                    if abs(self.mj) > j:
                        continue
                    for l1 in (l - 1, l + 1):
                        if l1 < 0 or l1 > 2:
                            continue
                        for n1 in range(n - 3, n + 4):
                            if n1 < MIN_N[l1]:
                                continue
                            for j1 in j_values(l1):
                                r1 = (n1, l1, j1)
                                if abs(j1 - j) > 1 or abs(self.mj + self.q) > j1:
                                    continue
                                f0 = self.frequency_MHz(r0, r1)
                                if not (0 < f0 and abs(f0 - fc) <= window):
                                    continue
                                c = self._evaluate(r0, r1, f0, fc + detuning)
                                if c is not None:
                                    c["park_ok"] = abs(f0 - fc) >= min_park
                                    c["field_ok"] = c["e_res"] <= field_margin * c["e_valid"]
                                    found.append(c)
        return found

    def _evaluate(self, r0, r1, f0, target):
        k0, v0 = self.stark(r0)
        k1, v1 = self.stark(r1, self.mj + self.q)
        dk = k1 - k0
        if dk == 0 or (target - f0) / dk < 0:
            return None  # Stark shift moves the transition away from the target
        e_res = math.sqrt((target - f0) / dk)
        e_valid = min(v0, v1)
        d = abs(self.dipole(r0, self.mj, r1, self.mj + self.q, self.q))
        if d == 0:
            return None
        return dict(r0=r0, r1=r1, f0=f0, k0=k0, k1=k1, e_res=e_res,
                    e_valid=e_valid, d01=d)

    def complete(self, c, e_zpf):
        """Add the expensive lifetimes, the wrong level and the coupling."""
        c["tau0"] = self.lifetime_us(c["r0"])
        c["tau1"] = self.lifetime_us(c["r1"])
        c["tau0_0K"] = self.lifetime_us(c["r0"], 0)
        c["tau1_0K"] = self.lifetime_us(c["r1"], 0)
        c["route0"], _ = self.optical_route(c["r0"])
        c["route1"], _ = self.optical_route(c["r1"])
        wrong, split, ratio = self.wrong_level(c["r0"], c["r1"])
        c["wrong"], c["split"], c["rel_dipole"] = wrong, split, ratio
        c["k_wrong"] = self.stark(wrong)[0]
        c["tau_wrong"] = self.lifetime_us(wrong)
        c["g_MHz"] = DIPOLE_TO_MHZ * c["d01"] * e_zpf
        return c


def merit(c, omega):
    """Rank: shortest Rydberg lifetime, penalised by Stark-field headroom used
    and by optical leakage when the wrong level lies within the laser Rabi
    frequency omega (MHz)."""
    return (min(c["tau0"], c["tau1"]) * (1 - c["e_res"] / c["e_valid"])
            * min(1.0, abs(c["split"]) / omega))


def design_dressing(finder, pair, base, detuning_target, field, dress_detuning, target_choice):
    """Microwave dressing that puts the dressed r0 -> r1 transition at
    FC + detuning_target with the static field fixed at `field` (V/cm).

    For each auxiliary level dipole-coupled to the dressed level, choose the
    dressing detuning |Delta| = dress_detuning and solve the Rabi frequency
    from the exact two-level shift (sqrt(Delta^2 + Omega^2) - |Delta|)/2.
    """
    fc = base["FC"]
    bare = pair["f0"] + (pair["k1"] - pair["k0"]) * field**2
    needed = fc + detuning_target - bare  # shift of the transition (MHz)
    targets = ("r0", "r1") if target_choice == "auto" else (target_choice,)
    others = [pair["r0"], pair["r1"], pair["wrong"]]
    options = []
    for name in targets:
        state = pair[name]
        mj = finder.mj + (finder.q if name == "r1" else 0)
        k_t = pair["k0"] if name == "r0" else pair["k1"]
        shift = needed if name == "r1" else -needed  # level shift of the target
        if shift == 0:
            continue
        n, l, j = state
        for la in (l - 1, l + 1):
            if la < 0 or la > 2:
                continue
            for na in range(n - 3, n + 4):
                for ja in j_values(la):
                    aux = (na, la, ja)
                    if na < MIN_N[la] or aux in others or abs(ja - j) > 1 or abs(mj) > ja:
                        continue
                    d = abs(finder.dipole(state, mj, aux, mj, 0))  # pi microwave
                    if d == 0:
                        continue
                    split = finder.frequency_MHz(state, aux)
                    k_a = finder.stark(aux, mj)[0]
                    # A level shift of sign s needs the auxiliary on the opposite side.
                    delta = -math.copysign(dress_detuning, shift)
                    rabi = math.sqrt((2*abs(shift) + dress_detuning)**2 - dress_detuning**2)
                    frequency = math.copysign(1, split) * (split + (k_a - k_t)*field**2 - delta)
                    if frequency <= 0:
                        continue
                    # Other one-photon transitions the dressing field could drive.
                    clashes = []
                    for src in others:
                        for lb in (src[1] - 1, src[1] + 1):
                            if lb < 0 or lb > 3:
                                continue
                            for nb in range(src[0] - 4, src[0] + 5):
                                for jb in j_values(lb):
                                    dst = (nb, lb, jb)
                                    if nb < MIN_N[lb] or abs(jb - src[2]) > 1 or (src == state and dst == aux):
                                        continue
                                    off = abs(abs(finder.frequency_MHz(src, dst)) - frequency)
                                    if off < rabi + 100:
                                        clashes.append(f"{label(*src)}->{label(*dst)} ({off:.0f} MHz off)")
                    cavity_gap = abs(frequency - fc)
                    admixture = (1 - dress_detuning/math.hypot(dress_detuning, rabi))/2
                    options.append(dict(
                        target=name, aux=aux, split=split, k_aux=k_a, d=d, rabi=rabi,
                        frequency=frequency, delta=delta, admixture=admixture,
                        field_V_per_m=rabi/(DIPOLE_TO_MHZ*d), clashes=clashes,
                        cavity_gap=cavity_gap, tau=None))
    for o in options:
        o["tau"] = finder.lifetime_us(o["aux"]) if not o["clashes"] and o["cavity_gap"] > 500 else None
    usable = [o for o in options if o["tau"] is not None]
    usable.sort(key=lambda o: (o["field_V_per_m"], -o["tau"]))
    return needed, options, usable


def settings_for(c, base, keep_coupling=False):
    """Full settings: base config with the ARC-derived atomic block.

    keep_coupling rescales the cavity zero-point field so g_AC keeps the
    base value despite the (much larger) real Rydberg dipole.
    """
    out = dict(base)
    if keep_coupling:
        g_base = DIPOLE_TO_MHZ * base["D_01_EA0"] * base["E_ZPF_V_PER_M"] * abs(base["DIPOLE_ALIGNMENT"])
        out["E_ZPF_V_PER_M"] = g_base / (DIPOLE_TO_MHZ * c["d01"] * abs(base["DIPOLE_ALIGNMENT"]))
        c = {**c, "g_MHz": g_base}
    e_res = c["e_res"]
    out.update({
        "F_A_ZERO": round(c["f0"], 4),
        "K_R0": c["k0"], "K_R1": c["k1"], "K_WRONG": c["k_wrong"],
        "F_WRONG_SPLIT": round(c["split"], 4),
        "REL_WRONG_DIPOLE": round(c["rel_dipole"], 6),
        "D_01_EA0": round(c["d01"], 3),
        "G_AC_MHZ": c["g_MHz"],
        "TAU_R0": round(c["tau0"], 3), "TAU_R1": round(c["tau1"], 3),
        "TAU_WRONG": round(c["tau_wrong"], 3),
        "E_SWAP": e_res,
    })
    return validate(out)


def describe(c):
    return (f"{label(*c['r0'])} -> {label(*c['r1'])}: f0={c['f0']:.2f} MHz, "
            f"K0={c['k0']:.4g}, K1={c['k1']:.4g} MHz/(V/cm)^2, "
            f"E_res={1000*c['e_res']:.3g} mV/cm (valid < {1000*c['e_valid']:.3g}), "
            f"d01={c['d01']:.1f} e a0")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", help="Base settings JSON (cavity FC, E_ZPF ...).")
    p.add_argument("--output", help="Where to write the settings JSON of the selected pair.")
    p.add_argument("--n-min", type=int, default=30)
    p.add_argument("--n-max", type=int, default=120)
    p.add_argument("--mj", type=float, default=0.5, help="m_j of r0 (static field along z).")
    p.add_argument("--q", type=int, default=0, choices=(-1, 0, 1),
                   help="Cavity polarisation: 0 = pi (along static field), +-1 = sigma.")
    p.add_argument("--temperature", type=float, default=4.0,
                   help="Blackbody temperature for lifetimes (K).")
    p.add_argument("--window", type=float, default=1000.0,
                   help="Max |F_A_ZERO - FC| considered (MHz).")
    p.add_argument("--min-park-detuning", type=float, default=100.0,
                   help="Min zero-field detuning from the cavity, so the parked atom is idle (MHz).")
    p.add_argument("--field-margin", type=float, default=1.0,
                   help="Require E_res <= margin * E_valid (perturbative Stark regime).")
    p.add_argument("--keep-coupling", action="store_true",
                   help="Rescale E_ZPF_V_PER_M so g_AC stays at the base config's value.")
    p.add_argument("--swap-detuning", type=float,
                   help="Atom-cavity detuning at the swap field (MHz); default: the base config's value.")
    p.add_argument("--dress", choices=("none", "r0", "r1", "auto"), default="none",
                   help="Design continuous microwave dressing of r0, r1 or the better of both.")
    p.add_argument("--dress-field", type=float, default=0.0,
                   help="Static total field with dressing (V/cm); 0 removes first-order field sensitivity.")
    p.add_argument("--dress-detuning", type=float, default=1000.0,
                   help="|Delta| of the dressing microwave from the auxiliary transition (MHz).")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--pick", type=int, default=1, help="Rank of the pair to write (1 = best).")
    args = p.parse_args()

    base = DEFAULTS
    if args.config:
        base = json.loads(Path(args.config).read_text(encoding="utf-8"))
    base = validate(base)
    fc = base["FC"]
    detuning = (derived(base)["atom_swap_detuning_MHz"] if args.swap_detuning is None
                else args.swap_detuning)
    min_park = 0.0 if base["CONSTANT_FIELD"] else args.min_park_detuning
    print(f"Swap-field atom-cavity detuning target: {detuning:+.3f} MHz"
          + ("; constant field, so no parked-detuning requirement" if base["CONSTANT_FIELD"] else ""))
    print(f"Cavity FC = {fc:g} MHz; E_zpf = {base['E_ZPF_V_PER_M']:g} V/m; "
          f"m_j = {args.mj:g}, q = {args.q}; T = {args.temperature:g} K", flush=True)
    print("Loading ARC (first import can take minutes) ...", flush=True)
    finder = PairFinder(args.mj, args.q, args.temperature)
    print("Scanning Rb-87 Rydberg pairs ...", flush=True)
    tunable = finder.candidates(fc, (args.n_min, args.n_max + 1), args.window,
                                min_park, args.field_margin, detuning)
    found = [c for c in tunable if c["park_ok"] and c["field_ok"]]
    if not found:
        print(f"\nNo pair is both parked >= {min_park:g} MHz from the cavity and "
              f"tunable within E_res <= {args.field_margin:g} E_valid. Closest pairs:")
        tunable.sort(key=lambda c: c["e_res"] / c["e_valid"])
        for c in tunable[:args.top]:
            print("  " + describe(c) + f"; E_res/E_valid = {c['e_res']/c['e_valid']:.2f}")
        raise SystemExit("Lower --min-park-detuning, raise --field-margin, or change FC.")
    # Lifetimes are slow: complete the pairs with the most field headroom first.
    found.sort(key=lambda c: c["e_res"] / c["e_valid"])
    shortlist = found[:max(3 * args.top, args.pick)]
    print(f"{len(found)} feasible pairs; computing lifetimes for {len(shortlist)} ...", flush=True)
    ranked = sorted((finder.complete(c, base["E_ZPF_V_PER_M"]) for c in shortlist),
                    key=lambda c: -merit(c, base["OMEGA"]))

    head = (f"{'#':>2} {'r0 -> r1':<17}{'F_A_ZERO':>10}{'K_R0':>11}{'K_R1':>11}"
            f"{'E_res':>9}{'E_valid':>9}{'d01':>8}{'g/2pi':>7}{'tau0':>7}{'tau1':>7}"
            f"  wrong (split MHz)")
    print("\nUnits: MHz, MHz/(V/cm)^2, mV/cm, e a0, MHz, us (at T)")
    print(head)
    for i, c in enumerate(ranked[:args.top], 1):
        print(f"{i:>2} {label(*c['r0']) + ' -> ' + label(*c['r1']):<17}{c['f0']:>10.1f}"
              f"{c['k0']:>11.4g}{c['k1']:>11.4g}{1000*c['e_res']:>9.3g}{1000*c['e_valid']:>9.3g}"
              f"{c['d01']:>8.0f}{c['g_MHz']:>7.2f}{c['tau0']:>7.0f}{c['tau1']:>7.0f}"
              f"  {label(*c['wrong'])} ({c['split']:+.0f})")

    out_dir = Path(__file__).resolve().parent.parent / "output" / "rydberg_arc"
    out_dir.mkdir(parents=True, exist_ok=True)
    table = out_dir / f"candidates_FC{fc:g}MHz.csv"
    with table.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["r0", "r1", "route_r0", "route_r1", "F_A_ZERO_MHz", "K_R0", "K_R1",
                         "E_res_V_per_cm", "E_valid_V_per_cm", "D_01_ea0", "g_AC_MHz",
                         f"tau_r0_us_{args.temperature:g}K", f"tau_r1_us_{args.temperature:g}K",
                         "tau_r0_us_0K", "tau_r1_us_0K", "wrong", "F_WRONG_SPLIT_MHz",
                         "K_WRONG", "REL_WRONG_DIPOLE", "tau_wrong_us"])
        for c in ranked:
            writer.writerow([label(*c["r0"]), label(*c["r1"]), c["route0"], c["route1"],
                             c["f0"], c["k0"], c["k1"], c["e_res"], c["e_valid"], c["d01"],
                             c["g_MHz"], c["tau0"], c["tau1"], c["tau0_0K"], c["tau1_0K"],
                             label(*c["wrong"]), c["split"], c["k_wrong"], c["rel_dipole"],
                             c["tau_wrong"]])
    chosen = ranked[args.pick - 1]
    settings = settings_for(chosen, base, args.keep_coupling)
    name = f"rb87_{label(*chosen['r0'])}_{label(*chosen['r1'])}".replace("/", "")
    output = Path(args.output) if args.output else out_dir / f"{name}_FC{fc:g}MHz.json"
    output.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"\nSelected #{args.pick}: {describe(chosen)}")
    print(f"  optical: r0 {chosen['route0']}, r1 {chosen['route1']}; wrong = "
          f"{label(*chosen['wrong'])} at {chosen['split']:+.1f} MHz, rel. amplitude "
          f"{chosen['rel_dipole']:.3f}")
    print(f"  E_SWAP = {settings['E_SWAP']:.6g} V/cm (total field at the atom)")
    print(f"  g_AC/2pi = {settings['G_AC_MHZ']:.4g} MHz with E_zpf = {settings['E_ZPF_V_PER_M']:.4g} V/m")
    if args.dress != "none":
        needed, options, usable = design_dressing(finder, chosen, base, detuning, args.dress_field,
                                                  args.dress_detuning, args.dress)
        print(f"\nMicrowave dressing at {args.dress_field:g} V/cm: transition must move {needed:+.2f} MHz")
        print(f"{'target':<7}{'auxiliary':<11}{'split':>9}{'f_mw':>9}{'Omega/2pi':>10}{'d':>7}"
              f"{'E_mw V/m':>9}{'admix':>7}{'tau us':>8}  issues")
        for o in sorted(options, key=lambda o: o["field_V_per_m"]):
            issues = "; ".join(o["clashes"][:2]) or ("near cavity" if o["cavity_gap"] <= 500 else "")
            tau = f"{o['tau']:.0f}" if o["tau"] else "-"
            print(f"{o['target']:<7}{label(*o['aux']):<11}{o['split']:>9.1f}{o['frequency']:>9.1f}"
                  f"{o['rabi']:>10.1f}{o['d']:>7.0f}{o['field_V_per_m']:>9.2f}{o['admixture']:>7.3f}"
                  f"{tau:>8}  {issues}")
        if not usable:
            raise SystemExit("No dressing level free of clashes; change --dress-detuning.")
        best = usable[0]
        dressed = dict(settings)
        dressed.update({
            "DRESS_ENABLED": 1, "DRESS_UPPER": int(best["target"] == "r1"),
            "DRESS_RABI_MHZ": round(best["rabi"], 4), "DRESS_FREQ_MHZ": round(best["frequency"], 4),
            "DRESS_SPLIT_MHZ": round(best["split"], 4), "K_DRESS": best["k_aux"],
            "TAU_DRESS": round(best["tau"], 3),
            "E_SWAP": args.dress_field,
        })
        if args.keep_coupling:
            # The dressed level keeps only sqrt(1 - admixture) of its cavity dipole.
            dressed["E_ZPF_V_PER_M"] = settings["E_ZPF_V_PER_M"] / math.sqrt(1 - best["admixture"])
        dressed = validate(dressed)
        out = output.with_name(output.stem + f"_dressed_{best['target']}_{label(*best['aux']).replace('/', '')}.json")
        out.write_text(json.dumps(dressed, indent=2) + "\n", encoding="utf-8")
        d = derived(dressed)
        print(f"\nSelected dressing: {best['target']} with {label(*best['aux'])}, f_mw = {best['frequency']:.2f} MHz, "
              f"Omega/2pi = {best['rabi']:.1f} MHz (microwave field {best['field_V_per_m']:.2f} V/m, pi)")
        print(f"  swap detuning {d['atom_swap_detuning_MHz']:+.3f} MHz; field slope "
              f"{d['atom_field_slope_MHz_per_V_per_cm']/1000:.4g} MHz per mV/cm; curvature "
              f"{d['atom_field_curvature_MHz_per_V2_per_cm2']/2:.4g} MHz/(V/cm)^2")
        print(f"Dressed settings: {out}")
    print(f"Candidates: {table}\nSettings:   {output}")
    print(f"Run: python backend.py --config {output}")


if __name__ == "__main__":
    main()
