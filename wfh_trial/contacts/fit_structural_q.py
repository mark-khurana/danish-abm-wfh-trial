#!/usr/bin/env python
"""Pass 2: derive the five layer transmission weights in closed form."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OBS_DIR = os.path.join(HERE, "observed_matrices")
N_AGE = 8

SETTING_TO_LAYER = {
    "household": "household",
    "family": "family",
    "schools": "classmate",
    "workplaces": "colleague",
}


def load_community_matrix(path, n_age):
    """Load C_comix from a contact_matrix.pt, or (None, {}) if absent."""
    if not path or not os.path.exists(path):
        return None, {}
    data = torch.load(path, weights_only=False, map_location="cpu")
    C = np.asarray(data["C_comix"], dtype=np.float64)
    if C.shape != (n_age, n_age):
        raise SystemExit(
            f"\n  {path}: C_comix is {C.shape}, expected ({n_age}, {n_age}). The "
            f"simulator sets n_age_groups from this matrix and clamps agent ages into "
            f"it, so a wrong shape silently mis-bins ages rather than failing.")
    if not np.isfinite(C).all() or (C < 0).any():
        raise SystemExit(f"\n  {path}: C_comix has non-finite or negative entries")
    return C, data.get("provenance", {})


def load_infector_age(repo_root):
    """Age-specific infectiousness of the infector, from the SAME config entry the simulator
    reads."""
    cfg_path = os.path.join(repo_root, "danish_abm", "yamls", "config.yaml")
    with open(cfg_path) as fh:
        cfg = yaml.safe_load(fh)
    env = cfg["state"]["environment"]
    if "SFInfectorAge" not in env:
        raise SystemExit(
            "SFInfectorAge is absent from danish_abm/yamls/config.yaml. The structural "
            "mass must carry the same age-infectiousness term as the hazard, or q_L is "
            "derived against an opportunity the simulator does not deliver.")
    a = np.asarray(env["SFInfectorAge"]["value"], dtype=float).ravel()
    if a.size != N_AGE:
        raise ValueError(f"SFInfectorAge has {a.size} entries, expected {N_AGE}")
    return a


def load_susceptibility(repo_root):
    """Age-specific susceptibility from the model config, so it cannot drift."""
    cfg_path = os.path.join(repo_root, "danish_abm", "yamls", "config.yaml")
    with open(cfg_path) as fh:
        cfg = yaml.safe_load(fh)
    env = cfg["state"]["environment"]
    s = np.asarray(env["SFSusceptibility"]["value"], dtype=float).ravel()
    if s.size != N_AGE:
        raise ValueError(f"SFSusceptibility has {s.size} entries, expected {N_AGE}")
    return s


def _band_to_decade(label, workplaces_first_band_decade=1):
    """Map a 1-year band label onto a 0-7 decade index."""
    lab = str(label).strip()
    if lab.startswith("<="):
        v = int(lab[2:])
        if v == 20:
            return workplaces_first_band_decade
        return min(v // 10, N_AGE - 1)
    if lab.endswith("+"):
        return min(int(lab[:-1]) // 10, N_AGE - 1)
    return min(int(lab) // 10, N_AGE - 1)


def load_observed_decade(setting, workplaces_first_band_decade=1):
    """Load a setting's 1-year matrix and aggregate to 8x8 decades."""
    path = os.path.join(OBS_DIR, f"{setting}_age_mat_1_year.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, index_col=0)
    if df.shape[0] != df.shape[1]:
        raise ValueError(f"{path}: not square ({df.shape})")
    if df.shape[0] <= N_AGE:
        return None
    rows = [_band_to_decade(x, workplaces_first_band_decade) for x in df.index]
    cols = [_band_to_decade(x, workplaces_first_band_decade) for x in df.columns]
    M = np.zeros((N_AGE, N_AGE))
    V = df.to_numpy(dtype=float)
    for i, ri in enumerate(rows):
        for j, cj in enumerate(cols):
            M[ri, cj] += V[i, j]
    return M


def _norm(M):
    t = float(np.sum(M))
    return M / t if t > 0 else M


def _colnorm(M):
    """Column-normalise: each column sums to 1 (or stays 0 if empty)."""
    M = np.asarray(M, dtype=float)
    cs = M.sum(axis=0, keepdims=True)
    out = np.zeros_like(M)
    nz = cs.ravel() > 0
    out[:, nz] = M[:, nz] / cs[:, nz]
    return out


def compare(pred, obs):
    """Agreement between two column-normalised matrices."""
    P, O = _colnorm(pred), _colnorm(obs)
    keep = (P.sum(axis=0) > 0) & (O.sum(axis=0) > 0)
    if not keep.any():
        return {"pearson_r": float("nan"), "frobenius": float("nan"),
                "max_abs_cell_diff": float("nan"), "n_columns_compared": 0}
    p, o = P[:, keep].ravel(), O[:, keep].ravel()
    r = float(np.corrcoef(p, o)[0, 1]) if p.std() > 0 and o.std() > 0 else float("nan")
    return {
        "pearson_r": r,
        "frobenius": float(np.linalg.norm(p - o)),
        "max_abs_cell_diff": float(np.max(np.abs(p - o))),
        "n_columns_compared": int(keep.sum()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--structural", required=True,
                    help="_structural_matrices.pt from build_structural_matrices.py")
    ap.add_argument("--shares", default=os.path.join(HERE, "setting_shares.yaml"))
    ap.add_argument("--out", required=True, help="JSON output path")
    ap.add_argument("--contact-matrix", default=None,
                    help="contact_matrix.pt for the mean-field channel. Default: "
                         "alongside the structural file's population dir "
                         "(<pop_dir>/contact_matrix.pt), i.e. the same file the "
                         "simulator loads.")
    ap.add_argument("--genomic-start", default="2020-09-01",
                    help="Start of the window the published shares average over")
    ap.add_argument("--genomic-end", default="2021-12-31",
                    help="End of that window (Curran-Sebastian et al.: 1 Sep 2020 - "
                         "31 Dec 2021)")
    ap.add_argument("--no-npi-weighting", action="store_true",
                    help="Skip the open-fraction correction (diagnostic only — the "
                         "uncorrected q_colleague is biased low by 2-3x)")
    a = ap.parse_args()

    if a.contact_matrix is None:
        _pop_dir = os.path.dirname(os.path.dirname(os.path.abspath(a.structural)))
        a.contact_matrix = os.path.join(_pop_dir, "contact_matrix.pt")

    repo_root = os.path.dirname(os.path.dirname(HERE))
    S = load_susceptibility(repo_root)
    print(f"  SFSusceptibility (Davies 2020): {S}")

    st = torch.load(a.structural, weights_only=False, map_location="cpu")
    layers = st["layer_names"]
    print(f"  layers: {layers}")
    print(f"  agents: {st['n_agents']:,}")

    from danish_abm.substeps.utils import CONTAINER_DEGREE_ALPHA
    st_alpha = st.get("container_degree_alpha")
    if st_alpha is None:
        raise SystemExit(
            f"\n  {a.structural} has no 'container_degree_alpha' stamp, so it was "
            f"built with UNWEIGHTED edge counts while the simulator "
            f"discounts clique layers at alpha={CONTAINER_DEGREE_ALPHA}. Every q "
            f"derived from it is wrong (colleague/classmate ~5x too small).\n"
            f"  Rebuild: python wfh_trial/contacts/build_structural_matrices.py "
            f"--population-dir <wave>")
    if abs(float(st_alpha) - float(CONTAINER_DEGREE_ALPHA)) > 1e-9:
        raise SystemExit(
            f"\n  alpha mismatch: structural matrices were built with alpha="
            f"{st_alpha}, but ABM_CONTAINER_DEGREE_ALPHA={CONTAINER_DEGREE_ALPHA} is "
            f"active now. The derived q would not match what the simulator realises.\n"
            f"  Either export ABM_CONTAINER_DEGREE_ALPHA={st_alpha}, or rebuild the "
            f"structural matrices under the alpha you intend to simulate at.\n"
            f"  (For the alpha sensitivity analysis, alpha must be varied on BOTH "
            f"sides — rebuild, re-derive, re-calibrate. Varying it only in the "
            f"simulator walks the layer shares away from the genomic targets instead "
            f"of testing robustness to the assumption.)")
    print(f"  container-degree alpha: {st_alpha} (matches simulator) — masses below "
          f"are B_n-weighted effective opportunity, not raw edge counts")

    with open(a.shares) as fh:
        shares_cfg = yaml.safe_load(fh)
    shares = shares_cfg["settings"]
    wp_band = int(shares_cfg.get("fit", {}).get("workplaces_first_band_decade", 1))

    E_age = {L: st["matrices"][L]["age"].numpy() for L in layers}

    open_frac = {L: 1.0 for L in layers}
    if not a.no_npi_weighting:
        try:
            from danish_abm.data.oxcgrt.prep_oxcgrt import oxcgrt_to_multipliers
            mults = oxcgrt_to_multipliers(a.genomic_start, a.genomic_end, smooth=True)
            print(f"\n  Mean open fraction over the genomic window "
                  f"{a.genomic_start} .. {a.genomic_end} ({mults['n_days']} days)")
            for L in layers:
                if L in mults:
                    open_frac[L] = float(np.mean(np.asarray(mults[L], dtype=float)))
                print(f"    {L:14s} {open_frac[L]:.3f}")
            if "community" in mults:
                open_frac["community"] = float(
                    np.mean(np.asarray(mults["community"], dtype=float)))
                print(f"    {'community':14s} {open_frac['community']:.3f}"
                      f"   (mean-field channel)")
        except Exception as e:
            print(f"\n  WARNING: could not build NPI multipliers ({type(e).__name__}: "
                  f"{e}).\n  Falling back to open_frac=1 — q_colleague and q_classmate "
                  f"will be biased LOW. Do not use for the workplace counterfactual.")
    else:
        print("\n  NPI weighting DISABLED (--no-npi-weighting): q for closed layers "
              "is biased low")

    A = load_infector_age(repo_root)
    print("\n  Structural exposure mass  T_L = sum E_L[a,b] * A(a) * S(b), "
          "then x mean open fraction")
    print(f"    A (infector age, Davies clinical fraction x Buitrago-Garcia, "
          f"levelled to Sah): {np.round(A, 3).tolist()}")
    T = {}
    T_raw = {}
    for L in layers:
        P = E_age[L] * A[:, None] * S[None, :]
        T_raw[L] = float(P.sum())
        T[L] = T_raw[L] * open_frac[L]
        print(f"    {L:14s} edges={st['n_edges'][L]:>14,}  "
              f"T_raw={T_raw[L]:.4e}  open={open_frac[L]:.3f}  T_eff={T[L]:.4e}")

    n_ag = float(st["n_agents"])
    C_comm, comm_prov = load_community_matrix(a.contact_matrix, N_AGE)
    if C_comm is None:
        raise SystemExit(
            f"\n  No community contact matrix found (looked for {a.contact_matrix}).\n"
            f"  Without it the simulator's mean-field channel is DISABLED "
            f"(TransmissionSubstep sets has_community_mixing=False when "
            f"contact_matrix.pt is absent), so ~19% of transmission the genomic data "
            f"attributes to community has nowhere to go and inflates every network "
            f"layer — household most of all.\n"
            f"  Build it: python wfh_trial/contacts/build_contact_matrix.py "
            f"--population-dir <wave>")
    print(f"\n  Community contact matrix: {comm_prov.get('setting', '?')} "
          f"({C_comm.sum(axis=1).mean():.2f} contacts/person/day)")

    from build_contact_matrix import agent_age_counts
    _pop_dir_for_ages = os.path.dirname(os.path.dirname(os.path.abspath(a.structural)))
    age_counts = agent_age_counts(_pop_dir_for_ages)
    if age_counts is not None and age_counts.sum() > 0:
        N_a = np.asarray(age_counts, dtype=np.float64)
        print(f"  age counts: agents.parquet, clipped as the simulator clamps "
              f"({N_a.sum():,.0f} agents)")
    elif "stratum_counts" in st and "age" in st["stratum_counts"]:
        N_a = np.asarray(st["stratum_counts"]["age"], dtype=np.float64)
        print(f"  WARNING: agents.parquet age counts unreadable — falling back to the "
              f"structural file's stratum_counts, which EXCLUDES missing ages rather "
              f"than clipping them. Expect a small reciprocity asymmetry below.")
    else:
        N_a = np.sum([E_age[L].sum(axis=1) for L in layers], axis=0)
        print(f"  WARNING: no usable age counts — falling back to "
              f"network-participation-biased layer marginals.")
    if N_a.shape[0] != N_AGE:
        raise SystemExit(
            f"\n  age counts have {N_a.shape[0]} bands, expected {N_AGE}. The contact "
            f"matrix and the age binning must agree.")

    E_mf = N_a[:, None] * C_comm
    _asym = float(np.abs(E_mf - E_mf.T).sum() / max(np.abs(E_mf + E_mf.T).sum(), 1e-12))
    if _asym > 1e-5:
        if comm_prov.get("reciprocity_corrected"):
            raise SystemExit(
                f"\n  {a.contact_matrix} claims reciprocity_corrected but N_a*C is "
                f"asymmetric ({_asym:.2e}) against this population's age counts. The "
                f"contact matrix was corrected against a DIFFERENT population than the "
                f"one in the structural file — rebuild both from the same wave dir.")
        print(f"  WARNING: N_a*C is asymmetric ({_asym:.3f}) and the contact matrix is "
              f"not reciprocity-corrected. Symmetrising here keeps the total contact "
              f"count right, but the mean-field channel's AGE STRUCTURE will not match "
              f"what the simulator applies (it uses rows of C directly). Rebuild with "
              f"build_contact_matrix.py to fix properly.")
    E_mf = 0.5 * (E_mf + E_mf.T)
    P_mf = E_mf * A[:, None] * S[None, :]
    T_mf_raw = float(P_mf.sum())
    open_frac_mf = float(open_frac.get("community", 1.0)) if isinstance(
        open_frac, dict) else 1.0
    T_mf = T_mf_raw * open_frac_mf
    print(f"    {'community(mf)':14s} contacts={E_mf.sum():>14,.0f}  "
          f"T_raw={T_mf_raw:.4e}  open={open_frac_mf:.3f}  T_eff={T_mf:.4e}")

    obs_comm = load_observed_decade("Community", wp_band)
    split = {"method": "not fitted", "w_neighborhood": None}
    if obs_comm is not None and "neighborhood" in E_age:
        P_n = _colnorm(E_age["neighborhood"])
        P_m = _colnorm(P_mf)
        O = _colnorm(obs_comm)
        d = (P_n - P_m).ravel()
        num = float(np.dot(O.ravel() - P_m.ravel(), d))
        den = float(np.dot(d, d))
        w = 0.5 if den <= 0 else min(max(num / den, 0.0), 1.0)
        resid = float(np.linalg.norm(O.ravel() - (w * P_n + (1 - w) * P_m).ravel()))
        split = {
            "method": "1-parameter mixture fit vs observed Community age matrix",
            "w_neighborhood": w,
            "residual_frobenius": resid,
            "note": "w = share of the observed 'community' category attributed to the "
                    "neighborhood network layer; 1-w goes to the mean-field term.",
        }
        print(f"\n  Community split: neighborhood w={w:.3f} "
              f"(residual {resid:.4f})")
    else:
        print("\n  Community split: NOT fitted (no Community matrix or no "
              "neighborhood layer) — falling back to w=0.5")
        split["w_neighborhood"] = 0.5

    w_n = float(split["w_neighborhood"])
    comm_share = float(shares["community"]["share"])

    print("\n  Derived q_L (relative; overall scale is R2's job)")
    target_share = {}
    for setting, layer in SETTING_TO_LAYER.items():
        if layer in T:
            target_share[layer] = float(shares[setting]["share"])
    if "neighborhood" in T:
        target_share["neighborhood"] = comm_share * w_n

    q_raw, q_lo, q_hi = {}, {}, {}
    for L, sh in target_share.items():
        q_raw[L] = sh / T[L] if T[L] > 0 else 0.0
        setting = next((s for s, l in SETTING_TO_LAYER.items() if l == L), None)
        if setting is not None:
            lo, hi = float(shares[setting]["lo"]), float(shares[setting]["hi"])
        else:
            lo = float(shares["community"]["lo"]) * w_n
            hi = float(shares["community"]["hi"]) * w_n
        q_lo[L] = lo / T[L] if T[L] > 0 else 0.0
        q_hi[L] = hi / T[L] if T[L] > 0 else 0.0

    target_share_mf = comm_share * (1.0 - w_n)
    r_comm_raw = target_share_mf / T_mf if T_mf > 0 else 0.0

    scale = float(np.mean([v for v in q_raw.values() if v > 0])) or 1.0
    q = {L: v / scale for L, v in q_raw.items()}
    qlo = {L: v / scale for L, v in q_lo.items()}
    qhi = {L: v / scale for L, v in q_hi.items()}
    r_community = r_comm_raw / scale

    ordered = [q.get(L, 0.0) for L in layers]
    for L in layers:
        if L in q:
            print(f"    {L:14s} q={q[L]:8.4f}  [{qlo[L]:.4f}, {qhi[L]:.4f}]"
                  f"   target share={target_share[L]:.3f}")
        else:
            print(f"    {L:14s} q=0 (no observed share maps to this layer)")

    print("\n  Validation — normalised age structure (shape only, q cancels)")
    validation = {}
    for setting, layer in SETTING_TO_LAYER.items():
        obs = load_observed_decade(setting.capitalize()
                                  if setting != "schools" else "Schools", wp_band)
        if obs is None:
            validation[setting] = {"status": "excluded — bands not nested with decades"}
            print(f"    {setting:12s} EXCLUDED (see PROVENANCE.md)")
            continue
        if layer not in E_age:
            validation[setting] = {"status": "layer absent"}
            continue
        m = compare(E_age[layer] * S[None, :], obs)
        validation[setting] = m
        print(f"    {setting:12s} r={m['pearson_r']:+.3f}  "
              f"frob={m['frobenius']:.4f}  maxdiff={m['max_abs_cell_diff']:.4f}")

    ses = {}
    for name in ("income", "socio13"):
        if name in st["stratum_labels"]:
            ses[name] = {
                "labels": st["stratum_labels"][name],
                "by_layer": {L: _norm(st["matrices"][L][name].numpy()).tolist()
                             for L in layers},
            }
    if ses:
        print(f"\n  SES structural matrices emitted for: {list(ses)}")

    print(f"\n  R_community = {r_community:.6f}   (derived, normalised by the same "
          f"scale as q)")
    print(f"    target mean-field share {target_share_mf:.3f} "
          f"= community {comm_share:.3f} x (1 - w_neighborhood {w_n:.3f})")

    pred_mass = {L: q[L] * T[L] for L in target_share}
    pred_mass["community(mean-field)"] = r_community * T_mf
    pred_total = sum(pred_mass.values())
    all_targets = dict(target_share)
    all_targets["community(mean-field)"] = target_share_mf
    target_total = sum(all_targets.values())
    print("\n  Identity check — predicted vs target share over the genomic window")
    predicted_shares = {}
    worst = 0.0
    for k in list(target_share) + ["community(mean-field)"]:
        p = pred_mass[k] / pred_total if pred_total > 0 else 0.0
        t = all_targets[k] / target_total if target_total > 0 else 0.0
        predicted_shares[k] = p
        worst = max(worst, abs(p - t))
        print(f"    {k:22s} predicted={p:.4f}  target={t:.4f}  "
              f"diff={p - t:+.5f}")
    if worst > 1e-6:
        raise AssertionError(
            f"the derivation does not reproduce its own target shares (worst "
            f"deviation {worst:.2e}). q_L = share_L / T_L is an identity, so a "
            f"non-zero deviation means a units factor differs between the mass used "
            f"to derive q and the mass used to predict — check that E_L and E_mf are "
            f"symmetrised the same way and that open fractions are applied once.")
    print(f"  OK: reproduces targets to {worst:.2e} "
          f"(sums to {sum(predicted_shares.values()):.6f})")
    print(f"    Targets are WINDOW-AVERAGED. Weekly realised shares will and should "
          f"differ — that difference is displacement, and it is a held-out "
          f"validation target, not a fit target.")

    out = {
        "q_layers": ordered,
        "q_layers_named": q,
        "R_community": r_community,
        "R_community_target_share": target_share_mf,
        "R_community_derived": True,
        "q_layers_lo": qlo,
        "q_layers_hi": qhi,
        "layer_names": layers,
        "structural_mass_T": T,
        "structural_mass_T_raw": T_raw,
        "open_fraction": open_frac,
        "container_degree_alpha": float(st_alpha),
        "predicted_window_shares": predicted_shares,
        "community_matrix_provenance": comm_prov,
        "mean_field_mass_T_raw": T_mf_raw,
        "genomic_window": [a.genomic_start, a.genomic_end],
        "npi_weighted": (not a.no_npi_weighting),
        "target_shares": target_share,
        "community_split": split,
        "mean_field_mass_T": T_mf,
        "susceptibility": S.tolist(),
        "validation_age_structure": validation,
        "ses_structural_matrices": ses,
        "provenance": {
            "shares_source": "Curran-Sebastian et al. 2026, medRxiv "
                             "10.64898/2026.01.08.26343683 — see "
                             "observed_matrices/PROVENANCE.md",
            "susceptibility_source": "Davies et al. 2020 Nature Medicine, via "
                                     "danish_abm/yamls/config.yaml SFSusceptibility",
            "structural_input": os.path.abspath(a.structural),
            "estimator": "q_L proportional to share_L / T_L, "
                         "T_L = sum_ab E_L[a,b] S(b); normalised to mean 1",
            "note": "Relative only. Absolute transmission scale is calibrated as R2. "
                    "Age matrices are validation, not fit targets: normalising a "
                    "proportion matrix removes the scalar q_L.",
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n  wrote {a.out}")
    print(f"  q_layers (model order {layers}): "
          f"{[round(v, 4) for v in ordered]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
