"""Identifiability diagnostics for the calibrated ABM."""
from __future__ import annotations

import numpy as np

CHI2_1DF_95 = 3.841458820694124


def sensitivity_matrix(simulate, theta, names=None, rel_step=0.05,
                       min_abs_step=1e-8, progress=None):
    """Finite-difference sensitivity of the observables to each parameter."""
    theta = np.asarray(theta, dtype=float).ravel()
    n_p = theta.size
    names = list(names) if names is not None else [f"p{i}" for i in range(n_p)]
    if len(names) != n_p:
        raise ValueError(f"names has {len(names)} entries for {n_p} parameters")

    base = np.asarray(simulate(theta), dtype=float).ravel()
    n_obs = base.size
    obs_scale = max(float(np.abs(base).mean()), 1e-12)

    S = np.zeros((n_obs, n_p))
    steps = np.zeros(n_p)
    for j in range(n_p):
        if progress is not None:
            progress(j, n_p, names[j])
        h = max(abs(theta[j]) * rel_step, min_abs_step)
        steps[j] = h
        tp, tm = theta.copy(), theta.copy()
        tp[j] += h
        tm[j] -= h
        yp = np.asarray(simulate(tp), dtype=float).ravel()
        ym = np.asarray(simulate(tm), dtype=float).ravel()
        S[:, j] = (yp - ym) / (2.0 * h)

    S_scaled = S * (theta[None, :] / obs_scale)
    return {
        "S": S,
        "S_scaled": S_scaled,
        "theta": theta,
        "names": names,
        "baseline": base,
        "steps": steps,
        "obs_scale": obs_scale,
    }


def fisher_information(S, sigma=None):
    """Gauss-Newton Fisher information: J^T W J."""
    S = np.asarray(S, dtype=float)
    if sigma is None:
        W = np.ones(S.shape[0])
    else:
        sigma = np.asarray(sigma, dtype=float).ravel()
        if sigma.size != S.shape[0]:
            raise ValueError("sigma length must match the number of observations")
        W = 1.0 / np.clip(sigma, 1e-12, None) ** 2
    return S.T @ (S * W[:, None])


def eigen_analysis(FIM, names, rank_tol=1e-8, loading_tol=0.25):
    """Spectrum of the FIM, with the unidentified directions NAMED."""
    FIM = np.asarray(FIM, dtype=float)
    n_p = FIM.shape[0]
    names = list(names)
    if FIM.shape != (n_p, n_p):
        raise ValueError("FIM must be square")
    if len(names) != n_p:
        raise ValueError("names length must match FIM dimension")

    evals, evecs = np.linalg.eigh(0.5 * (FIM + FIM.T))
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]

    max_ev = float(evals[0]) if evals.size else 0.0
    thresh = rank_tol * max_ev if max_ev > 0 else 0.0
    rank = int(np.sum(evals > thresh))

    smallest_pos = float(np.min(np.abs(evals[np.abs(evals) > 0]))) if np.any(np.abs(evals) > 0) else 0.0
    cond = (max_ev / smallest_pos) if smallest_pos > 0 else float("inf")

    directions = []
    for k in range(n_p - 1, -1, -1):
        if evals[k] > thresh:
            continue
        v = evecs[:, k]
        participants = [
            (names[i], float(v[i]))
            for i in np.argsort(np.abs(v))[::-1]
            if abs(v[i]) >= loading_tol
        ]
        if not participants:
            i = int(np.argmax(np.abs(v)))
            participants = [(names[i], float(v[i]))]
        directions.append({"eigenvalue": float(evals[k]), "participants": participants})

    return {
        "eigenvalues": evals,
        "condition_number": cond,
        "rank": rank,
        "n_params": n_p,
        "n_unidentified": n_p - rank,
        "unidentified_directions": directions,
        "names": names,
    }


def parameter_correlations(FIM, names=None, ridge=1e-10):
    """Correlation matrix of the parameter estimates, from the inverse FIM."""
    FIM = np.asarray(FIM, dtype=float)
    n_p = FIM.shape[0]
    names = list(names) if names is not None else [f"p{i}" for i in range(n_p)]

    scale = float(np.trace(FIM)) / max(n_p, 1)
    singular = False
    try:
        cov = np.linalg.inv(FIM)
        if not np.all(np.isfinite(cov)) or np.any(np.diag(cov) <= 0):
            raise np.linalg.LinAlgError("non-positive variance")
    except np.linalg.LinAlgError:
        singular = True
        cov = np.linalg.pinv(FIM + ridge * max(scale, 1.0) * np.eye(n_p))

    sd = np.sqrt(np.clip(np.diag(cov), 1e-300, None))
    corr = cov / np.outer(sd, sd)
    corr = np.clip(corr, -1.0, 1.0)

    pairs = []
    for i in range(n_p):
        for j in range(i + 1, n_p):
            pairs.append((abs(float(corr[i, j])), names[i], names[j], float(corr[i, j])))
    pairs.sort(reverse=True)

    return {
        "correlation": corr,
        "std_errors": sd,
        "singular": singular,
        "names": names,
        "worst_pairs": [(a, b, c) for _, a, b, c in pairs],
    }


def profile_ci(values, deviances, level_threshold=CHI2_1DF_95):
    """Confidence interval from a profile likelihood, by threshold crossing."""
    values = np.asarray(values, dtype=float).ravel()
    deviances = np.asarray(deviances, dtype=float).ravel()
    if values.size != deviances.size:
        raise ValueError("values and deviances must be the same length")
    if values.size < 2:
        raise ValueError("need at least two profile points")

    order = np.argsort(values)
    v, d = values[order], deviances[order]

    i_min = int(np.argmin(d))
    d_min = float(d[i_min])
    target = d_min + level_threshold

    def _cross(idx_from, direction):
        """Walk outward from the minimum until the deviance exceeds target."""
        i = idx_from
        while 0 <= i + direction < v.size:
            j = i + direction
            if d[j] >= target:
                if d[j] == d[i]:
                    return float(v[j]), True
                frac = (target - d[i]) / (d[j] - d[i])
                return float(v[i] + frac * (v[j] - v[i])), True
            i = j
        return float(v[i]), False

    lo, bounded_lo = _cross(i_min, -1)
    hi, bounded_hi = _cross(i_min, +1)

    return {
        "best": float(v[i_min]),
        "ci_lo": lo,
        "ci_hi": hi,
        "bounded_below": bounded_lo,
        "bounded_above": bounded_hi,
        "identified": bool(bounded_lo and bounded_hi),
        "deviance_min": d_min,
        "threshold": float(target),
    }


def recovery_report(truth, recovered, names=None, rel_tol=0.20):
    """Score a simulation-based-calibration run."""
    truth = np.asarray(truth, dtype=float).ravel()
    recovered = np.asarray(recovered, dtype=float).ravel()
    if truth.size != recovered.size:
        raise ValueError("truth and recovered must be the same length")
    names = list(names) if names is not None else [f"p{i}" for i in range(truth.size)]

    rows = []
    for i, nm in enumerate(names):
        denom = max(abs(float(truth[i])), 1e-12)
        rel = abs(float(recovered[i]) - float(truth[i])) / denom
        rows.append({
            "name": nm,
            "truth": float(truth[i]),
            "recovered": float(recovered[i]),
            "rel_error": rel,
            "recovered_ok": bool(rel <= rel_tol),
        })

    n_ok = sum(r["recovered_ok"] for r in rows)
    return {
        "rows": rows,
        "n_params": len(rows),
        "n_recovered": n_ok,
        "all_recovered": n_ok == len(rows),
        "max_rel_error": max((r["rel_error"] for r in rows), default=0.0),
        "rel_tol": rel_tol,
    }


def classify_identifiability(name, moved_rel, has_gradient, at_bound=False,
                             move_tol=0.01):
    """Runtime verdict for one parameter, for the manuscript's parameter table."""
    if not has_gradient:
        return "fixed at prior"
    if at_bound:
        return "weakly identified"
    if moved_rel <= move_tol:
        return "weakly identified"
    return "identified"


def format_report(eig, corr=None, max_pairs=5):
    """Human-readable summary of eigen_analysis (+ optional correlations)."""
    lines = []
    ev = eig["eigenvalues"]
    lines.append(
        f"  rank {eig['rank']}/{eig['n_params']}"
        f"   condition number {eig['condition_number']:.3g}"
    )
    if ev.size:
        lines.append(
            f"  eigenvalues: max {ev[0]:.4g}  min {ev[-1]:.4g}"
        )
    if eig["n_unidentified"]:
        lines.append(f"  {eig['n_unidentified']} UNIDENTIFIED direction(s):")
        for d in eig["unidentified_directions"]:
            parts = ", ".join(f"{n} {l:+.2f}" for n, l in d["participants"])
            lines.append(f"    eigenvalue {d['eigenvalue']:.3g}: {parts}")
        lines.append("    (these combinations do not change the observables — "
                     "they cannot be estimated, only assumed)")
    else:
        lines.append("  no unidentified directions at the given tolerance")
    if corr is not None:
        if corr["singular"]:
            lines.append("  [note] FIM was singular; correlations are from a "
                         "ridged pseudo-inverse — read them qualitatively")
        lines.append("  most-confounded pairs:")
        for a, b, c in corr["worst_pairs"][:max_pairs]:
            lines.append(f"    {a} x {b}: r = {c:+.3f}")
    return "\n".join(lines)
