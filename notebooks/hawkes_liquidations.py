"""Reusable Hawkes-process helpers for liquidation event streams.

Used by hawkes_liquidations.ipynb. Workflow / plots live in the notebook.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from eda_helpers import (
    TRAIN_END,
    TRAIN_START,
    US_PER_S,
    VAL_END,
    VAL_START,
    load_bbo_mid,
    load_liquidations,
)


@dataclass
class HawkesFit:
    """Fitted univariate exponential Hawkes parameters (times in seconds)."""

    mu: float
    alpha: float
    beta: float
    n_events: int
    t_start_s: float
    t_end_s: float
    duration_s: float
    log_likelihood: float
    aic: float
    bic: float
    branching_ratio: float
    half_life_s: float
    poisson_rate: float
    marked: bool = False

    @property
    def mean_intensity(self) -> float:
        return self.n_events / max(self.duration_s, 1e-12)


def to_seconds(ts_us: np.ndarray) -> np.ndarray:
    """Microsecond timestamps → seconds from first event."""
    ts = np.asarray(ts_us, dtype=np.float64)
    return (ts - ts[0]) / US_PER_S


def event_weights(notional: np.ndarray | None, marked: bool) -> np.ndarray:
    if not marked or notional is None:
        return np.ones(len(notional) if notional is not None else 0, dtype=np.float64)
    x = np.log1p(np.clip(notional, 0.0, None))
    med = float(np.median(x[x > 0])) if np.any(x > 0) else 1.0
    return x / max(med, 1e-12)


def hawkes_loglik(
    times_s: np.ndarray,
    mu: float,
    alpha: float,
    beta: float,
    weights: np.ndarray | None = None,
) -> float:
    """Log-likelihood for exponential Hawkes on (0, T]. times_s sorted, in seconds."""
    n = len(times_s)
    if n == 0 or mu <= 0 or alpha < 0 or beta <= 0:
        return -np.inf

    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    t = times_s
    T = float(max(t[-1] - t[0], 1e-6))

    log_sum = 0.0
    R = 0.0
    for i in range(n):
        if i > 0:
            R = np.exp(-beta * (t[i] - t[i - 1])) * R + alpha * w[i - 1]
        lam = mu + R
        if lam <= 1e-300:
            return -np.inf
        log_sum += np.log(lam)

    exc = (alpha / beta) * np.sum(w * (1.0 - np.exp(-beta * (T - t))))
    return float(log_sum - (mu * T + exc))


def poisson_loglik(n: int, T: float, rate: float) -> float:
    if rate <= 0 or T <= 0 or n == 0:
        return -np.inf
    return n * np.log(rate) - rate * T


def _initial_beta(times_s: np.ndarray) -> float:
    if len(times_s) < 2:
        return 1.0
    ia = np.diff(times_s)
    ia = ia[ia > 0]
    if len(ia) == 0:
        return 1.0
    return max(0.5, min(20.0, np.log(2) / float(np.median(ia))))


def fit_exponential_hawkes(
    times_s: np.ndarray,
    weights: np.ndarray | None = None,
    marked: bool = False,
    max_fit_events: int | None = 80_000,
) -> HawkesFit:
    """MLE for univariate exponential Hawkes."""
    t = np.asarray(times_s, dtype=np.float64)
    if len(t) < 5:
        raise ValueError(f"need at least 5 events, got {len(t)}")

    w_fit = None if weights is None else np.asarray(weights, dtype=np.float64)
    if max_fit_events is not None and len(t) > max_fit_events:
        idx = np.linspace(0, len(t) - 1, max_fit_events, dtype=int)
        t_fit = t[idx]
        w_fit = w_fit[idx] if w_fit is not None else None
    else:
        t_fit = t

    n = len(t)
    T = float(max(t[-1] - t[0], 1e-6))
    poisson_rate = n / T
    beta0 = _initial_beta(t_fit)
    beta_min, beta_max = np.log(2) / 30.0, np.log(2) / 0.3

    def from_theta(theta: np.ndarray) -> tuple[float, float, float]:
        log_mu, log_beta, logit_br = theta
        beta = np.exp(log_beta)
        br = 0.85 / (1.0 + np.exp(-logit_br))
        return np.exp(log_mu), br * beta, beta

    def neg_ll(theta: np.ndarray) -> float:
        mu, alpha, beta = from_theta(theta)
        return -hawkes_loglik(t_fit, mu, alpha, beta, w_fit)

    x0 = np.array([np.log(max(poisson_rate * 0.3, 1e-10)), np.log(beta0), 0.0])
    bounds = [
        (np.log(1e-12), np.log(poisson_rate * 5)),
        (np.log(beta_min), np.log(beta_max)),
        (-6.0, 6.0),
    ]

    best_ll, best_params = -np.inf, None
    rng = np.random.default_rng(42)
    for start in [x0] + [x0 + rng.normal(0, [0.5, 0.5, 0.8]) for _ in range(4)]:
        res = minimize(neg_ll, start, method="L-BFGS-B", bounds=bounds)
        if not res.success:
            continue
        mu, alpha, beta = from_theta(res.x)
        ll = hawkes_loglik(t_fit, mu, alpha, beta, w_fit)
        if ll > best_ll:
            best_ll, best_params = ll, (mu, alpha, beta)

    if best_params is None:
        raise RuntimeError("Hawkes MLE failed")
    mu, alpha, beta = best_params

    return HawkesFit(
        mu=float(mu),
        alpha=float(alpha),
        beta=float(beta),
        n_events=n,
        t_start_s=float(t[0]),
        t_end_s=float(t[-1]),
        duration_s=T,
        log_likelihood=float(best_ll),
        aic=float(2 * 3 - 2 * best_ll),
        bic=float(3 * np.log(n) - 2 * best_ll),
        branching_ratio=float(alpha / beta),
        half_life_s=float(np.log(2) / beta),
        poisson_rate=float(poisson_rate),
        marked=marked,
    )


def intensity_at(
    times_s: np.ndarray,
    query_s: np.ndarray,
    fit: HawkesFit,
    weights: np.ndarray | None = None,
    lookback_s: float | None = None,
) -> np.ndarray:
    """λ(t) at query times; causal — only past events."""
    t = np.asarray(times_s, dtype=np.float64)
    q = np.asarray(query_s, dtype=np.float64)
    w = np.ones(len(t)) if weights is None else np.asarray(weights, dtype=np.float64)
    if lookback_s is None:
        lookback_s = max(30.0, 10.0 / max(fit.beta, 1e-6))

    out = np.full(len(q), fit.mu, dtype=np.float64)
    for k, tq in enumerate(q):
        i0 = int(np.searchsorted(t, tq - lookback_s, side="left"))
        i1 = int(np.searchsorted(t, tq, side="left"))
        if i1 > i0:
            out[k] = fit.mu + fit.alpha * np.sum(w[i0:i1] * np.exp(-fit.beta * (tq - t[i0:i1])))
    return out


def intensity_on_grid_fast(
    times_s: np.ndarray,
    grid_s: np.ndarray,
    fit: HawkesFit,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """λ(t) on sorted grid with bounded lookback."""
    t = np.asarray(times_s, dtype=np.float64)
    g = np.asarray(grid_s, dtype=np.float64)
    w = np.ones(len(t)) if weights is None else np.asarray(weights, dtype=np.float64)
    lookback = max(30.0, 10.0 / max(fit.beta, 1e-6))

    out = np.empty(len(g), dtype=np.float64)
    ei = 0
    for k, tg in enumerate(g):
        while ei < len(t) and t[ei] < tg:
            ei += 1
        i0 = int(np.searchsorted(t, tg - lookback, side="left"))
        if ei <= i0:
            out[k] = fit.mu
        else:
            out[k] = fit.mu + fit.alpha * np.sum(w[i0:ei] * np.exp(-fit.beta * (tg - t[i0:ei])))
    return out


def filter_by_split(df: pd.DataFrame, split: str) -> pd.DataFrame:
    if split == "full":
        return df
    start, end = (TRAIN_START, TRAIN_END) if split == "train" else (VAL_START, VAL_END)
    return df.loc[(df["dt"] >= start) & (df["dt"] <= end)].reset_index(drop=True)


def load_stream(sym: str, source: str, split: str = "full", combine: bool = False) -> pd.DataFrame:
    """Load liquidation stream; optionally merge Binance + Bybit (+200ms on Bybit)."""
    if combine:
        parts = [load_liquidations(sym, src).assign(source=src) for src in ("binance", "bybit")]
        df = pd.concat(parts, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    else:
        df = load_liquidations(sym, source).assign(source=source)
    return filter_by_split(df, split)


def fit_stream(
    df: pd.DataFrame,
    marked: bool,
    max_fit_events: int | None = 80_000,
) -> tuple[HawkesFit, np.ndarray, np.ndarray]:
    times_s = to_seconds(df["timestamp"].values)
    weights = event_weights(df["notional"].values, marked)
    mfe = None if max_fit_events == 0 else max_fit_events
    fit = fit_exponential_hawkes(
        times_s, weights=weights if marked else None, marked=marked, max_fit_events=mfe
    )
    return fit, times_s, weights


def summarize_fit(label: str, fit: HawkesFit, poisson_ll: float) -> dict:
    return {
        "label": label,
        **asdict(fit),
        "poisson_log_likelihood": poisson_ll,
        "ll_improvement_vs_poisson": fit.log_likelihood - poisson_ll,
        "events_per_day": fit.n_events / max(fit.duration_s / 86400, 1e-12),
    }


def lookup_bbo_mid(
    sym: str,
    ts_us: np.ndarray,
    cache: dict[str, tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Forward-fill Binance BBO mid at microsecond timestamps."""
    if sym not in cache:
        print(f"  loading BBO mid: {sym}...", flush=True)
        cache[sym] = load_bbo_mid(sym)
    bbo_ts, bbo_mid = cache[sym]
    ts_us = np.asarray(ts_us, dtype=np.int64)
    idx = np.searchsorted(bbo_ts, ts_us, side="right") - 1
    valid = (idx >= 0) & (ts_us <= bbo_ts[-1])
    out = np.full(len(ts_us), np.nan, dtype=np.float64)
    out[valid] = bbo_mid[idx[valid]].astype(np.float64)
    return out


def plot_intensity(
    times_s: np.ndarray,
    weights: np.ndarray,
    fit: HawkesFit,
    title: str,
    sym: str | None = None,
    event_ts_us: np.ndarray | None = None,
    bbo_cache: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    n_grid: int = 500,
) -> None:
    """λ(t) + inter-arrival histogram; optional Binance mid on twin axis."""
    grid = np.linspace(float(times_s[0]), float(times_s[-1]), n_grid)
    hours = grid / 3600.0
    lam = intensity_on_grid_fast(times_s, grid, fit, weights if fit.marked else None)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), gridspec_kw={"height_ratios": [2, 1]})
    ax0 = axes[0]
    ax0.plot(hours, lam, color="crimson", lw=0.8, label="λ(t)")
    ax0.axhline(fit.mu, color="gray", ls="--", lw=0.8, label=f"μ={fit.mu:.4g}")
    ax0.axhline(fit.mean_intensity, color="tab:green", ls=":", lw=0.8, label="empirical rate")
    ax0.set_ylabel("intensity (events/s)", color="crimson")
    ax0.tick_params(axis="y", labelcolor="crimson")
    ax0.set_xlabel("hours from stream start")
    ax0.set_title(title)
    ax0.grid(True, alpha=0.3)

    if sym and event_ts_us is not None and bbo_cache is not None:
        grid_us = int(event_ts_us[0]) + np.round(grid * US_PER_S).astype(np.int64)
        mid = lookup_bbo_mid(sym, grid_us, bbo_cache)
        ax_px = ax0.twinx()
        ax_px.plot(hours, mid, color="steelblue", lw=0.7, alpha=0.75, label=f"{sym.upper()} mid")
        ax_px.set_ylabel(f"{sym.upper()} mid (USD)", color="steelblue")
        ax_px.tick_params(axis="y", labelcolor="steelblue")
        h1, l1 = ax0.get_legend_handles_labels()
        h2, l2 = ax_px.get_legend_handles_labels()
        ax0.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    else:
        ax0.legend(loc="upper right")

    if len(times_s) > 1:
        ia = np.diff(times_s)
        ia = ia[ia < np.percentile(ia, 99.5)]
        axes[1].hist(ia, bins=80, color="steelblue", alpha=0.85, edgecolor="white")
        axes[1].axvline(1.0 / fit.poisson_rate, color="gray", ls="--", label="Poisson mean Δt")
        axes[1].axvline(np.log(2) / fit.beta, color="crimson", ls="--", label="Hawkes half-life")
    axes[1].set_ylabel("count")
    axes[1].set_xlabel("inter-arrival time (s)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_branching_comparison(rows: list[dict]) -> None:
    labels = [r["label"] for r in rows]
    br = [r["branching_ratio"] for r in rows]
    hl = [r["half_life_s"] for r in rows]

    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(labels))
    ax.bar(x - 0.2, br, width=0.4, label="branching ratio α/β", color="coral")
    ax2 = ax.twinx()
    ax2.bar(x + 0.2, hl, width=0.4, label="half-life (s)", color="steelblue", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.axhline(1.0, color="black", lw=0.8, ls="--")
    ax.set_ylabel("branching ratio")
    ax2.set_ylabel("half-life (s)")
    ax.set_title("Hawkes excitation by stream")
    fig.tight_layout()
    plt.show()
