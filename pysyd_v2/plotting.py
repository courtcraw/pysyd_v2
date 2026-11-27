"""Diagnostic figures per star.

  <star>_diagnostics.png : numax estimate, background fit, numax/dnu/ACF panels and the echelle
                           diagram, all from the FINAL pass of the fit.
  <star>_iterations.png  : one row per pass of (background fit -> numax -> dnu), only made when the
                           fit was iterated (--refine > 0), to see how the estimates move.
  <star>_psd.png         : 3 rows: PSD with the final background fit; background-subtracted PSD; background-divided
                           PSD (the last two in linear space, zoomed on the numax window), with both numax estimates.

The panels are small functions that take one snapshot of a pass (``star.history[i]``), so the same
code draws the final figure and every row of the iterations figure.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from . import models
from .pipeline import _next_available_path


# ----------------------------------------------------------------------
# panels that depend on a single pass (s = one entry of star.history)
# ----------------------------------------------------------------------
def _plot_bg(ax, star, s):
    """PSD, binned points, best-fit background and its components, excess mask, numax estimates."""
    ax.loglog(star.frequency, star.random_pow, color="lightgray", lw=0.5, zorder=1)
    if star.cfg.likelihood == "gaussian": # (the chi2 fit uses every point, not binned ones)
        ax.loglog(s["bin_freq"], s["bin_pow"], "o", color="limegreen", ms=4, zorder=3, label="binned (--iw)")
    xx = np.logspace(np.log10(star.frequency.min()), np.log10(star.frequency.max()), 2000)
    ax.loglog(xx, models.harvey_background(xx, s["bg_pars"], white_noise=s["white_noise"]),
              "k-", lw=2, zorder=4, label="best-fit model")
    for i in range(s["n_laws"]):
        ax.loglog(xx, models.harvey_background(xx, s["bg_pars"][2 * i:2 * i + 2], white_noise=0.0),
                  "--", lw=1.2, alpha=0.8, color="grey")
    ax.axhline(s["white_noise"], color="k", ls=":", lw=1, label="white noise")
    ax.axvspan(*s["ps_mask"], color="orange", alpha=0.15)
    ax.axvline(s["numax_smooth"], color="b", ls="--", lw=1.2, zorder=5, label=f"numax_smooth={s['numax_smooth']:.1f}")
    ax.axvline(s["numax_gauss"], color="r", ls="--", lw=1.2, zorder=5, label=f"numax_gauss={s['numax_gauss']:.1f}")
    ax.legend(fontsize=7)
    ax.set_title(f"background fit ({s['n_laws']} Harvey law(s))")
    ax.set_xlabel(r"Frequency [$\mu$Hz]")
    ax.set_ylabel(r"Power Density [ppm$^2$/$\mu$Hz]")


def _plot_numax(ax, s):
    """Background-subtracted, smoothed PSD in the excess region, with the Gaussian fit."""
    g = s["global"]
    ax.plot(g["region_freq"], g["region_pow"], color="gray", lw=1)
    xx = np.linspace(g["region_freq"].min(), g["region_freq"].max(), 2000)
    ax.plot(xx, models.gaussian(xx, *g["gauss"]), "r-")
    ax.axvline(s["numax0"], color="k", ls=":", label=f"input numax0={s['numax0']:.1f}")
    ax.axvline(s["numax_smooth"], color="b", ls="--", label=f"smooth={s['numax_smooth']:.1f}")
    ax.axvline(s["numax_gauss"], color="r", ls="--", label=fr"Gaussian={s['numax_gauss']:.1f}")
    ax.legend(fontsize=7)
    ax.set_title(r"$\nu_{\rm max}$ (smoothed max + Gaussian fit)")
    ax.set_xlabel(r"Frequency [$\mu$Hz]")


def _plot_acf(ax, s):
    """ACF with where the candidate peaks come from: peaks are the maxima of the WEIGHTED ACF
    (raw ACF x a Gaussian centred on the expected dnu), plotted at their raw ACF height."""
    a = s["acf"]
    ax.plot(a["lag"], a["acf"], color="gray", lw=1, label="ACF")
    ax.plot(a["lag"], a["weighted"], color="C0", lw=0.8, alpha=0.7, label="weighted ACF")
    ax.axvline(a["exp_dnu"], color="C0", ls=":", lw=1, label=fr"expected $\Delta\nu$={a['exp_dnu']:.2f}")
    ax.axvspan(*a["window"], color="r", alpha=0.08)
    ax.plot(*a["peaks"], "o", color="orange", ms=5, label="candidates")
    ax.plot(*a["best"], "o", mfc="none", mec="r", ms=11, label="chosen")
    ax.axvline(s["dnu"], color="r", ls="--", label=fr"$\Delta\nu$={s['dnu']:.3f}")
    ax.legend(fontsize=6, loc="upper right")
    ax.set_title("ACF of background-divided PSD")
    ax.set_xlabel(r"Lag [$\mu$Hz]")


def _plot_dnu(ax, s):
    """Gaussian fit to the ACF peak (zoom window)."""
    a = s["acf"]
    ax.plot(a["zoom_lag"], a["zoom_acf"], "o", color="gray", ms=4)
    xx = np.linspace(a["zoom_lag"].min(), a["zoom_lag"].max(), 1000)
    ax.plot(xx, models.gaussian(xx, *a["gauss"]), "r-")
    ax.set_title(r"$\Delta\nu$ (Gaussian fit to ACF peak)")
    ax.set_xlabel(r"Lag [$\mu$Hz]")


def _plot_zoom(ax, x, raw, smooth, s, xlim, ylabel):
    """Linear-space PSD (raw in light gray, smoothed in black) zoomed around the numax search window,
    with the excess window shaded and the numax values marked."""
    m = models.in_range(x, xlim[0], xlim[1])
    ax.plot(x[m], raw[m], color="lightgray", lw=0.5)
    ax.plot(x[m], smooth[m], "k-", lw=1.2)
    ax.axvspan(*s["ps_mask"], color="orange", alpha=0.15)
    ax.axvline(s["numax0"], color="k", ls=":", lw=1, label=f"input numax0={s['numax0']:.1f}")
    ax.axvline(s["numax_smooth"], color="b", ls="--", lw=1.2, label=f"numax_smooth={s['numax_smooth']:.1f}")
    ax.axvline(s["numax_gauss"], color="r", ls="--", lw=1.2, label=f"numax_gauss={s['numax_gauss']:.1f}")
    ax.set_xlim(*xlim)
    ax.set_ylim(min(0.0, 1.2 * smooth[m].min()), 1.5 * smooth[m].max())   # raw spikes run off the top
    ax.set_xlabel(r"Frequency [$\mu$Hz]")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7)


# ----------------------------------------------------------------------
# panel 1 (initial numax estimate) and the echelle: final pass only
# ----------------------------------------------------------------------
def _plot_estimate(ax, star):
    cfg = star.cfg
    if "numax_estimate" in star.plot_data:                    # collapsed-ACF method
        d = star.plot_data["numax_estimate"]
        for t in star.numax_trials:
            ax.plot(t["centers"], t["metric"], ".", alpha=0.4)
        best = d["best"]
        xx = np.linspace(best["centers"].min(), best["centers"].max(), 1000)
        ax.plot(xx, models.gaussian(xx, *best["fit"]), "r-")
        ax.axvline(star.initial_numax, color="r", ls="--", label=f"numax0={star.initial_numax:.1f}")
        ax.legend(fontsize=7)
    elif "nusyd" in star.plot_data:                           # nuSYD
        d = star.plot_data["nusyd"]
        lo, hi = d["limits"]
        m = models.in_range(d["freq"], lo, hi)
        # ax.plot(d["freq"][m], d["ps"][m], color="lightgray", lw=0.5)
        ax.plot(d["freq"][m], d["smooth"][m], "r-", lw=1.5)
        ax.axvspan(*d["edges"], color="orange", alpha=0.15)
        ax.axvline(d["numax_uncorr"], color="r", ls=":", label=f"peak={d['numax_uncorr']:.1f}")
        ax.axvline(star.initial_numax, color="r", ls="--", label=f"numax0={star.initial_numax:.1f}")
        ax.set_ylim(0, 1.5 * d["smooth"][m].max())
        ax.set_xlim(lo, hi)
        ax.legend(fontsize=7)
    else:
        ax.text(0.5, 0.5, f"numax provided\n({star.numax0:.1f} muHz)", ha="center", va="center", transform=ax.transAxes)
    ax.set_title(r"1. $\nu_{\rm max}$ initial estimate")
    ax.set_xlabel(r"Frequency [$\mu$Hz]")


def _plot_echelle(ax, star):
    if getattr(star, "echelle_ed", None) is not None:
        ax.imshow(star.echelle_ed, origin="lower", aspect="auto",
                  extent=star.echelle_extent, cmap="Blues", interpolation="none")
        ax.set_title(fr"6. echelle ($\Delta\nu$={star.dnu:.3f})")
    else:
        ax.set_title("6. echelle (not available)")
    ax.set_xlabel(r"Frequency mod $\Delta\nu$ [$\mu$Hz]")
    ax.set_ylabel(r"Frequency [$\mu$Hz]")


# ----------------------------------------------------------------------
def _save(fig, star, name, outdir):
    cfg = star.cfg
    outdir = Path(outdir or (Path(cfg.outdir) / star.name))
    outdir.mkdir(parents=True, exist_ok=True)
    path = _next_available_path(outdir / f"{star.name}_{name}.png", cfg.overwrite)
    fig.savefig(path, dpi=150)
    if cfg.verbose:
        print(f"# plot written to {path}")


def make_plot(star, show=False, save=True, outdir=None):
    cfg = star.cfg
    s = star.history[-1]                                       # final pass
    figs = []

    # ---- final-pass figure: 6 panels ----
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    ((ax1, ax2, ax3), (ax4, ax5, ax6)) = axes
    _plot_estimate(ax1, star)
    _plot_bg(ax2, star, s);    ax2.set_title(f"2. background fit ({s['n_laws']} Harvey law(s))")
    _plot_numax(ax3, s);       ax3.set_title(r"3. $\nu_{\rm max}$ (smoothed max + Gaussian fit)")
    _plot_acf(ax4, s);         ax4.set_title("4. ACF of background-divided PSD")
    _plot_dnu(ax5, s);         ax5.set_title(r"5. $\Delta\nu$ (Gaussian fit to ACF peak)")
    _plot_echelle(ax6, star)
    fig.suptitle(f"{star.name}", fontsize=14)
    fig.tight_layout()
    figs.append(fig)
    if save:
        _save(fig, star, "diagnostics", outdir)

    # ---- one row per pass, only if the fit was iterated ----
    if len(star.history) > 1:
        n = len(star.history)
        fig2, rows = plt.subplots(n, 3, figsize=(12, 3.3 * n), squeeze=False)
        for k, (snap, row) in enumerate(zip(star.history, rows)):
            _plot_bg(row[0], star, snap);  row[0].set_title(f"pass {k}: background fit (numax0={snap['numax0']:.1f})")
            _plot_numax(row[1], snap)
            _plot_acf(row[2], snap)
        fig2.suptitle(f"{star.name}: iterations", fontsize=14)
        fig2.tight_layout()
        figs.append(fig2)
        if save:
            _save(fig2, star, "iterations", outdir)

    # ---- psd figure, 3 rows: PSD + background fit | background-subtracted | background-divided ----
    fig3, (ax_a, ax_b, ax_c) = plt.subplots(3, 1, figsize=(10, 9))
    f, (lo, hi) = star.frequency, s["ps_mask"]
    xlim = (max(f.min(), lo - 0.5 * (hi - lo)), min(f.max(), hi + 0.5 * (hi - lo)))   # window +/- half its width
    _plot_bg(ax_a, star, s)
    # same box width as the ACF (--sp)
    _plot_zoom(ax_b, f, star.bg_sub, star.sp_smooth(star.bg_sub), s, xlim,
               r"PSD $-$ background [ppm$^2$/$\mu$Hz]")
    ax_b.set_title("background-subtracted PSD (black: box-smoothed as for the ACF, --sp)")
    _plot_zoom(ax_c, f, star.bg_div, star.bgcorr_smooth, s, xlim, r"PSD / background")
    ax_c.set_title("background-divided PSD (black: box-smoothed as for the ACF, --sp)")
    fig3.suptitle(fr"{star.name}: $\nu_{{\rm max}}$ (Gaussian) = {s['numax_gauss']:.2f} $\mu$Hz, "
                  fr"$\nu_{{\rm max}}$ (smoothed) = {s['numax_smooth']:.2f} $\mu$Hz", fontsize=13)
    fig3.tight_layout()
    figs.append(fig3)
    if save:
        _save(fig3, star, "psd", outdir)

    if show:
        plt.show()
    else:
        for f in figs:
            plt.close(f)
    return figs[0]
