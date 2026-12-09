#!/usr/bin/env python3
"""
Diagnostic analysis and figure illustrating the origin and impact of cathode-plated 210Po
in the NEXT-100 radon & cathode 214Bi analysis (Sec. 4.2-4.3 of LPR paper).
"""

import os
import glob
import shutil
import tables
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binned_statistic_2d
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import curve_fit

def exp_fix(t, r0, bg):
    return r0 * (0.5 ** (t / 3.8235)) + bg

def main():
    data_dir = "/home/pnovella/Physics/NEXT/DATA/NEXT100/alphas"
    out_dir_ws = "/home/pnovella/Physics/NEXT/sw/AI/LSC_SC_Nov26"
    out_dir_ai = "/home/pnovella/Physics/NEXT/AI"
    artifact_dir = "/home/pnovella/.gemini/antigravity/brain/54bff07e-5a25-4345-a473-c0366863cc47"
    summary = pd.read_csv(os.path.join(out_dir_ws, "s2_light_yield_and_rate_summary.csv"))

    nbins = 24
    xy_range = 480.0
    x_edges = np.linspace(-xy_range, xy_range, nbins + 1)
    y_edges = np.linspace(-xy_range, xy_range, nbins + 1)
    x_cents = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_cents = 0.5 * (y_edges[:-1] + y_edges[1:])

    e_cath_oct, w_cath_oct = [], []
    e_cath_last5, w_cath_last5 = [], []
    tot_eff_oct = 0.0
    tot_eff_last5 = 0.0

    nov_days = []
    r_low_all, r_low_err = [], []
    r_mid_all, r_mid_err = [], []
    r_hi_all, r_hi_err = [], []

    for idx, row in summary.iterrows():
        r = int(row["run"])
        tau = row["tau_ms"] * 1000.0
        eff_t = row["dur_hr"] * 3600.0 * row["daq_eff"] * (row["n_ldc"] / 7.0)
        fs = sorted(glob.glob(os.path.join(data_dir, f"run_{r}_ldc*_sophronia.h5")))
        dt, s2e, ns1, ns2, x, y, r_pos = [], [], [], [], [], [], []
        for f in fs:
            with tables.open_file(f, "r") as h5:
                t = h5.root.DST.Events
                dt.append(t.col("DT"))
                s2e.append(t.col("S2e"))
                ns1.append(t.col("nS1"))
                ns2.append(t.col("nS2"))
                x.append(t.col("X"))
                y.append(t.col("Y"))
                r_pos.append(t.col("R"))
        dt = np.concatenate(dt)
        s2e = np.concatenate(s2e)
        ns1 = np.concatenate(ns1)
        ns2 = np.concatenate(ns2)
        x = np.concatenate(x)
        y = np.concatenate(y)
        r_pos = np.concatenate(r_pos)

        s2_lt = s2e * np.exp(dt / tau)
        m_inc = (ns1 == 1) & (ns2 == 1) & (s2e > 250000)
        m_bulk = m_inc & (r_pos < 350) & (dt >= 100) & (dt <= 1400)
        good_s2 = m_bulk & (s2_lt > 350000) & (s2_lt < 600000)

        stat_s2, _, _, _ = binned_statistic_2d(x[good_s2], y[good_s2], s2_lt[good_s2], statistic="median", bins=[x_edges, y_edges])
        stat_filled_s2 = stat_s2[tuple(distance_transform_edt(np.isnan(stat_s2), return_distances=False, return_indices=True))]
        smoothed_s2 = gaussian_filter(stat_filled_s2, sigma=1.0)
        e_ref_s2 = float(np.nanmedian(s2_lt[(r_pos < 100) & good_s2]))
        interp_s2 = RegularGridInterpolator((x_cents, y_cents), e_ref_s2 / smoothed_s2, bounds_error=False, fill_value=None)
        pts = np.vstack([np.clip(x, -xy_range + 5, xy_range - 5), np.clip(y, -xy_range + 5, xy_range - 5)]).T
        s2_corr = s2_lt * interp_s2(pts)

        # Calibrate S2 energy to kinetic alpha energy scale (222Rn E_alpha = 5.4895 MeV)
        e_mev = s2_corr / np.median(s2_corr[good_s2]) * 5.4895

        m_c350 = m_inc & (r_pos < 350) & (dt >= 1435) & (dt <= 1550)
        m_call = m_inc & (dt >= 1435) & (dt <= 1550)

        if r < 16200:
            e_cath_oct.append(e_mev[m_c350])
            tot_eff_oct += eff_t
        if r in [16221, 16241, 16242, 16243, 16244]:
            e_cath_last5.append(e_mev[m_c350])
            tot_eff_last5 += eff_t

        if r >= 16204:
            nov_days.append(row["days"])
            eca = e_mev[m_call]
            n_l = np.sum(eca < 5.60)
            n_m = np.sum((eca >= 5.60) & (eca < 6.50))
            n_h = np.sum(eca >= 6.50)
            r_low_all.append(n_l / eff_t * 1000.0)
            r_low_err.append(np.sqrt(n_l) / eff_t * 1000.0)
            r_mid_all.append(n_m / eff_t * 1000.0)
            r_mid_err.append(np.sqrt(n_m) / eff_t * 1000.0)
            r_hi_all.append(n_h / eff_t * 1000.0)
            r_hi_err.append(np.sqrt(n_h) / eff_t * 1000.0)

    e_cath_oct = np.concatenate(e_cath_oct)
    e_cath_last5 = np.concatenate(e_cath_last5)

    nov_days = np.array(nov_days)
    t_nov = nov_days - nov_days[0]
    r_low_all = np.array(r_low_all); r_low_err = np.array(r_low_err)
    r_mid_all = np.array(r_mid_all); r_mid_err = np.array(r_mid_err)
    r_hi_all = np.array(r_hi_all); r_hi_err = np.array(r_hi_err)

    p_low, c_low = curve_fit(exp_fix, t_nov, r_low_all, sigma=r_low_err, absolute_sigma=True, p0=[350, 65])
    e_low = np.sqrt(np.diag(c_low))
    p_mid, c_mid = curve_fit(exp_fix, t_nov, r_mid_all, sigma=r_mid_err, absolute_sigma=True, p0=[160, 0])
    e_mid = np.sqrt(np.diag(c_mid))
    p_hi, c_hi = curve_fit(exp_fix, t_nov, r_hi_all, sigma=r_hi_err, absolute_sigma=True, p0=[190, 0])
    e_hi = np.sqrt(np.diag(c_hi))

    plt.rcParams.update({
        'font.size': 11.5,
        'axes.labelsize': 13,
        'axes.titlesize': 13.5,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), dpi=150)

    # Panel (a): Normalized shape comparison of Cathode Energy Spectrum (Oct High-Rn vs Nov Last 5 Days)
    bins_e = np.linspace(3.2, 8.6, 91)
    ax1.hist(e_cath_oct, bins=bins_e, density=True, histtype="stepfilled", color="#ff9900", alpha=0.45, edgecolor="#b36b00", lw=1.8,
             label="High-Rn Cathode Spectrum (Oct 2026, Runs 16158–16190)")
    ax1.hist(e_cath_last5, bins=bins_e, density=True, histtype="step", color="#1f3b8c", lw=2.3,
             label="Low-Rn Cathode Spectrum (Last 5 Days, Runs 16221–16244)")

    ax1.axvline(5.304, color="#d62728", ls="--", lw=1.8, label=r"$^{210}\mathrm{Po}$ $E_\alpha = 5.30$ MeV")
    ax1.axvline(6.002, color="#2ca02c", ls=":", lw=1.8, label=r"$^{218}\mathrm{Po}$ $E_\alpha = 6.00$ MeV")
    ax1.axvline(7.687, color="#9467bd", ls="-.", lw=1.8, label=r"$^{214}\mathrm{Po}$ $E_\alpha = 7.69$ MeV")

    ax1.annotate(
        r"$\mathbf{Steady\text{-}State\ ^{210}Po}$" "\n"
        r"$\mathbf{Dominates\ in\ Low\text{-}Rn}$" "\n"
        r"($^{210}\mathrm{Pb}$, $T_{1/2}=22.2$ yr)",
        xy=(5.02, 0.65), xytext=(4.05, 0.72),
        arrowprops=dict(facecolor="#1f3b8c", edgecolor="#1f3b8c", width=1.4, headwidth=5.5, shrink=0.06),
        fontsize=9.0, fontweight="bold", color="#1f3b8c", ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#eef4ff", edgecolor="#1f3b8c", alpha=0.95)
    )
    ax1.annotate(
        r"$\mathbf{^{218}Po\ &\ ^{214}Po\ Decay\ Away}$" "\n"
        r"($T_{1/2} = 3.82$ d)",
        xy=(7.15, 0.14), xytext=(7.15, 0.42),
        arrowprops=dict(facecolor="#b36b00", edgecolor="#b36b00", width=1.4, headwidth=5.5, shrink=0.06),
        fontsize=9.0, fontweight="bold", color="#804d00", ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff8eb", edgecolor="#b36b00", alpha=0.95)
    )

    ax1.set_xlim(3.2, 8.6)
    ax1.set_ylim(0, 1.02)
    ax1.set_xlabel(r"Cathode Alpha $S_2$ Energy [MeV] ($Z \approx 1187$ mm, $R < 350$ mm)", fontweight="bold")
    ax1.set_ylabel("Normalized Probability Density [1 / MeV]", fontweight="bold")
    ax1.set_title(r"(a) Cathode $\alpha$ Energy Spectrum Shape: High-Rn vs Low-Rn", fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8.6, framealpha=0.95)

    # Panel (b): Time evolution of the 3 cathode energy bands in November 2026
    t_grid = np.linspace(0, 13.2, 300)
    ax2.errorbar(t_nov, r_low_all, yerr=r_low_err, fmt="o", color="#d62728", ms=6, label=r"Cathode $E < 5.60$ MeV ($^{210}\mathrm{Po}$ + degraded)")
    ax2.plot(t_grid, exp_fix(t_grid, *p_low), "-", color="#d62728", lw=2.0,
             label=rf"Fit ($E<5.6$ MeV): $R_{{\mathrm{{bg}}}} = +{p_low[1]:.1f} \pm {e_low[1]:.1f}$ mHz ($^{{210}}\mathrm{{Po}}$ floor)")

    ax2.errorbar(t_nov, r_hi_all, yerr=r_hi_err, fmt="s", color="#9467bd", ms=6, label=r"Cathode $E \geq 6.50$ MeV ($^{214}\mathrm{Po}$ peak)")
    ax2.plot(t_grid, exp_fix(t_grid, *p_hi), "--", color="#9467bd", lw=2.0,
             label=rf"Fit ($^{{214}}\mathrm{{Po}}$): $R_{{\mathrm{{bg}}}} = {p_hi[1]:.1f} \pm {e_hi[1]:.1f}$ mHz ($\approx 0$)")

    ax2.errorbar(t_nov, r_mid_all, yerr=r_mid_err, fmt="^", color="#2ca02c", ms=6, label=r"Cathode $5.60 \leq E < 6.50$ MeV ($^{218}\mathrm{Po}$ peak)")
    ax2.plot(t_grid, exp_fix(t_grid, *p_mid), "-.", color="#2ca02c", lw=2.0,
             label=rf"Fit ($^{{218}}\mathrm{{Po}}$): $R_{{\mathrm{{bg}}}} = {p_mid[1]:.1f} \pm {e_mid[1]:.1f}$ mHz ($\approx 0$)")

    ax2.axhline(p_low[1], color="#d62728", ls=":", lw=1.6)
    ax2.axhline(0.0, color="black", ls="-", lw=1.0, alpha=0.5)

    ax2.set_xlim(-0.4, 13.4)
    ax2.set_ylim(-15, 450)
    ax2.set_xlabel("Elapsed Time in November 2026 Since Run 16204 (days)", fontweight="bold")
    ax2.set_ylabel("Cathode Alpha Rate (mHz)", fontweight="bold")
    ax2.set_title(r"(b) November Time Evolution of Cathode $\alpha$ Energy Bands", fontweight="bold")
    ax2.grid(True, ls="--", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=8.6, framealpha=0.94)

    plt.tight_layout()
    for d_out in [out_dir_ws, out_dir_ai, artifact_dir]:
        fig.savefig(os.path.join(d_out, "cathode_po210_impact_diagnostic.png"))
    plt.close(fig)
    print("Saved cathode_po210_impact_diagnostic.png!")

if __name__ == "__main__":
    main()
