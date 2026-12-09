#!/usr/bin/env python3
"""
Generate a rate-evolution plot and fit considering exclusively the runs in November 2026:
Runs 16204, 16205, 16206, 16207, 16208, and 16209.

Performs two fits of the DAQ deadtime-corrected event rate:
1. Free fit: R(t) = R0 * (1/2)^(t / T_1/2) + R_bg (floating T_1/2 and R_bg)
2. Fixed half-life fit: R(t) = R0 * (1/2)^(t / 3.82) + R_bg (fixing T_1/2 = 3.82 d for Rn-222)
   to extract the corresponding constant alpha background R_bg.
"""

import os
import shutil
import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.optimize import curve_fit

def exp_free(t, r0, t_half, r_bg):
    return r0 * (0.5 ** (t / t_half)) + r_bg

def exp_fixed(t, r0, r_bg):
    return r0 * (0.5 ** (t / 3.82)) + r_bg

def exp_nobg(t, r0, t_half):
    return r0 * (0.5 ** (t / t_half))

def main():
    summary_csv = "/home/pnovella/Physics/NEXT/sw/AI/LSC_SC_Nov26/s2_light_yield_and_rate_summary.csv"
    out_dir_ws = "/home/pnovella/Physics/NEXT/sw/AI/LSC_SC_Nov26"
    out_dir_ai = "/home/pnovella/Physics/NEXT/AI"
    artifact_dir = "/home/pnovella/.gemini/antigravity/brain/d71fa333-a951-4076-b839-a803dcfbfedd"

    df_all = pd.read_csv(summary_csv)
    # Select only November runs
    df = df_all[df_all["run"] >= 16204].copy().reset_index(drop=True)

    # Reference time: Run 16204 median timestamp
    t0_days = df["days"].iloc[0]
    df["t_nov_days"] = df["days"] - t0_days

    # Datetime objects
    dates = [datetime.datetime.strptime(s, "%Y-%m-%d %H:%M") for s in df["date_str"]]
    t_days = df["t_nov_days"].values
    r_corr = df["rate_1s1_corr_det"].values
    r_err = df["rate_1s1_corr_err"].values

    # Half-duration of runs for horizontal error bars
    xerr_days = (df["dur_hr"].values / 24.0) / 2.0
    xerr_timedelta = [datetime.timedelta(hours=h / 2.0) for h in df["dur_hr"].values]

    # Total error with 0.5% uncorrelated systematic uncertainty added in quadrature
    r_err_syst05 = np.sqrt(r_err**2 + (0.005 * r_corr)**2)

    # =========================================================================
    # FIT 1: Free Fit (R0, T_1/2, R_bg floating) - Purely Stat Error
    # =========================================================================
    popt_free, pcov_free = curve_fit(
        exp_free, t_days, r_corr,
        sigma=r_err, absolute_sigma=True,
        p0=[3.5, 3.82, 0.2],
        bounds=([0.0, 0.5, 0.0], [20.0, 20.0, 5.0])
    )
    r0_free, th_free, bg_free = popt_free
    r0_free_err, th_free_err, bg_free_err = np.sqrt(np.diag(pcov_free))
    chi2_free = np.sum(((r_corr - exp_free(t_days, *popt_free)) / r_err) ** 2)
    ndf_free = len(t_days) - 3

    # =========================================================================
    # FIT 2: Fixed Half-life Fit (T_1/2 = 3.82 d fixed, R0 and R_bg floating) - Stat Error
    # =========================================================================
    popt_fixed, pcov_fixed = curve_fit(
        exp_fixed, t_days, r_corr,
        sigma=r_err, absolute_sigma=True,
        p0=[3.5, 0.2],
        bounds=([0.0, 0.0], [20.0, 5.0])
    )
    r0_fixed, bg_fixed = popt_fixed
    r0_fixed_err, bg_fixed_err = np.sqrt(np.diag(pcov_fixed))
    chi2_fixed = np.sum(((r_corr - exp_fixed(t_days, *popt_fixed)) / r_err) ** 2)
    ndf_fixed = len(t_days) - 2

    # =========================================================================
    # FIT 3: No Background Fit (T_1/2 floating, R_bg = 0) - Stat Error
    # =========================================================================
    popt_nobg, pcov_nobg = curve_fit(
        exp_nobg, t_days, r_corr,
        sigma=r_err, absolute_sigma=True,
        p0=[3.5, 3.82],
        bounds=([0.0, 0.5], [20.0, 20.0])
    )
    r0_nobg, th_nobg = popt_nobg
    r0_nobg_err, th_nobg_err = np.sqrt(np.diag(pcov_nobg))
    chi2_nobg = np.sum(((r_corr - exp_nobg(t_days, *popt_nobg)) / r_err) ** 2)
    ndf_nobg = len(t_days) - 2

    # =========================================================================
    # FITS WITH 0.5% UNCORRELATED SYSTEMATIC UNCERTAINTY
    # =========================================================================
    popt_free_s05, pcov_free_s05 = curve_fit(
        exp_free, t_days, r_corr,
        sigma=r_err_syst05, absolute_sigma=True,
        p0=[3.5, 3.82, 0.2],
        bounds=([0.0, 0.5, 0.0], [20.0, 20.0, 5.0])
    )
    r0_fs05, th_fs05, bg_fs05 = popt_free_s05
    r0_fs05_err, th_fs05_err, bg_fs05_err = np.sqrt(np.diag(pcov_free_s05))
    chi2_free_s05 = np.sum(((r_corr - exp_free(t_days, *popt_free_s05)) / r_err_syst05) ** 2)

    popt_fixed_s05, pcov_fixed_s05 = curve_fit(
        exp_fixed, t_days, r_corr,
        sigma=r_err_syst05, absolute_sigma=True,
        p0=[3.5, 0.2],
        bounds=([0.0, 0.0], [20.0, 5.0])
    )
    r0_fxs05, bg_fxs05 = popt_fixed_s05
    r0_fxs05_err, bg_fxs05_err = np.sqrt(np.diag(pcov_fixed_s05))
    chi2_fixed_s05 = np.sum(((r_corr - exp_fixed(t_days, *popt_fixed_s05)) / r_err_syst05) ** 2)

    popt_nobg_s05, pcov_nobg_s05 = curve_fit(
        exp_nobg, t_days, r_corr,
        sigma=r_err_syst05, absolute_sigma=True,
        p0=[3.5, 3.82],
        bounds=([0.0, 0.5], [20.0, 20.0])
    )
    r0_nbs05, th_nbs05 = popt_nobg_s05
    r0_nbs05_err, th_nbs05_err = np.sqrt(np.diag(pcov_nobg_s05))
    chi2_nobg_s05 = np.sum(((r_corr - exp_nobg(t_days, *popt_nobg_s05)) / r_err_syst05) ** 2)

    print("=================================================================")
    print("NOVEMBER 2026 ALPHA EVENT RATE EVOLUTION & FITS (RUNS 16204-16244)")
    print("=================================================================")
    for _, row in df.iterrows():
        run_id = int(row["run"])
        tag = "ELOG" if run_id in [16204, 16207, 16208, 16209, 16211, 16213, 16219, 16221, 16241, 16242, 16243, 16244] else "Interp"
        print(
            f"  Run {run_id} ({row['date_str']}): t = {row['t_nov_days']:.2f} d | "
            f"R_meas = {row['rate_1s1_meas_det']:.3f} Hz | "
            f"eps_DAQ = {row['daq_eff']*100:.1f}% ({tag}) | "
            f"R_corr = {row['rate_1s1_corr_det']:.3f} +/- {row['rate_1s1_corr_err']:.3f} Hz"
        )
    print("-----------------------------------------------------------------")
    print("FIT RESULTS (STATISTICAL UNCERTAINTIES ONLY):")
    print(f"1. Free Fit (T_1/2 floating):")
    print(f"   R0      = {r0_free:.4f} +/- {r0_free_err:.4f} Hz")
    print(f"   T_1/2   = {th_free:.4f} +/- {th_free_err:.4f} days")
    print(f"   R_bg    = {bg_free:.4f} +/- {bg_free_err:.4f} Hz")
    print(f"   Chi2/ndf= {chi2_free:.2f} / {ndf_free} = {chi2_free/ndf_free:.2f}")
    print(f"2. Fixed T_1/2 = 3.82 d Fit (Rn-222):")
    print(f"   R0      = {r0_fixed:.4f} +/- {r0_fixed_err:.4f} Hz")
    print(f"   T_1/2   = 3.8200 days (fixed)")
    print(f"   R_bg    = {bg_fixed:.4f} +/- {bg_fixed_err:.4f} Hz")
    print(f"   Chi2/ndf= {chi2_fixed:.2f} / {ndf_fixed} = {chi2_fixed/ndf_fixed:.2f}")
    print(f"3. No Background Fit (R_bg = 0):")
    print(f"   R0      = {r0_nobg:.4f} +/- {r0_nobg_err:.4f} Hz")
    print(f"   T_1/2   = {th_nobg:.4f} +/- {th_nobg_err:.4f} days")
    print(f"   Chi2/ndf= {chi2_nobg:.2f} / {ndf_nobg} = {chi2_nobg/ndf_nobg:.2f}")
    print("-----------------------------------------------------------------")
    print("FIT RESULTS (WITH 0.5% UNCORRELATED SYSTEMATIC UNCERTAINTY IN QUADRATURE):")
    print(f"1. Free Fit (T_1/2 floating):")
    print(f"   R0      = {r0_fs05:.4f} +/- {r0_fs05_err:.4f} Hz")
    print(f"   T_1/2   = {th_fs05:.4f} +/- {th_fs05_err:.4f} days")
    print(f"   R_bg    = {bg_fs05:.4f} +/- {bg_fs05_err:.4f} Hz")
    print(f"   Chi2/ndf= {chi2_free_s05:.2f} / {ndf_free} = {chi2_free_s05/ndf_free:.2f}")
    print(f"2. Fixed T_1/2 = 3.82 d Fit (Rn-222):")
    print(f"   R0      = {r0_fxs05:.4f} +/- {r0_fxs05_err:.4f} Hz")
    print(f"   T_1/2   = 3.8200 days (fixed)")
    print(f"   R_bg    = {bg_fxs05:.4f} +/- {bg_fxs05_err:.4f} Hz")
    print(f"   Chi2/ndf= {chi2_fixed_s05:.2f} / {ndf_fixed} = {chi2_fixed_s05/ndf_fixed:.2f}")
    print(f"3. No Background Fit (R_bg = 0):")
    print(f"   R0      = {r0_nbs05:.4f} +/- {r0_nbs05_err:.4f} Hz")
    print(f"   T_1/2   = {th_nbs05:.4f} +/- {th_nbs05_err:.4f} days")
    print(f"   Chi2/ndf= {chi2_nobg_s05:.2f} / {ndf_nobg} = {chi2_nobg_s05/ndf_nobg:.2f}")
    print("-----------------------------------------------------------------")
    print("POINT-BY-POINT PULLS (Fixed T_1/2 = 3.82 d with Background):")
    print("Run    t [d]   R_corr [Hz]   R_fit [Hz]   Residual [Hz]   Pull (Stat)   Pull (0.5% Syst)")
    pred_fixed = exp_fixed(t_days, *popt_fixed)
    pulls_stat = (r_corr - pred_fixed) / r_err
    pred_fixed_s05 = exp_fixed(t_days, *popt_fixed_s05)
    pulls_s05 = (r_corr - pred_fixed_s05) / r_err_syst05
    for i, row in df.iterrows():
        run_id = int(row["run"])
        print(f"{run_id:<6} {t_days[i]:>6.2f} {r_corr[i]:>12.4f} {pred_fixed[i]:>12.4f} {r_corr[i]-pred_fixed[i]:>14.4f} {pulls_stat[i]:>12.2f} {pulls_s05[i]:>17.2f}")
    print("=================================================================\n")

    # -------------------------------------------------------------------------
    # Plot Generation
    # -------------------------------------------------------------------------
    plt.rcParams.update({
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 14.5,
        'xtick.labelsize': 11.5,
        'ytick.labelsize': 12,
        'figure.titlesize': 16
    })

    fig, ax = plt.subplots(figsize=(12.2, 7.6), dpi=150)
    ax.grid(True, linestyle="--", alpha=0.5, zorder=1)

    # Grid for smooth curves
    t_grid = np.linspace(-0.2, 13.5, 400)
    ref_dt = dates[0] - datetime.timedelta(days=df["t_nov_days"].iloc[0])
    dates_grid = [ref_dt + datetime.timedelta(days=d) for d in t_grid]

    # Plot Fit 1 (Free fit)
    ax.plot(
        dates_grid, exp_free(t_grid, *popt_free),
        '--', color='#1f77b4', linewidth=2.3, alpha=0.9,
        label=(
            f'Fit 1 (Free): $R(t) = R_0 (1/2)^{{t/T_{{1/2}}}} + R_{{\\mathrm{{bg}}}}$\n'
            f'  $T_{{1/2}} = {th_free:.2f} \\pm {th_free_err:.2f}$ d, '
            f'$R_{{\\mathrm{{bg}}}} = {bg_free:.2f} \\pm {bg_free_err:.2f}$ Hz, '
            f'$R_0 = {r0_free:.2f} \\pm {r0_free_err:.2f}$ Hz'
        ),
        zorder=3
    )

    # Plot Fit 2 (Fixed half-life 3.82 d)
    ax.plot(
        dates_grid, exp_fixed(t_grid, *popt_fixed),
        '-', color='#2ca02c', linewidth=2.4, alpha=0.9,
        label=(
            f'Fit 2 (Fixed $T_{{1/2}} = 3.82$ d, $^{{222}}\\mathrm{{Rn}}$):\n'
            f'  $R_{{\\mathrm{{bg}}}} = {bg_fixed:.2f} \\pm {bg_fixed_err:.2f}$ Hz, '
            f'$R_0 = {r0_fixed:.2f} \\pm {r0_fixed_err:.2f}$ Hz'
        ),
        zorder=3
    )

    # Horizontal lines indicating background levels
    ax.axhline(bg_fixed, color='#2ca02c', linestyle=':', linewidth=1.5, alpha=0.8,
               label=f'Extracted BG Level (Fit 2): $R_{{\\mathrm{{bg}}}} = {bg_fixed:.3f}$ Hz')

    # Data points: measured runs (16204, 16207–16244)
    mask_meas = df["run"].isin([16204, 16207, 16208, 16209, 16211, 16213, 16219, 16221, 16241, 16242, 16243, 16244])
    dates_meas = [dates[i] for i in range(len(dates)) if mask_meas[i]]
    xerr_meas = [xerr_timedelta[i] for i in range(len(dates)) if mask_meas[i]]
    r_corr_meas = r_corr[mask_meas]
    r_err_meas = r_err[mask_meas]

    ax.errorbar(
        dates_meas, r_corr_meas,
        yerr=r_err_meas, xerr=xerr_meas,
        fmt='s', color='#8c1111', markerfacecolor='#d62728', markeredgecolor='#8c1111',
        markersize=9, markeredgewidth=1.6, ecolor='#8c1111', elinewidth=1.8, capsize=4,
        label=r'November Runs (ELOG $\varepsilon_{\mathrm{DAQ}}$ Measured)',
        zorder=5
    )

    # Data points: interpolated runs (16205, 16206)
    mask_interp = df["run"].isin([16205, 16206])
    dates_interp = [dates[i] for i in range(len(dates)) if mask_interp[i]]
    xerr_interp = [xerr_timedelta[i] for i in range(len(dates)) if mask_interp[i]]
    r_corr_interp = r_corr[mask_interp]
    r_err_interp = r_err[mask_interp]

    ax.errorbar(
        dates_interp, r_corr_interp,
        yerr=r_err_interp, xerr=xerr_interp,
        fmt='D', color='#8c1111', markerfacecolor='#ffe6e6', markeredgecolor='#8c1111',
        markersize=9.5, markeredgewidth=2.2, ecolor='#8c1111', elinewidth=1.8, capsize=4,
        label=r'November Runs (Interpolated $\varepsilon_{\mathrm{DAQ}}$: 16205 & 16206)',
        zorder=5
    )

    # Annotations for each run: alternating high-low positioning
    offsets = {
        16204: (-16, 24),
        16205: (18, 22),
        16206: (-24, -34),
        16207: (18, 24),
        16208: (-22, -34),
        16209: (0, 24),
        16211: (0, -34),
        16213: (0, 24),
        16219: (0, -34),
        16221: (0, 24),
        16241: (0, -34),
        16242: (0, 24),
        16243: (0, -34),
        16244: (0, 24),
    }

    for i, row in df.iterrows():
        run_id = int(row["run"])
        dx, dy = offsets.get(run_id, (0, 18))
        tag = "" if run_id in [16204, 16207, 16208, 16209, 16211, 16213, 16219, 16221, 16241, 16242, 16243, 16244] else " (interp)"
        ax.annotate(
            f"Run {run_id}{tag}\n{row['rate_1s1_corr_det']:.2f} Hz\n($\\varepsilon={row['daq_eff']*100:.1f}\\%$)",
            xy=(dates[i], row["rate_1s1_corr_det"]),
            xytext=(dx, dy), textcoords="offset points",
            ha="center", fontsize=8.4, fontweight="bold", color="#8c1111",
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="#fff5f5" if "interp" in tag else "white",
                edgecolor="#d62728",
                linestyle="--" if "interp" in tag else "-",
                linewidth=1.2, alpha=0.94
            ),
            zorder=6
        )

    # X-axis format
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d\n%H:%M'))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.set_xlabel("Date (November 2026, UTC)", fontweight="bold")
    ax.set_ylabel(r"Deadtime-Corrected Alpha Rate [Hz] ($nS_{1,2} \geq 1, S_{2e} > 250$ kpes)", fontweight="bold")
    ax.set_title(r"NEXT-100 November 2026 Alpha Rate Evolution & Fits ($E_{\mathrm{drift}} = 199$ V/cm, 7 LDCs)", fontweight="bold", pad=12)

    # Secondary X-axis on top showing elapsed days from Run 16204
    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    d_start = dates[0]
    tick_dates = [d_start + datetime.timedelta(days=d) for d in range(15)]
    ax_top.set_xticks([mdates.date2num(d) for d in tick_dates])
    ax_top.set_xticklabels([f"+{d} d" if d > 0 else "t=0" for d in range(15)])
    ax_top.set_xlabel(r"Elapsed Time $\Delta t$ [days] (since Run 16204)", fontweight="bold", labelpad=8)

    ax.set_ylim(0.0, 4.4)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=10.0)

    fig.autofmt_xdate(rotation=0, ha='center')
    plt.tight_layout()

    out_name = "november_rate_evolution_and_fits.png"
    path_ws = os.path.join(out_dir_ws, out_name)
    path_ai = os.path.join(out_dir_ai, out_name)
    path_art = os.path.join(artifact_dir, out_name)

    fig.savefig(path_ws)
    shutil.copy(path_ws, path_ai)
    if os.path.exists(artifact_dir):
        shutil.copy(path_ws, path_art)
    plt.close(fig)

    print(f"Saved November rate evolution and fits plot to:\n  - {path_ws}\n  - {path_ai}\n  - {path_art}")

if __name__ == "__main__":
    main()
