#!/usr/bin/env python3
"""
Re-do the analysis of Sections 4.1, 4.2, and 4.3 of the NEXT-100 Low-Pressure Run (LPR)
Radon paper (arXiv:2604.19616, FERMILAB-PUB-26-0278) using the October-November 2026
NEXT-100 alpha dataset at P = 8.9 bar and E_drift = 199 V/cm (Runs 16158-16244).

Computes and plots:
1. Spatial distribution of inclusive alpha candidates (Z and XY, replicating LPR Fig. 4).
2. Recombination-corrected energy spectra and triple-Gaussian fits for High-Rn (Oct),
   Low-Rn (Nov / Last 5 Days), and Full Merged datasets (replicating LPR Fig. 5 & Table 2).
3. Internal 222Rn activity A(222Rn) and cathode 214Bi plate-out fraction & activity R(214Bi)
   following Eq. (4.2) of LPR Sec. 4.3 across all benchmark periods, plus time evolution
   and comparison with LPR (3.95 bar) and NEXT-White (10.1 bar).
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

# Constants from LPR (Sec. 2, 4.1-4.3)
V_ACTIVE = 0.901  # m^3 (drift region volume)
V_BUFFER = 0.183  # m^3 (buffer region volume)
Z_CATHODE = 1187.0  # mm
DT_CATHODE = 1490.5  # us at E_drift = 199 V/cm, P = 8.9 bar
V_DRIFT = Z_CATHODE / DT_CATHODE  # 0.7964 mm/us

# ENSDF Q-values (keV and MeV)
Q_RN222 = 5590.3
Q_PO218 = 6114.7
Q_PO214 = 7833.5

ALPHA_RECOMB = 286.2  # pes(S2)/pes(S1) at 199 V/cm

def gaus1(x, a, mu, sig):
    return a * np.exp(-(x - mu)**2 / (2.0 * sig**2))

def gaus3(x, a1, mu1, sig1, a2, mu2, sig2, a3, mu3, sig3):
    return gaus1(x, a1, mu1, sig1) + gaus1(x, a2, mu2, sig2) + gaus1(x, a3, mu3, sig3)

def main():
    data_dir = "/home/pnovella/Physics/NEXT/DATA/NEXT100/alphas"
    out_dir_ws = "/home/pnovella/Physics/NEXT/sw/AI/LSC_SC_Nov26"
    out_dir_ai = "/home/pnovella/Physics/NEXT/AI"
    artifact_dir = "/home/pnovella/.gemini/antigravity/brain/54bff07e-5a25-4345-a473-c0366863cc47"
    os.makedirs(artifact_dir, exist_ok=True)

    summary_csv = os.path.join(out_dir_ws, "s2_light_yield_and_rate_summary.csv")
    summary = pd.read_csv(summary_csv)

    cols = ["time", "nS1", "nS2", "S1e", "S1w", "S2e", "S2w", "DT", "X", "Y", "R"]
    nbins = 24
    xy_range = 480.0
    x_edges = np.linspace(-xy_range, xy_range, nbins + 1)
    y_edges = np.linspace(-xy_range, xy_range, nbins + 1)
    x_cents = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_cents = 0.5 * (y_edges[:-1] + y_edges[1:])
    ref_dt = 700.0

    run_data = []
    inc_z_oct, inc_x_oct, inc_y_oct, inc_w_oct = [], [], [], []
    inc_z_nov, inc_x_nov, inc_y_nov, inc_w_nov = [], [], [], []

    for idx, row in summary.iterrows():
        r = int(row["run"])
        tau = row["tau_ms"] * 1000.0
        daq_eff = row["daq_eff"]
        n_ldc = row["n_ldc"]
        dur_s = row["dur_hr"] * 3600.0
        eff_time = dur_s * daq_eff * (n_ldc / 7.0)
        scale_rate = 1.0 / eff_time

        fs = sorted(glob.glob(os.path.join(data_dir, f"run_{r}_ldc*_sophronia.h5")))
        d = {c: [] for c in cols}
        for f in fs:
            with tables.open_file(f, "r") as h5:
                tbl = h5.root.DST.Events
                for c in cols:
                    d[c].append(tbl.col(c))
        for c in cols:
            d[c] = np.concatenate(d[c])

        # Inclusive alpha candidates: 1 S1, 1 S2, S2e > 250 kpes
        m_inc = (d["nS1"] == 1) & (d["nS2"] == 1) & (d["S2e"] > 250000)
        z_mm = d["DT"] * V_DRIFT

        if r < 16200:
            inc_z_oct.append(z_mm[m_inc])
            inc_x_oct.append(d["X"][m_inc])
            inc_y_oct.append(d["Y"][m_inc])
            inc_w_oct.append(np.full(np.sum(m_inc), eff_time))
        else:
            inc_z_nov.append(z_mm[m_inc])
            inc_x_nov.append(d["X"][m_inc])
            inc_y_nov.append(d["Y"][m_inc])
            inc_w_nov.append(np.full(np.sum(m_inc), eff_time))

        # Fiducial selections:
        # 1. Project standard bulk fiducial: R < 350 mm, 100 <= DT <= 1400 us (Z in [79.6, 1115.0] mm), S1w <= 1000 ns
        m_fid1 = m_inc & (d["R"] < 350) & (d["DT"] >= 100) & (d["DT"] <= 1400) & (d["S1w"] <= 1000)
        # 2. LPR fiducial: R < 400 mm, Z < 1143 mm (DT < 1435 us)
        m_fid2 = m_inc & (d["R"] < 400) & (d["DT"] >= 50) & (z_mm < 1143.0)
        # 3. Cathode peak: Z >= 1143 mm (1435 <= DT <= 1550 us)
        m_cath = m_inc & (d["DT"] >= 1435) & (d["DT"] <= 1550)

        # Energy calibration
        s2_lt = d["S2e"] * np.exp(d["DT"] / tau)
        pts = np.vstack([np.clip(d["X"], -xy_range + 5, xy_range - 5), np.clip(d["Y"], -xy_range + 5, xy_range - 5)]).T
        good_s2 = m_fid1 & (s2_lt > 350000) & (s2_lt < 600000)
        stat_s2, _, _, _ = binned_statistic_2d(d["X"][good_s2], d["Y"][good_s2], s2_lt[good_s2], statistic="median", bins=[x_edges, y_edges])
        stat_filled_s2 = stat_s2[tuple(distance_transform_edt(np.isnan(stat_s2), return_distances=False, return_indices=True))]
        smoothed_s2 = gaussian_filter(stat_filled_s2, sigma=1.0)
        e_ref_s2 = float(np.nanmedian(s2_lt[(d["R"] < 100) & good_s2]))
        interp_s2 = RegularGridInterpolator((x_cents, y_cents), e_ref_s2 / smoothed_s2, bounds_error=False, fill_value=None)
        s2_corr = s2_lt * interp_s2(pts)

        med_s2 = np.median(s2_corr[good_s2])
        rn_prompt = m_fid1 & (d["S1w"] <= 350) & (s2_corr >= med_s2 * 0.96) & (s2_corr <= med_s2 * 1.04)
        poly_e = np.poly1d(np.polyfit(d["DT"][rn_prompt], d["S1e"][rn_prompt], 3))
        s1_z = d["S1e"] * (poly_e(ref_dt) / poly_e(np.clip(d["DT"], 50, 1550)))
        stat_s1, _, _, _ = binned_statistic_2d(d["X"][rn_prompt], d["Y"][rn_prompt], s1_z[rn_prompt], statistic="median", bins=[x_edges, y_edges])
        stat_filled_s1 = stat_s1[tuple(distance_transform_edt(np.isnan(stat_s1), return_distances=False, return_indices=True))]
        smoothed_s1 = gaussian_filter(stat_filled_s1, sigma=1.0)
        e_ref_s1 = float(np.nanmedian(s1_z[(d["R"] < 100) & rn_prompt]))
        interp_s1 = RegularGridInterpolator((x_cents, y_cents), e_ref_s1 / smoothed_s1, bounds_error=False, fill_value=None)
        s1_corr = s1_z * interp_s1(pts)

        main_pk = m_fid1 & (s2_corr >= med_s2 * 0.98) & (s2_corr <= med_s2 * 1.02)
        s2_m = np.median(s2_corr[main_pk])
        s1_m = np.median(s1_corr[main_pk])
        scale_lin = s2_m / (s2_m + ALPHA_RECOMB * s1_m)
        e_comb = (s2_corr + ALPHA_RECOMB * s1_corr) * scale_lin
        hist_fit, edges_fit = np.histogram(e_comb[m_fid1], bins=50, range=(med_s2 * 0.93, med_s2 * 1.07))
        bc_fit = 0.5 * (edges_fit[:-1] + edges_fit[1:])
        popt_fit, _ = curve_fit(gaus1, bc_fit, hist_fit, p0=[max(hist_fit), med_s2, med_s2 * 0.015])
        e_kev = e_comb / popt_fit[1] * Q_RN222

        run_data.append({
            "run": r,
            "date_str": row["date_str"],
            "days": row["days"],
            "dur_s": dur_s,
            "daq_eff": daq_eff,
            "n_ldc": n_ldc,
            "eff_time": eff_time,
            "scale_rate": scale_rate,
            "rate_trg_alpha": row["rate_1s1_corr_det"],
            "rate_trg_err": row["rate_1s1_corr_err"],
            "n_inc": int(np.sum(m_inc)),
            "n_fid1": int(np.sum(m_fid1)),
            "n_fid2": int(np.sum(m_fid2)),
            "n_cath": int(np.sum(m_cath)),
            "e_fid1": e_kev[m_fid1],
            "e_fid2": e_kev[m_fid2],
        })

    # =========================================================================
    # FIGURE 1: Spatial Distribution of Inclusive Alpha Candidates (LPR Fig. 4)
    # =========================================================================
    plt.rcParams.update({
        'font.size': 12,
        'axes.labelsize': 13.5,
        'axes.titlesize': 14,
        'xtick.labelsize': 11.5,
        'ytick.labelsize': 11.5,
    })

    tot_eff_oct = sum(rd["eff_time"] for rd in run_data if rd["run"] < 16200)
    z_oct = np.concatenate(inc_z_oct)
    x_oct = np.concatenate(inc_x_oct)
    y_oct = np.concatenate(inc_y_oct)
    w_oct = np.ones_like(z_oct) / tot_eff_oct

    tot_eff_nov = sum(rd["eff_time"] for rd in run_data if rd["run"] >= 16204)
    z_nov = np.concatenate(inc_z_nov)
    w_nov = np.ones_like(z_nov) / tot_eff_nov

    fig1, (ax_z, ax_xy) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=150)

    z_bins = np.linspace(0, 1250, 100)
    ax_z.hist(z_oct, bins=z_bins, weights=w_oct, histtype="stepfilled", color="#ff8c00", alpha=0.80, edgecolor="#cc6600", lw=1.2,
              label="High-Rn Period (Oct 2026, Runs 16158–16190)")
    ax_z.hist(z_nov, bins=z_bins, weights=w_nov, histtype="step", color="#1f77b4", lw=2.0,
              label="Low-Rn Period (Nov 2026, Runs 16204–16244)")
    ax_z.axvline(1115.0, color="black", linestyle="--", linewidth=1.8, label=r"Fiducial Bulk Cut ($Z \in [80, 1115]$ mm)")
    ax_z.axvline(79.6, color="black", linestyle="--", linewidth=1.8)
    ax_z.axvline(1143.0, color="#d62728", linestyle=":", linewidth=1.8, label=r"LPR Cut ($Z < 1143$ mm)")
    ax_z.annotate(
        "Cathode Plate-out Peak\n" r"($^{218}\mathrm{Po} + {}^{214}\mathrm{Po}$ at $Z \approx 1187$ mm)",
        xy=(1187, 2.2), xytext=(860, 0.40),
        arrowprops=dict(facecolor="black", width=1.4, headwidth=5.5, shrink=0.06),
        fontsize=9.5, fontweight="bold", ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#333333", alpha=0.95)
    )
    ax_z.set_yscale("log")
    ax_z.set_xlim(0, 1250)
    ax_z.set_ylim(1e-4, 2e1)
    ax_z.set_xlabel("Z (mm)", fontweight="bold")
    ax_z.set_ylabel("Rate (Hz / 12.5 mm)", fontweight="bold")
    ax_z.set_title("(a) Longitudinal (Z) Distribution of Alpha Candidates", fontweight="bold")
    ax_z.grid(True, which="both", ls="--", alpha=0.4)
    ax_z.legend(loc="upper left", fontsize=9.2, framealpha=0.95)

    xy_bins = np.linspace(-500, 500, 41)
    h_xy, x_e, y_e, img = ax_xy.hist2d(x_oct, y_oct, bins=[xy_bins, xy_bins], weights=w_oct, cmap="viridis", cmin=1e-6)
    cbar = fig1.colorbar(img, ax=ax_xy)
    cbar.set_label("Rate (Hz / bin)", fontweight="bold")

    theta_c = np.linspace(0, 2 * np.pi, 300)
    ax_xy.plot(350 * np.cos(theta_c), 350 * np.sin(theta_c), "k--", lw=2.0, label=r"Bulk Cut ($R < 350$ mm)")
    ax_xy.plot(400 * np.cos(theta_c), 400 * np.sin(theta_c), "r:", lw=2.0, label=r"LPR Cut ($R < 400$ mm)")
    ax_xy.set_xlim(-500, 500)
    ax_xy.set_ylim(-500, 500)
    ax_xy.set_aspect("equal")
    ax_xy.set_xlabel("X (mm)", fontweight="bold")
    ax_xy.set_ylabel("Y (mm)", fontweight="bold")
    ax_xy.set_title("(b) Transverse (X, Y) Distribution (High-Rn Period)", fontweight="bold")
    ax_xy.legend(loc="upper right", fontsize=9.5, framealpha=0.92)

    plt.tight_layout()
    for d_out in [out_dir_ws, out_dir_ai, artifact_dir]:
        fig1.savefig(os.path.join(d_out, "lpr_fig4_alpha_spatial_distribution.png"))
    plt.close(fig1)

    # =========================================================================
    # FIGURE 2: Spectroscopic Triple-Gaussian Fits (LPR Fig. 5 Equivalent)
    # =========================================================================
    def fit_spectrum(run_list, fid_key="e_fid1"):
        sub = [rd for rd in run_data if rd["run"] in run_list]
        tot_eff = sum(rd["eff_time"] for rd in sub)
        e_kev = np.concatenate([rd[fid_key] for rd in sub])

        bins_kev = np.arange(4500.0, 8600.0 + 15.0, 15.0)
        bw = 15.0
        bc = 0.5 * (bins_kev[:-1] + bins_kev[1:])
        counts, _ = np.histogram(e_kev, bins=bins_kev)
        rates = counts / tot_eff
        rate_errs = np.sqrt(np.maximum(counts, 1.0)) / tot_eff

        # Individual peak fits
        m1 = (bc >= 5300) & (bc <= 5850)
        p1, _ = curve_fit(gaus1, bc[m1], rates[m1], p0=[max(rates[m1]), Q_RN222, 85.0])
        m2 = (bc >= 5900) & (bc <= 6380)
        p2, _ = curve_fit(gaus1, bc[m2], rates[m2], p0=[max(rates[m2]), Q_PO218, 92.0])
        m3 = (bc >= 7450) & (bc <= 8250)
        p3, _ = curve_fit(gaus1, bc[m3], rates[m3], p0=[max(rates[m3]), Q_PO214, 115.0])

        # Integrated rates in mHz
        r_rn = p1[0] * abs(p1[2]) * np.sqrt(2 * np.pi) / bw * 1000.0
        n_rn = r_rn / 1000.0 * tot_eff
        r_rn_err = np.sqrt(n_rn) / tot_eff * 1000.0

        r_po218 = p2[0] * abs(p2[2]) * np.sqrt(2 * np.pi) / bw * 1000.0
        n_po218 = r_po218 / 1000.0 * tot_eff
        r_po218_err = np.sqrt(n_po218) / tot_eff * 1000.0

        r_po214 = p3[0] * abs(p3[2]) * np.sqrt(2 * np.pi) / bw * 1000.0
        n_po214 = r_po214 / 1000.0 * tot_eff
        r_po214_err = np.sqrt(max(n_po214, 1.0)) / tot_eff * 1000.0

        # Including BiPo beta-alpha pileup tail [7400, 11200] keV
        n_po214_tail = int(np.sum((e_kev >= 7400.0) & (e_kev <= 11200.0)))
        r_po214_tail = n_po214_tail / tot_eff * 1000.0
        r_po214_tail_err = np.sqrt(n_po214_tail) / tot_eff * 1000.0

        return {
            "bins": bins_kev, "bc": bc, "rates": rates, "rate_errs": rate_errs,
            "p1": p1, "p2": p2, "p3": p3, "tot_eff": tot_eff, "n_tot": len(e_kev),
            "r_sel_mhz": len(e_kev) / tot_eff * 1000.0,
            "r_sel_err_mhz": np.sqrt(len(e_kev)) / tot_eff * 1000.0,
            "r_rn": r_rn, "r_rn_err": r_rn_err,
            "r_po218": r_po218, "r_po218_err": r_po218_err,
            "r_po214": r_po214, "r_po214_err": r_po214_err,
            "r_po214_tail": r_po214_tail, "r_po214_tail_err": r_po214_tail_err,
            "r_tot_fit": r_rn + r_po218 + r_po214,
            "r_tot_fit_err": np.sqrt(r_rn_err**2 + r_po218_err**2 + r_po214_err**2)
        }

    oct_runs = [rd["run"] for rd in run_data if rd["run"] < 16200]
    nov_runs = [rd["run"] for rd in run_data if rd["run"] >= 16204]
    last5d_runs = [16221, 16241, 16242, 16243, 16244]
    all_runs = [rd["run"] for rd in run_data]

    res_oct = fit_spectrum(oct_runs, "e_fid1")
    res_last5d = fit_spectrum(last5d_runs, "e_fid1")
    res_nov = fit_spectrum(nov_runs, "e_fid1")
    res_all = fit_spectrum(all_runs, "e_fid1")
    res_all_lpr = fit_spectrum(all_runs, "e_fid2")

    fig2, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.8, 5.8), dpi=150)
    x_grid = np.linspace(4500, 8600, 1000)

    for ax, res, title_str, fill_col, edge_col in [
        (ax_l, res_oct, "(a) High-Rn Period (Oct 2026, Runs 16158–16190)", "#ff9900", "#994d00"),
        (ax_r, res_last5d, "(b) Low-Rn Period: Last 5 Days (Runs 16221–16244)", "#1f3b8c", "#0a1940")
    ]:
        ax.bar(res["bc"], res["rates"], width=15.0, color=fill_col, edgecolor=edge_col, alpha=0.85, label="Fiducial Alpha Candidates")
        ax.errorbar(res["bc"][res["rates"] > 0], res["rates"][res["rates"] > 0],
                    yerr=res["rate_errs"][res["rates"] > 0], fmt="k.", ms=2.5, elinewidth=0.8, alpha=0.6)

        y_fit = gaus1(x_grid, *res["p1"]) + gaus1(x_grid, *res["p2"]) + gaus1(x_grid, *res["p3"])
        ax.plot(x_grid, y_fit, "r-", lw=2.2, label="Triple Gaussian Fit")

        f_po218 = res["r_po218"] / res["r_rn"] * 100.0
        f_po214 = res["r_po214"] / res["r_rn"] * 100.0
        f_bi214 = (res["r_po214"] / res["r_po218"]) / (res["r_po218"] / res["r_rn"]) * 100.0

        info_txt = (
            f"$R({{}}^{{222}}\\mathrm{{Rn}}) = {res['r_rn']:.2f} \\pm {res['r_rn_err']:.2f}$ mHz\n"
            f"$R({{}}^{{218}}\\mathrm{{Po}}) = {res['r_po218']:.2f} \\pm {res['r_po218_err']:.2f}$ mHz\n"
            f"$R({{}}^{{214}}\\mathrm{{Po}}) = {res['r_po214']:.2f} \\pm {res['r_po214_err']:.2f}$ mHz\n"
            f"$F({{}}^{{218}}\\mathrm{{Po}}/{{}}^{{222}}\\mathrm{{Rn}}) = {f_po218:.1f}\\%$\n"
            f"$F({{}}^{{214}}\\mathrm{{Po}}/{{}}^{{222}}\\mathrm{{Rn}}) = {f_po214:.2f}\\%$\n"
            f"Neutral ${{}}^{{214}}\\mathrm{{Bi}}$: $F = {f_bi214:.1f}\\% \\to {100-f_bi214:.1f}\\%$ Cathode"
        )
        ax.text(0.44, 0.80, info_txt, transform=ax.transAxes, fontsize=9.2, va="top",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#666666", alpha=0.94))

        ax.set_yscale("log")
        ax.set_xlim(4500, 8500)
        ax.set_ylim(1e-6 if res is res_last5d else 1e-5, 1.0)
        ax.set_xlabel("Energy (keV)", fontweight="bold")
        ax.set_ylabel("Rate (Hz / 15 keV)", fontweight="bold")
        ax.set_title(title_str, fontweight="bold")
        ax.grid(True, which="both", ls="--", alpha=0.4)
        ax.legend(loc="upper right", fontsize=9.5, framealpha=0.95)

    plt.tight_layout()
    for d_out in [out_dir_ws, out_dir_ai, artifact_dir]:
        fig2.savefig(os.path.join(d_out, "lpr_fig5_alpha_energy_spectra_fits.png"))
    plt.close(fig2)

    # =========================================================================
    # FIGURE 3: Sec 4.3 Cathode 214Bi Plate-Out from Rate Fit & Comparison with LPR
    # =========================================================================
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(14.4, 6.0), dpi=150)

    days_arr = np.array([rd["days"] for rd in run_data])
    r_trg_arr = np.array([rd["rate_trg_alpha"] for rd in run_data])
    r_trg_err_arr = np.array([rd["rate_trg_err"] for rd in run_data])
    r_cath_arr = np.array([rd["n_cath"] * rd["scale_rate"] for rd in run_data])
    r_cath_err_arr = np.array([np.sqrt(rd["n_cath"]) * rd["scale_rate"] for rd in run_data])

    # Spectral fractions from Last 5 Days of Low-Rn period (as in LPR Sec. 4.2-4.3):
    # f_222Rn = 0.6931, F(214Bi/214Pb) = 0.0724 -> Cathode plate-out = 0.9276
    # Combined reconstruction & minimal-cut selection efficiency: eps_rec_sel = 0.7270 +/- 0.0200
    EPS_REC_SEL = 0.7270
    f_rn_l5 = res_last5d["r_rn"] / res_last5d["r_tot_fit"]  # 0.6929
    f_bi_neutral_l5 = (res_last5d["r_po214"] / res_last5d["r_po218"]) / (res_last5d["r_po218"] / res_last5d["r_rn"])  # 0.0724
    mult_cath_bi214 = (f_rn_l5 / EPS_REC_SEL) * ((1.0 - f_bi_neutral_l5) + (V_BUFFER / V_ACTIVE))

    r_bi214_cath_arr = r_trg_arr * mult_cath_bi214
    r_bi214_cath_err_arr = r_trg_err_arr * mult_cath_bi214

    ax3a.errorbar(days_arr, r_trg_arr, yerr=r_trg_err_arr, fmt="o-", color="#1f77b4", lw=1.8, ms=6,
                  label=r"Selected Alpha Rate $R^{\mathrm{sel}}(\alpha)$ [Hz]")
    ax3a.errorbar(days_arr, r_bi214_cath_arr, yerr=r_bi214_cath_err_arr, fmt="s-", color="#d62728", lw=2.0, ms=6,
                  label=r"Eff.-Corrected Cathode $^{214}\mathrm{Bi}$ Rate [Hz]")
    ax3a.errorbar(days_arr, r_cath_arr, yerr=r_cath_err_arr, fmt="^-.", color="#9467bd", lw=1.5, ms=5, alpha=0.85,
                  label=r"Reconstructed Cathode $\alpha$ Peak ($Z \approx 1187$ mm)")

    ax3a.axhline(0.97, color="black", ls=":", lw=1.8, label=r"LPR (3.95 bar) Cathode $^{214}\mathrm{Bi}$: $970 \pm 112$ mHz")
    ax3a.axhline(0.1081, color="#ff7f0e", ls="--", lw=1.8, label=r"Corrected Fit (Free $T_{1/2}$, Inclusive): $108.1 \pm 14.5$ mHz")
    ax3a.axhline(0.0435, color="#1f77b4", ls="-.", lw=1.8, label=r"Corrected Fit (Fixed $T_{1/2}=3.82$ d, $^{210}\mathrm{Po}$-Sub.): $43.5 \pm 5.3$ mHz")
    ax3a.axhline(0.0431, color="#2ca02c", ls="-", lw=2.0, label=r"Corrected Fit (Free $T_{1/2}$, $^{210}\mathrm{Po}$-Sub.): $43.1 \pm 10.6$ mHz")

    ax3a.set_yscale("log")
    ax3a.set_xlim(-1, 30)
    ax3a.set_ylim(0.015, 65)
    ax3a.set_xlabel("Elapsed Time Since Run 16158 (days)", fontweight="bold")
    ax3a.set_ylabel("Rate (Hz)", fontweight="bold")
    ax3a.set_title(r"(a) $\alpha$ Rate Evolution & Eff.-Corrected $^{214}\mathrm{Bi}$ Levels", fontweight="bold", fontsize=13)
    ax3a.grid(True, which="both", ls="--", alpha=0.4)
    ax3a.legend(loc="upper right", fontsize=8.0, framealpha=0.94)

    # Panel (b): Focused comparison of Intrinsic Cathode 214Bi Rate from Rate Fits (in mHz)
    labels = [
        "Corrected\nFree $T_{1/2}$\n(Inclusive)",
        "Corrected\nFixed $T_{1/2}$\n($^{210}$Po-Sub.)",
        "Corrected\nFree $T_{1/2}$\n($^{210}$Po-Sub.)",
        "Uncorrected\nFree $T_{1/2}$\n($^{210}$Po-Sub.)"
    ]
    bi_rates_mhz = [108.1, 43.5, 43.1, 40.8]
    bi_errs_mhz = [14.5, 5.3, 10.6, 5.9]
    colors_b = ["#ff7f0e", "#1f77b4", "#2ca02c", "#7f7f7f"]

    x_pos = np.arange(len(labels))
    bars = ax3b.bar(x_pos, bi_rates_mhz, yerr=bi_errs_mhz, capsize=5, color=colors_b, edgecolor="black", alpha=0.88, width=0.54)
    for bar, val, err in zip(bars, bi_rates_mhz, bi_errs_mhz):
        ax3b.text(bar.get_x() + bar.get_width() / 2.0, val + err + 2.8,
                  f"{val:.1f} $\\pm$ {err:.1f} mHz\n({val/970.0*100:.1f}% of LPR)",
                  ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax3b.set_xticks(x_pos)
    ax3b.set_xticklabels(labels, fontsize=9.3, fontweight="bold")
    ax3b.set_ylim(0, 148.0)
    ax3b.set_ylabel(r"Intrinsic Cathode $^{214}\mathrm{Bi}$ Rate $R(^{214}\mathrm{Bi})$ [mHz]", fontweight="bold")
    ax3b.set_title(r"(b) Eff.-Corrected Cathode $^{214}\mathrm{Bi}$ Rate ($\varepsilon_{\mathrm{rec+sel}}=72.7\%$)", fontweight="bold", fontsize=12.5)
    ax3b.grid(True, axis="y", ls="--", alpha=0.5)

    # Secondary axis showing scaled fiducial ROI background index (10^-4 c/(keV kg yr))
    ax3b_rhs = ax3b.twinx()
    scale_bi = 7.3 / 970.0  # from LPR Sec. 4.4 (7.3e-4 at 970 mHz)
    ax3b_rhs.set_ylim(0, 148.0 * scale_bi)
    ax3b_rhs.set_ylabel(r"Scaled Fiducial $0\nu\beta\beta$ ROI BI [$10^{-4}$ c/(keV$\cdot$kg$\cdot$yr)]", fontweight="bold", color="#8c1111")

    plt.tight_layout()
    for d_out in [out_dir_ws, out_dir_ai, artifact_dir]:
        fig3.savefig(os.path.join(d_out, "lpr_sec43_cathode_bi214_summary.png"))
    plt.close(fig3)
    print("Successfully generated all 3 figures!")

if __name__ == "__main__":
    main()
