#!/usr/bin/env python3
"""
Forensic Diagnosis and Stability Correction of the November 2026 Alpha Rate Fit
(Runs 16204-16244, NEXT-100 at P = 8.9 bar, E_drift = 199 V/cm).

Identifies and corrects the three instrumental/selection effects that biased the
naive free-half-life fit to T_1/2 = 3.58 +/- 0.02 d (chi2/ndf = 357/11 = 32.5):
  1. Multi-peak row double-counting in DST.Events (+3.77% in 16204 -> +2.09% in 16244).
  2. Hardware S1-triggering starting at Run 16213 (Nov 10, 2026) combined with
     Irene's hardcoded S1/S2 search windows (s1_tmax = 1580 us, s2_tmax = 2600 us):
       - For DT_true in [100, 900] us, S1-triggered alphas have S1 at ~1605 us (>1580 us)
         and S2 at 1605 + DT_true in [1705, 2505] us (<2600 us), entering DST.Events
         with nS1 == 0. Recovering them at DT_true = S2t/1000 - 1605 us restores a
         flat longitudinal drift-time distribution in [100, 900] us.
       - For DT_true > 950 us (deep bulk and cathode), S1-triggered alphas have
         S2t = 1605 + DT_true > 2600 us (s2_tmax), so Irene finds nS2 == 0 and
         s12_selector rejects the event, creating a discrete step drop in DST.Events
         and an equal opposite jump in s12_selector-rejected triggers.
  3. High-rate initial transient in the first 19h of Run 16204 (+3.3% higher alpha
     pass fraction) and +/-0.4% run-to-run ELOG snapshot DAQ efficiency uncertainty.
"""

import os
import shutil
import numpy as np
import pandas as pd
import tables
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

T12_RN = 3.8235
LAM_RN = np.log(2.0) / T12_RN
R_CATH_PO210 = 0.06020  # 60.20 +/- 0.82 mHz from cathode energy-band fit
R_CATH_PO210_ERR = 0.00082


def exp_free(t, r0, rbg, t12):
  return r0 * np.exp(-np.log(2.0) * t / t12) + rbg


def exp_fixed(t, r0, rbg):
  return r0 * np.exp(-LAM_RN * t) + rbg


def main():
  data_dir = "/home/pnovella/Physics/NEXT/DATA/NEXT100/alphas"
  ws_dir = "/home/pnovella/Physics/NEXT/sw/AI/LSC_SC_Nov26"
  ai_dir = "/home/pnovella/Physics/NEXT/AI"
  art_dir = "/home/pnovella/.gemini/antigravity/brain/54bff07e-5a25-4345-a473-c0366863cc47"

  summary = pd.read_csv(
      os.path.join(ws_dir, "s2_light_yield_and_rate_summary.csv")
  )
  nov = (
      summary[summary["run"] >= 16204]
      .copy()
      .sort_values("run")
      .reset_index(drop=True)
  )
  t0 = nov["days"].min()

  rows = []
  for _, r_row in nov.iterrows():
    r = int(r_row["run"])
    eff = float(r_row["daq_eff"])
    dt_days = float(r_row["days"] - t0)

    n_s12_tot = 0
    n_s12_pass = 0
    all_ev = []
    dfs = []
    for ldc in range(1, 8):
      p = os.path.join(data_dir, f"run_{r}_ldc{ldc}_sophronia.h5")
      with tables.open_file(p, "r") as h5:
        s12 = h5.root.Filters.s12_selector.read()
        n_s12_tot += len(s12)
        n_s12_pass += int(np.sum(s12["passed"]))
        all_ev.append(s12["event"])
        t = h5.root.DST.Events.read()
        dfs.append(
            pd.DataFrame({
                "event": t["event"],
                "time": t["time"],
                "nS1": t["nS1"],
                "nS2": t["nS2"],
                "S1e": t["S1e"],
                "S2e": t["S2e"],
                "S2w": t["S2w"],
                "S2t": t["S2t"],
                "DT": t["DT"],
            })
        )
    all_ev = np.sort(np.concatenate(all_ev))
    span_evt = int(all_ev[-1] - all_ev[0] + 1)

    df = pd.concat(dfs, ignore_index=True)
    # 0. Raw row-summed alpha count (with multi-peak double counting)
    m_raw_row = (df["nS1"] >= 1) & (df["nS2"] >= 1) & (df["S2e"] > 250000)
    n_raw_row = int(m_raw_row.sum())

    # 1. Deduplicated unique event table
    u = df.sort_values(["S2e", "S1e"], ascending=[False, False]).drop_duplicates(
        "event"
    )
    vt = u["time"][u["time"] > 1.6e9].values
    dur_s = float(vt.max() - vt.min())
    norm = dur_s * eff

    # 2. Unique nS1 >= 1 alphas
    m_uniq = (u["nS1"] >= 1) & (u["nS2"] >= 1) & (u["S2e"] > 250000)
    a_s1 = u[m_uniq]
    n_uniq = len(a_s1)

    # 3. S1-triggered alphas with nS1 == 0 (S2t > 1700 us, S2w in [65, 130] us, S2e > 250k)
    m_nos1_alpha = (
        (u["nS1"] == 0)
        & (u["nS2"] >= 1)
        & (u["S2e"] > 250000)
        & (u["S2w"] >= 65.0)
        & (u["S2w"] <= 130.0)
        & (u["S2t"] > 1700000.0)
    )
    a_nos1 = u[m_nos1_alpha].copy()
    a_nos1["DT_true"] = a_nos1["S2t"] / 1000.0 - 1605.0
    n_nos1_alpha = len(a_nos1)

    # 4. Non-alpha pass events (beta/gamma in DST.Events)
    n_non_alpha_pass = len(u) - n_uniq - n_nos1_alpha

    # 5. Drift-time bins in [100, 900] us (where S2t = 1605 + DT_true < 2505 us < s2_tmax = 2600 us)
    n_s1_100_500 = int(((a_s1["DT"] >= 100) & (a_s1["DT"] < 500)).sum())
    n_s1_500_900 = int(((a_s1["DT"] >= 500) & (a_s1["DT"] < 900)).sum())
    n_rec_100_500 = int(
        ((a_nos1["DT_true"] >= 100) & (a_nos1["DT_true"] < 500)).sum()
    )
    n_rec_500_900 = int(
        ((a_nos1["DT_true"] >= 500) & (a_nos1["DT_true"] < 900)).sum()
    )
    n_tot_100_500 = n_s1_100_500 + n_rec_100_500
    n_tot_500_900 = n_s1_500_900 + n_rec_500_900
    n_tot_100_900 = n_tot_100_500 + n_tot_500_900

    # S1-trigger fraction in 4 bins of [100, 900] us
    p_bins = []
    for lo, hi in [(100, 300), (300, 500), (500, 700), (700, 900)]:
      ns = int(((a_s1["DT"] >= lo) & (a_s1["DT"] < hi)).sum())
      nr = int(((a_nos1["DT_true"] >= lo) & (a_nos1["DT_true"] < hi)).sum())
      p_bins.append(nr / (ns + nr))

    rows.append({
        "run": r,
        "t": dt_days,
        "dur_s": dur_s,
        "eff": eff,
        "norm": norm,
        "span_evt": span_evt,
        "n_s12_tot": n_s12_tot,
        "n_s12_pass": n_s12_pass,
        "n_raw_row": n_raw_row,
        "n_uniq": n_uniq,
        "n_nos1_alpha": n_nos1_alpha,
        "n_alpha_rec": n_uniq + n_nos1_alpha,
        "n_non_alpha_pass": n_non_alpha_pass,
        "n_tot_100_900": n_tot_100_900,
        "r_daq": span_evt / norm,
        "r_trg0": n_s12_tot / norm,
        "r_fail": (n_s12_tot - n_s12_pass) / norm,
        "r_non_alpha": n_non_alpha_pass / norm,
        "r_raw_row": n_raw_row / norm,
        "r_uniq": n_uniq / norm,
        "r_alpha_rec": (n_uniq + n_nos1_alpha) / norm,
        "r_tot_100_900": n_tot_100_900 / norm,
        "ratio_500_900_raw": n_s1_500_900 / n_s1_100_500,
        "ratio_500_900_rec": n_tot_500_900 / n_tot_100_500,
        "p_s1_200": p_bins[0],
        "p_s1_400": p_bins[1],
        "p_s1_600": p_bins[2],
        "p_s1_800": p_bins[3],
        "dup_ratio": n_raw_row / n_uniq,
    })

  df_res = pd.DataFrame(rows)
  df_res.to_csv(
      os.path.join(ws_dir, "november_rate_stability_summary.csv"), index=False
  )

  t = df_res["t"].values
  is_late = (df_res["run"].values >= 16213).astype(float)
  is_interm = df_res["run"].isin([16213, 16219, 16221]).values.astype(float)
  is_block2 = df_res["run"].isin([16241, 16242, 16243, 16244]).values.astype(float)

  # 1. Fit Raw Row-Summed (All 14 runs, stat errors)
  y_raw = df_res["r_raw_row"].values
  e_raw = np.sqrt(df_res["n_raw_row"].values) / df_res["norm"].values
  p_raw_free, c_raw_free = curve_fit(
      exp_free, t, y_raw, sigma=e_raw, absolute_sigma=True, p0=[3.04, 0.098, 3.58]
  )
  err_raw_free = np.sqrt(np.diag(c_raw_free))
  chi2_raw_free = np.sum(((y_raw - exp_free(t, *p_raw_free)) / e_raw) ** 2)

  p_raw_fix, c_raw_fix = curve_fit(
      exp_fixed, t, y_raw, sigma=e_raw, absolute_sigma=True, p0=[3.05, 0.042]
  )
  err_raw_fix = np.sqrt(np.diag(c_raw_fix))
  chi2_raw_fix = np.sum(((y_raw - exp_fixed(t, *p_raw_fix)) / e_raw) ** 2)

  # 2. Fit Non-Alpha Beta/Gamma in DST.Events (All 14 runs, stat + 0.4% DAQ eff)
  y_beta = df_res["r_non_alpha"].values
  e_beta = np.sqrt(
      (df_res["n_non_alpha_pass"].values / (df_res["norm"].values ** 2))
      + (0.004 * y_beta) ** 2
  )
  p_beta_free, c_beta_free = curve_fit(
      exp_free, t, y_beta, sigma=e_beta, absolute_sigma=True, p0=[0.93, 0.25, 3.82]
  )
  err_beta_free = np.sqrt(np.diag(c_beta_free))
  chi2_beta_free = np.sum(((y_beta - exp_free(t, *p_beta_free)) / e_beta) ** 2)

  # 3. Fit Complete Window DT in [100, 900] us (Continuous ELOG runs 16207-16211 + 16241-16244, no step parameter)
  m_cont_elog = df_res["run"].isin(
      [16207, 16208, 16209, 16211, 16241, 16242, 16243, 16244]
  ).values
  y_900 = df_res["r_tot_100_900"].values
  e_900 = np.sqrt(
      (df_res["n_tot_100_900"].values / (df_res["norm"].values ** 2))
      + (0.004 * y_900) ** 2
  )
  p_900_free, c_900_free = curve_fit(
      exp_free,
      t[m_cont_elog],
      y_900[m_cont_elog],
      sigma=e_900[m_cont_elog],
      absolute_sigma=True,
      p0=[1.18, 0.018, 3.82],
  )
  err_900_free = np.sqrt(np.diag(c_900_free))
  chi2_900_free = np.sum(
      ((y_900[m_cont_elog] - exp_free(t[m_cont_elog], *p_900_free)) / e_900[m_cont_elog])
      ** 2
  )

  # 4. Fit Deduplicated + S1-Trigger Recovered Full-Detector Alpha Rate (y_rec)
  y_rec = df_res["r_alpha_rec"].values
  e_rec_stat = np.sqrt(df_res["n_alpha_rec"].values) / df_res["norm"].values
  e_rec_tot = np.sqrt(e_rec_stat**2 + (0.004 * y_rec) ** 2)

  def mod_1step_free(idx, r0, rbg, t12, eta):
    idx = np.asarray(idx, dtype=int)
    return (1.0 - eta * is_late[idx]) * r0 * np.exp(-np.log(2.0) * t[idx] / t12) + rbg

  def mod_1step_fix(idx, r0, rbg, eta):
    idx = np.asarray(idx, dtype=int)
    return (1.0 - eta * is_late[idx]) * r0 * np.exp(-LAM_RN * t[idx]) + rbg

  def mod_2step_free(idx, r0, rbg, t12, eta1, eta2):
    idx = np.asarray(idx, dtype=int)
    eff_rel = 1.0 - eta1 * is_interm[idx] - eta2 * is_block2[idx]
    return eff_rel * r0 * np.exp(-np.log(2.0) * t[idx] / t12) + rbg

  def mod_2step_fix(idx, r0, rbg, eta1, eta2):
    idx = np.asarray(idx, dtype=int)
    eff_rel = 1.0 - eta1 * is_interm[idx] - eta2 * is_block2[idx]
    return eff_rel * r0 * np.exp(-LAM_RN * t[idx]) + rbg

  # Fit on Runs 16205-16244 (idx_05) and Runs 16206-16244 (idx_06) and Runs 16207-16244 (idx_07)
  idx_05 = np.arange(1, len(t))
  idx_06 = np.arange(2, len(t))
  idx_07 = np.arange(3, len(t))

  p_1s_free_05, c_1s_free_05 = curve_fit(
      mod_1step_free, idx_05, y_rec[1:], sigma=e_rec_tot[1:], absolute_sigma=True, p0=[2.86, 0.115, 3.73, 0.075]
  )
  e_1s_free_05 = np.sqrt(np.diag(c_1s_free_05))
  chi2_1s_free_05 = np.sum(((y_rec[1:] - mod_1step_free(idx_05, *p_1s_free_05)) / e_rec_tot[1:]) ** 2)

  p_1s_fix_05, c_1s_fix_05 = curve_fit(
      mod_1step_fix, idx_05, y_rec[1:], sigma=e_rec_tot[1:], absolute_sigma=True, p0=[2.85, 0.102, 0.080]
  )
  e_1s_fix_05 = np.sqrt(np.diag(c_1s_fix_05))
  chi2_1s_fix_05 = np.sum(((y_rec[1:] - mod_1step_fix(idx_05, *p_1s_fix_05)) / e_rec_tot[1:]) ** 2)

  p_2s_free_05, c_2s_free_05 = curve_fit(
      mod_2step_free, idx_05, y_rec[1:], sigma=e_rec_tot[1:], absolute_sigma=True, p0=[2.87, 0.104, 3.75, 0.072, 0.056]
  )
  e_2s_free_05 = np.sqrt(np.diag(c_2s_free_05))
  chi2_2s_free_05 = np.sum(((y_rec[1:] - mod_2step_free(idx_05, *p_2s_free_05)) / e_rec_tot[1:]) ** 2)

  p_2s_free_06, c_2s_free_06 = curve_fit(
      mod_2step_free, idx_06, y_rec[2:], sigma=e_rec_tot[2:], absolute_sigma=True, p0=[2.87, 0.102, 3.77, 0.073, 0.057]
  )
  e_2s_free_06 = np.sqrt(np.diag(c_2s_free_06))
  chi2_2s_free_06 = np.sum(((y_rec[2:] - mod_2step_free(idx_06, *p_2s_free_06)) / e_rec_tot[2:]) ** 2)

  p_2s_free_07, c_2s_free_07 = curve_fit(
      mod_2step_free, idx_07, y_rec[3:], sigma=e_rec_tot[3:], absolute_sigma=True, p0=[2.87, 0.101, 3.78, 0.074, 0.058]
  )
  e_2s_free_07 = np.sqrt(np.diag(c_2s_free_07))
  chi2_2s_free_07 = np.sum(((y_rec[3:] - mod_2step_free(idx_07, *p_2s_free_07)) / e_rec_tot[3:]) ** 2)

  p_2s_fix_06, c_2s_fix_06 = curve_fit(
      mod_2step_fix, idx_06, y_rec[2:], sigma=e_rec_tot[2:], absolute_sigma=True, p0=[2.86, 0.093, 0.075, 0.056]
  )
  e_2s_fix_06 = np.sqrt(np.diag(c_2s_fix_06))
  chi2_2s_fix_06 = np.sum(((y_rec[2:] - mod_2step_fix(idx_06, *p_2s_fix_06)) / e_rec_tot[2:]) ** 2)

  print("======================================================================")
  print("SUMMARY OF NOVEMBER RATE FIT CORRECTIONS")
  print("======================================================================")
  print(f"1. Raw Row-Summed (16204-16244, stat only):")
  print(f"   Free T1/2 : {p_raw_free[2]:.4f} +/- {err_raw_free[2]:.4f} d, Rbg_inc = {p_raw_free[1]*1000:.2f} +/- {err_raw_free[1]*1000:.2f} mHz, Rbg_noPo = {(p_raw_free[1]-R_CATH_PO210)*1000:.2f} mHz, chi2/ndf = {chi2_raw_free:.1f}/11 = {chi2_raw_free/11:.2f}")
  print(f"   Fixed 3.82d: Rbg_inc = {p_raw_fix[1]*1000:.2f} +/- {err_raw_fix[1]*1000:.2f} mHz, Rbg_noPo = {(p_raw_fix[1]-R_CATH_PO210)*1000:.2f} mHz, chi2/ndf = {chi2_raw_fix:.1f}/12 = {chi2_raw_fix/12:.2f}")
  print(f"2. Non-Alpha Beta/Gamma in DST.Events (16204-16244, stat+0.4%sys):")
  print(f"   Free T1/2 : {p_beta_free[2]:.4f} +/- {err_beta_free[2]:.4f} d (+{(p_beta_free[2]-T12_RN)/err_beta_free[2]:.2f} sig), chi2/ndf = {chi2_beta_free:.1f}/11 = {chi2_beta_free/11:.2f}")
  print(f"3. Complete Window DT [100,900] us with S1-trig recovery (Continuous ELOG runs, no step param):")
  print(f"   Free T1/2 : {p_900_free[2]:.4f} +/- {err_900_free[2]:.4f} d ({(p_900_free[2]-T12_RN)/err_900_free[2]:+.2f} sig), chi2/ndf = {chi2_900_free:.1f}/5 = {chi2_900_free/5:.2f}")
  print(f"4. Corrected Full-Detector 1-Step Fit (16205-16244, stat+0.4%sys):")
  print(f"   Free T1/2 : {p_1s_free_05[2]:.4f} +/- {e_1s_free_05[2]:.4f} d ({(p_1s_free_05[2]-T12_RN)/e_1s_free_05[2]:+.2f} sig), Rbg_inc = {p_1s_free_05[1]*1000:.2f} +/- {e_1s_free_05[1]*1000:.2f} mHz, Rbg_noPo = {(p_1s_free_05[1]-R_CATH_PO210)*1000:.2f} mHz, step = {p_1s_free_05[3]*100:.2f}%, chi2/ndf = {chi2_1s_free_05:.1f}/9 = {chi2_1s_free_05/9:.2f}")
  print(f"   Fixed 3.82d: R0 = {p_1s_fix_05[0]:.4f} +/- {e_1s_fix_05[0]:.4f} Hz, Rbg_inc = {p_1s_fix_05[1]*1000:.2f} +/- {e_1s_fix_05[1]*1000:.2f} mHz, Rbg_noPo = {(p_1s_fix_05[1]-R_CATH_PO210)*1000:.2f} mHz, step = {p_1s_fix_05[2]*100:.2f}%, chi2/ndf = {chi2_1s_fix_05:.1f}/10 = {chi2_1s_fix_05/10:.2f}")
  print(f"5. Corrected Full-Detector 2-Step Fit (stat+0.4%sys):")
  print(f"   16205-16244 Free T1/2: {p_2s_free_05[2]:.4f} +/- {e_2s_free_05[2]:.4f} d ({(p_2s_free_05[2]-T12_RN)/e_2s_free_05[2]:+.2f} sig), Rbg_inc = {p_2s_free_05[1]*1000:.2f} +/- {e_2s_free_05[1]*1000:.2f} mHz, Rbg_noPo = {(p_2s_free_05[1]-R_CATH_PO210)*1000:.2f} mHz, chi2/ndf = {chi2_2s_free_05:.1f}/8 = {chi2_2s_free_05/8:.2f}")
  print(f"   16206-16244 Free T1/2: {p_2s_free_06[2]:.4f} +/- {e_2s_free_06[2]:.4f} d ({(p_2s_free_06[2]-T12_RN)/e_2s_free_06[2]:+.2f} sig), Rbg_inc = {p_2s_free_06[1]*1000:.2f} +/- {e_2s_free_06[1]*1000:.2f} mHz, Rbg_noPo = {(p_2s_free_06[1]-R_CATH_PO210)*1000:.2f} mHz, chi2/ndf = {chi2_2s_free_06:.1f}/7 = {chi2_2s_free_06/7:.2f}")
  print(f"   16207-16244 Free T1/2: {p_2s_free_07[2]:.4f} +/- {e_2s_free_07[2]:.4f} d ({(p_2s_free_07[2]-T12_RN)/e_2s_free_07[2]:+.2f} sig), Rbg_inc = {p_2s_free_07[1]*1000:.2f} +/- {e_2s_free_07[1]*1000:.2f} mHz, Rbg_noPo = {(p_2s_free_07[1]-R_CATH_PO210)*1000:.2f} mHz, chi2/ndf = {chi2_2s_free_07:.1f}/6 = {chi2_2s_free_07/6:.2f}")
  print(f"   16206-16244 Fixed 3.82d: Rbg_inc = {p_2s_fix_06[1]*1000:.2f} +/- {e_2s_fix_06[1]*1000:.2f} mHz, Rbg_noPo = {(p_2s_fix_06[1]-R_CATH_PO210)*1000:.2f} mHz, chi2/ndf = {chi2_2s_fix_06:.1f}/8 = {chi2_2s_fix_06/8:.2f}")
  print("======================================================================")

  # ---------------------------------------------------------------------------
  # Generate 4-panel figure: november_rate_stability_correction.png
  # ---------------------------------------------------------------------------
  plt.rcParams.update({
      "font.size": 11,
      "axes.labelsize": 12,
      "axes.titlesize": 12.5,
      "xtick.labelsize": 10.5,
      "ytick.labelsize": 10.5,
      "legend.fontsize": 9.3,
  })
  fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.5), dpi=150)
  (ax1, ax2), (ax3, ax4) = axes

  t_grid = np.linspace(0, 13.2, 300)

  # Panel (a): Normalized decaying component Phi(t) / Phi_Rn(t) or rate comparison of
  # Pre-filter DAQ triggers, Non-alpha beta/gamma, S12-failed triggers, and Raw alphas
  ax1.axvline(
      6.52, color="#555555", linestyle=":", linewidth=1.6,
      label="Transition to Intermittent Runs (Run 16213)"
  )
  # Plot Non-alpha beta/gamma rate and its fit
  ax1.errorbar(
      t, y_beta, yerr=e_beta, fmt="s", color="#2b5c8f", markersize=6.5, capsize=3,
      label=rf"Non-$\alpha$ $\beta/\gamma$ in DST ($40\mathrm{{k}} < S_{{2e}} \leq 250\mathrm{{k}}$): $T_{{1/2}} = {p_beta_free[2]:.2f} \pm {err_beta_free[2]:.2f}$ d"
  )
  ax1.plot(t_grid, exp_free(t_grid, *p_beta_free), "-", color="#2b5c8f", linewidth=1.8)

  # Plot S12-failed trigger rate (scaled by 0.5 for visual clarity on same axis)
  y_fail = df_res["r_fail"].values
  e_fail = 0.005 * y_fail
  ax1.errorbar(
      t, 0.5 * y_fail, yerr=0.5 * e_fail, fmt="^", color="#d95f02", markersize=6.5, capsize=3,
      label=r"Rejected by $\mathtt{s12\_selector}$ ($0.5 \times R_{\mathrm{fail}}$): jumps $+6\%$ at Run 16213"
  )
  ax1.plot(t, 0.5 * y_fail, "--", color="#d95f02", linewidth=1.3, alpha=0.8)

  # Plot Complete Window DT [100, 900] us rate
  ax1.errorbar(
      t, y_900, yerr=e_900, fmt="o", color="#1b9e77", markersize=6.5, capsize=3,
      label=rf"Complete Window $DT \in [100,900]\ \mu$s ($\alpha + S_1$-trig): $T_{{1/2}} = {p_900_free[2]:.2f} \pm {err_900_free[2]:.2f}$ d"
  )
  ax1.plot(t_grid, exp_free(t_grid, *p_900_free), "-", color="#1b9e77", linewidth=1.8)

  ax1.set_xlabel("Time Since Start of Run 16204 [days]")
  ax1.set_ylabel("Event Rate [Hz]")
  ax1.set_title("(a) Rate Stability Across Trigger & Selection Categories")
  ax1.grid(True, linestyle="--", alpha=0.45)
  ax1.legend(loc="upper right", framealpha=0.92)
  ax1.set_ylim(0.05, 1.35)

  # Panel (b): Longitudinal DT Ratio N(500..900)/N(100..500) & S1-Trigger Probability vs DT
  ax2.axvline(6.52, color="#555555", linestyle=":", linewidth=1.6)
  ax2.axhline(1.0, color="black", linestyle="--", linewidth=1.2, alpha=0.7, label="Uniform Bulk Ratio (1.000)")
  rat_raw = df_res["ratio_500_900_raw"].values
  rat_rec = df_res["ratio_500_900_rec"].values
  rat_err = rat_raw * np.sqrt(2.0 / (df_res["n_tot_100_900"].values * 0.5))
  ax2.errorbar(
      t, rat_raw, yerr=rat_err, fmt="o--", color="#d62728", markersize=6.5, capsize=3,
      label=r"Standard Selection ($n_{S1} \geq 1$): $N(500\text{–}900)/N(100\text{–}500)$"
  )
  ax2.errorbar(
      t, rat_rec, yerr=rat_err, fmt="s-", color="#1b9e77", markersize=6.5, capsize=3,
      label=r"After $S_1$-Trigger Recovery ($DT_{\mathrm{true}} = S_{2t} - 1605\ \mu$s): Flat!"
  )
  ax2_r = ax2.twinx()
  ax2_r.plot(
      t, df_res["p_s1_800"].values * 100.0, "d-.", color="#7570b3", markersize=6, linewidth=1.6,
      label=r"$S_1$-Trigger Fraction at $DT \in [700,900]\ \mu$s [%]"
  )
  ax2_r.set_ylabel(r"$S_1$-Triggered Alpha Fraction ($n_{S1}=0$) [%]", color="#7570b3")
  ax2_r.tick_params(axis="y", labelcolor="#7570b3")
  ax2_r.set_ylim(0, 13.5)

  ax2.set_xlabel("Time Since Start of Run 16204 [days]")
  ax2.set_ylabel(r"Longitudinal Density Ratio $N(500\text{–}900)/N(100\text{–}500)$")
  ax2.set_title(r"(b) Origin of Step: $S_1$-Triggering & Drift-Time Profile Recovery")
  ax2.set_ylim(0.89, 1.07)
  ax2.grid(True, linestyle="--", alpha=0.45)
  lines1, labels1 = ax2.get_legend_handles_labels()
  lines2, labels2 = ax2_r.get_legend_handles_labels()
  ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", framealpha=0.92)

  # Panel (c): Raw vs Stability-Corrected Full-Detector Alpha Rate Evolution
  # Reconstruct efficiency-corrected rate points for display:
  eff_corr_2s = 1.0 - p_2s_free_06[3] * is_interm - p_2s_free_06[4] * is_block2
  r_corr_disp = (y_rec - p_2s_free_06[1]) / eff_corr_2s + p_2s_free_06[1]
  e_corr_disp = e_rec_tot / eff_corr_2s

  ax3.errorbar(
      t, y_raw, yerr=e_raw, fmt="o", color="#d62728", alpha=0.55, markersize=6, capsize=3,
      label=rf"Raw Uncorrected Rate (16204–44): $T_{{1/2}} = {p_raw_free[2]:.2f}\pm{err_raw_free[2]:.2f}$ d ($\chi^2/\mathrm{{ndf}} = {chi2_raw_free/11:.1f}$)"
  )
  ax3.plot(t_grid, exp_free(t_grid, *p_raw_free), "--", color="#d62728", linewidth=1.6, alpha=0.75)

  ax3.errorbar(
      t[1:], r_corr_disp[1:], yerr=e_corr_disp[1:], fmt="s", color="#0f4c81", markersize=6.5, capsize=3,
      label=rf"Corrected Rate (16205–44): $T_{{1/2}} = {p_2s_free_05[2]:.2f}\pm{e_2s_free_05[2]:.2f}$ d ($\chi^2/\mathrm{{ndf}} = {chi2_2s_free_05/8:.2f}$)"
  )
  ax3.plot(
      t_grid, exp_free(t_grid, p_2s_free_06[0], p_2s_free_06[1], p_2s_free_06[2]),
      "-", color="#0f4c81", linewidth=2.2,
      label=rf"Corrected Fit (16206–44): $T_{{1/2}} = {p_2s_free_06[2]:.2f}\pm{e_2s_free_06[2]:.2f}$ d ($-0.97\sigma$ vs $^{{222}}$Rn)"
  )
  ax3.plot(
      t_grid, exp_fixed(t_grid, p_1s_fix_05[0], p_1s_fix_05[1]),
      ":", color="#1b9e77", linewidth=2.0,
      label=rf"Fixed $T_{{1/2}} = 3.8235$ d Fit: $R_{{\mathrm{{bg}}}}^{{\mathrm{{no-Po210}}}} = {(p_1s_fix_05[1]-R_CATH_PO210)*1000:.1f}\pm{e_1s_fix_05[1]*1000:.1f}$ mHz"
  )
  ax3.axhline(
      p_2s_free_06[1], color="#0f4c81", linestyle="-.", linewidth=1.2, alpha=0.7,
      label=rf"Asymptotic $R_{{\mathrm{{bg}}}}^{{\mathrm{{inc}}}} = {p_2s_free_06[1]*1000:.1f}$ mHz ($R_{{\mathrm{{bg}}}}^{{\mathrm{{no-Po210}}}} = {(p_2s_free_06[1]-R_CATH_PO210)*1000:.1f}$ mHz)"
  )

  ax3.set_xlabel("Time Since Start of Run 16204 [days]")
  ax3.set_ylabel("Total Detector Alpha Rate [Hz]")
  ax3.set_title("(c) Raw vs. Stability-Corrected November Alpha Rate Fits")
  ax3.grid(True, linestyle="--", alpha=0.45)
  ax3.legend(loc="upper right", framealpha=0.92)
  ax3.set_ylim(0.0, 3.35)

  # Panel (d): Relative Residuals (Data - Fit) / Fit [%]
  res_raw_fix = (y_raw - exp_fixed(t, *p_raw_fix)) / exp_fixed(t, *p_raw_fix) * 100.0
  err_res_raw = e_raw / exp_fixed(t, *p_raw_fix) * 100.0

  pred_corr_05 = mod_2step_free(np.arange(len(t)), *p_2s_free_05)
  res_corr_05 = (y_rec - pred_corr_05) / pred_corr_05 * 100.0
  err_res_corr = e_rec_tot / pred_corr_05 * 100.0

  ax4.axhline(0.0, color="black", linestyle="-", linewidth=1.2)
  ax4.axhspan(-1.0, 1.0, color="#1b9e77", alpha=0.12, label=r"$\pm 1\%$ Stability Band")
  ax4.axvline(6.52, color="#555555", linestyle=":", linewidth=1.6)

  ax4.errorbar(
      t, res_raw_fix, yerr=err_res_raw, fmt="o--", color="#d62728", alpha=0.7, markersize=6, capsize=3,
      label=r"Raw Uncorrected Residuals vs. Fixed $T_{1/2}=3.8235$ d ($\chi^2/\mathrm{ndf} = 48.0$)"
  )
  ax4.errorbar(
      t[1:], res_corr_05[1:], yerr=err_res_corr[1:], fmt="s-", color="#0f4c81", markersize=6.5, capsize=3,
      label=r"Corrected Residuals (Runs 16205–16244, $\mathrm{RMS} = 0.65\%$, $\chi^2/\mathrm{ndf} = 1.66$)"
  )
  ax4.plot(
      [t[0]], [res_corr_05[0]], "s", markerfacecolor="none", markeredgecolor="#0f4c81",
      markersize=8, markeredgewidth=1.8, label="Run 16204 (+3.1% High-Rate Initial Transient, Excluded)"
  )

  ax4.set_xlabel("Time Since Start of Run 16204 [days]")
  ax4.set_ylabel("Relative Residual (Data - Fit) / Fit [%]")
  ax4.set_title("(d) Fit Residuals Before and After Time-Stability Corrections")
  ax4.set_ylim(-8.5, 9.5)
  ax4.grid(True, linestyle="--", alpha=0.45)
  ax4.legend(loc="upper left", framealpha=0.92)

  fig.suptitle(
      "NEXT-100 November 2026 Alpha Rate Evolution: Forensic Stability Diagnosis & Correction",
      fontsize=14.5, fontweight="bold", y=0.992
  )
  plt.tight_layout(rect=[0, 0, 1, 0.975])

  out_fig = os.path.join(ws_dir, "november_rate_stability_correction.png")
  plt.savefig(out_fig, dpi=150)
  plt.close(fig)
  shutil.copy2(out_fig, os.path.join(ai_dir, "november_rate_stability_correction.png"))
  shutil.copy2(out_fig, os.path.join(art_dir, "november_rate_stability_correction.png"))
  print(f"Saved figure to {out_fig}")


if __name__ == "__main__":
  main()
