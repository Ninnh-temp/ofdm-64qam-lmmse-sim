"""
Mô-đun xuất dữ liệu CSV và vẽ bộ biểu đồ khoa học tối giản, rõ nét (300 DPI)
cho hệ thống SISO 64-QAM CP-OFDM trên kênh Rayleigh đa đường.

Danh sách hình ảnh đầu ra:
1. fig1_waveform_pipeline_atlas.png: Chuỗi 10 chặng biến đổi tín hiệu & dạng sóng đầu-cuối.
2. fig2_constellation_evolution.png: Diễn biến chòm sao 64-QAM qua các công đoạn xử lý.
3. fig3_subsystem_interactions.png: 4 khảo sát tương tác hệ thống (CP, PSD, PAPR, Kênh/CSI).
4. BER_vs_SNR.png, SER_vs_SNR.png, MSE_vs_SNR.png, fig4_monte_carlo_summary.png & các tệp CSV.
"""

import csv
from pathlib import Path
from typing import Dict
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from channel.awgn import add_awgn
from channel.rayleigh import apply_multipath_channel, generate_rayleigh_channel, get_pdp
from config import SimulationConfig
from evaluation.metrics import (
    compute_ber,
    compute_mse,
    compute_papr_db,
    compute_psd_welch,
    compute_ser,
)
from pipeline.simulator import SweepResults, SystemTrace, capture_system_trace
from receiver.equalizers import equalize_all
from receiver.ofdm_receiver import ofdm_demodulate
from transmitter.generate_bits import generate_bits
from transmitter.ofdm_transmitter import ofdm_modulate
from transmitter.qam64 import (
    BITS_PER_SYMBOL,
    PAM8_LEVELS_NORM,
    SLICING_THRESHOLDS,
    demodulate_64qam,
    get_ideal_constellation,
    modulate_64qam,
)

NAVY = "#0F294A"
TEAL = "#0891B2"
CORAL = "#E11D48"
AMBER = "#D97706"
EMERALD = "#059669"
PURPLE = "#7C3AED"
SLATE = "#475569"


def _apply_style() -> None:
    """Thiết lập kiểu chữ, lưới và viền tối giản, thoáng mắt."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "text.color": NAVY,
            "axes.labelcolor": "#334155",
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "font.size": 10.0,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "legend.fontsize": 8.6,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
        }
    )


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _add_ebn0_top_axis(ax: plt.Axes) -> plt.Axes:
    """Thêm trục hoành phụ Eb/N0 (dB) gọn gàng ở cạnh trên."""
    eb_offset = 10.0 * np.log10(BITS_PER_SYMBOL)
    secax = ax.secondary_xaxis("top", functions=(lambda x: x - eb_offset, lambda x: x + eb_offset))
    secax.set_xlabel(r"$E_b / N_0$ (dB)", fontsize=9.2, color=SLATE)
    secax.tick_params(colors=SLATE, labelsize=8.5)
    return secax


def export_csv_results(sweep: SweepResults, results_dir: Path) -> None:
    """Xuất các tệp dữ liệu simulation_metrics.csv, ber_results.csv và ser_results.csv."""
    results_dir.mkdir(parents=True, exist_ok=True)

    with (results_dir / "simulation_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "SNR_EsN0_dB",
                "EbN0_dB",
                "Frames",
                "Total_Bits",
                "BER_NoEq",
                "BER_ZF",
                "BER_LMMSE_Biased",
                "BER_LMMSE_Unbiased",
                "BER_AWGN_Sim",
                "BER_Rayleigh_Theory",
                "BER_AWGN_Theory",
                "SER_NoEq",
                "SER_ZF",
                "SER_LMMSE_Biased",
                "SER_LMMSE_Unbiased",
                "SER_AWGN_Sim",
                "SER_Rayleigh_Theory",
                "SER_AWGN_Theory",
                "MSE_ZF_Sim",
                "MSE_LMMSE_Biased_Sim",
                "MSE_LMMSE_Theory",
            ]
        )
        for p in sweep.points:
            writer.writerow(
                [
                    f"{p.snr_db:.1f}",
                    f"{p.eb_n0_db:.2f}",
                    p.total_frames,
                    p.total_bits,
                    f"{p.ber['no_eq']:.6e}",
                    f"{p.ber['zf']:.6e}",
                    f"{p.ber['lmmse_biased']:.6e}",
                    f"{p.ber['lmmse_unbiased']:.6e}",
                    f"{p.awgn_ber_sim:.6e}",
                    f"{p.theory_ber_rayleigh:.6e}",
                    f"{p.theory_ber_awgn:.6e}",
                    f"{p.ser['no_eq']:.6e}",
                    f"{p.ser['zf']:.6e}",
                    f"{p.ser['lmmse_biased']:.6e}",
                    f"{p.ser['lmmse_unbiased']:.6e}",
                    f"{p.awgn_ser_sim:.6e}",
                    f"{p.theory_ser_rayleigh:.6e}",
                    f"{p.theory_ser_awgn:.6e}",
                    f"{p.mse['zf']:.6e}",
                    f"{p.mse['lmmse_biased']:.6e}",
                    f"{p.theory_mse_lmmse:.6e}",
                ]
            )

    with (results_dir / "ber_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["SNR_dB", "BER_NoEq", "BER_ZF", "BER_LMMSE_Biased", "BER_LMMSE_Unbiased", "BER_Rayleigh_Theory", "BER_AWGN_Theory"]
        )
        for p in sweep.points:
            writer.writerow(
                [
                    f"{p.snr_db:.1f}",
                    f"{p.ber['no_eq']:.6e}",
                    f"{p.ber['zf']:.6e}",
                    f"{p.ber['lmmse_biased']:.6e}",
                    f"{p.ber['lmmse_unbiased']:.6e}",
                    f"{p.theory_ber_rayleigh:.6e}",
                    f"{p.theory_ber_awgn:.6e}",
                ]
            )

    with (results_dir / "ser_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["SNR_dB", "SER_NoEq", "SER_ZF", "SER_LMMSE_Biased", "SER_LMMSE_Unbiased", "SER_Rayleigh_Theory", "SER_AWGN_Theory"]
        )
        for p in sweep.points:
            writer.writerow(
                [
                    f"{p.snr_db:.1f}",
                    f"{p.ser['no_eq']:.6e}",
                    f"{p.ser['zf']:.6e}",
                    f"{p.ser['lmmse_biased']:.6e}",
                    f"{p.ser['lmmse_unbiased']:.6e}",
                    f"{p.theory_ser_rayleigh:.6e}",
                    f"{p.theory_ser_awgn:.6e}",
                ]
            )


def plot_waveform_pipeline_atlas(trace: SystemTrace, results_dir: Path) -> Path:
    """Vẽ Hình 1: Chuỗi 10 chặng biến đổi dạng sóng & phổ tín hiệu qua hệ thống 64-QAM CP-OFDM."""
    _apply_style()
    sym_idx = 1 if trace.num_symbols > 1 else 0
    N = trace.n_fft
    N_cp = trace.n_cp
    L = trace.h_taps.size

    fig, axes = plt.subplots(5, 2, figsize=(16.0, 20.0), dpi=240)
    fig.suptitle(
        f"Chuỗi Biến Đổi Tín Hiệu SISO 64-QAM CP-OFDM (N={N}, N_CP={N_cp}, L={L}, SNR={trace.snr_db:.0f} dB)",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=0.99,
    )

    # 1. Chuỗi bit đầu vào
    ax = axes[0, 0]
    bits_show = trace.bits_tx[sym_idx, :48]
    bit_idx = np.arange(48)
    for g in range(0, 48, 6):
        if (g // 6) % 2 == 0:
            ax.axvspan(g - 0.5, g + 5.5, color="#F1F5F9", zorder=0)
        word = "".join(str(b) for b in bits_show[g : g + 6])
        ax.text(g + 2.5, 1.12, word, ha="center", va="bottom", fontsize=7.6, color=NAVY, fontweight="bold")
    ax.step(bit_idx, bits_show, where="mid", color=NAVY, lw=1.9)
    ax.scatter(bit_idx, bits_show, color=TEAL, s=20, zorder=4)
    ax.set_ylim(-0.18, 1.42)
    ax.set_xlim(-0.5, 47.5)
    ax.set_yticks([0, 1])
    ax.set_xlabel("Chỉ số bit i (8 nhóm × 6 bit)")
    ax.set_ylabel("Bit")
    ax.set_title("1. Chuỗi Bit Đầu Vào b[i]")
    ax.grid(True, axis="x", alpha=0.45)
    _clean_axes(ax)

    # 2. Ký hiệu 64-QAM miền tần số
    ax = axes[0, 1]
    k_axis = np.arange(N)
    X_sym = trace.X_freq[sym_idx]
    for lvl in PAM8_LEVELS_NORM:
        ax.axhline(lvl, color="#E2E8F0", lw=0.7, ls=":")
    ax.plot(k_axis, X_sym.real, "o-", color=NAVY, lw=1.3, ms=3.4, label="Re{X[k]}")
    ax.plot(k_axis, X_sym.imag, "s--", color=TEAL, lw=1.1, ms=3.0, alpha=0.85, label="Im{X[k]}")
    ax.set_xlim(-1, N)
    ax.set_ylim(-1.32, 1.32)
    ax.set_xlabel("Sóng mang con k")
    ax.set_ylabel("Biên độ (Es = 1)")
    ax.set_title("2. Ký Hiệu 64-QAM X[k]")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.45)
    _clean_axes(ax)

    # 3. Tín hiệu miền thời gian sau IFFT
    ax = axes[1, 0]
    n_axis = np.arange(N)
    x_sym = trace.x_td[sym_idx]
    rms_val = float(np.sqrt(np.mean(np.abs(x_sym) ** 2)))
    papr_val = float(trace.papr_db[sym_idx])
    ax.plot(n_axis, x_sym.real, color=NAVY, lw=1.5, label="Re{x[n]}")
    ax.plot(n_axis, x_sym.imag, color=TEAL, lw=1.15, alpha=0.8, label="Im{x[n]}")
    ax.plot(n_axis, np.abs(x_sym), color=CORAL, lw=1.35, ls="--", label="|x[n]|")
    ax.axhline(rms_val, color=AMBER, lw=1.2, ls=":", label=f"RMS = {rms_val:.3f}")
    ax.set_xlim(0, N - 1)
    ax.set_xlabel("Mẫu thời gian n")
    ax.set_ylabel("Biên độ")
    ax.set_title(f"3. Dạng Sóng Sau IFFT x[n] (PAPR = {papr_val:.2f} dB)")
    ax.legend(loc="upper right", ncol=2, fontsize=8.0)
    ax.grid(True, alpha=0.45)
    _clean_axes(ax)

    # 4. Chèn Cyclic Prefix
    ax = axes[1, 1]
    n_cp_axis = np.arange(N + N_cp)
    x_cp_sym = trace.x_cp[sym_idx]
    ax.axvspan(0, N_cp - 1, color="#DBEAFE", alpha=0.6, label=f"CP (0..{N_cp - 1})")
    ax.axvspan(N, N + N_cp - 1, color="#FEF3C7", alpha=0.6, label=f"Đuôi gốc ({N}..{N + N_cp - 1})")
    ax.plot(n_cp_axis, x_cp_sym.real, color=NAVY, lw=1.65, label="Re{x_cp[n]}")
    ax.axvline(N_cp - 0.5, color=TEAL, ls="--", lw=1.2)
    ax.set_xlim(0, N + N_cp - 1)
    ax.set_xlabel("Mẫu thời gian n")
    ax.set_ylabel("Re{x_cp[n]}")
    ax.set_title("4. Tín Hiệu Phát Sau Chèn Cyclic Prefix x_cp[n]")
    ax.legend(loc="upper right", fontsize=8.0)
    ax.grid(True, alpha=0.45)
    _clean_axes(ax)

    # 5. Đáp ứng xung kênh Rayleigh đa đường
    ax = axes[2, 0]
    tap_idx = np.arange(L)
    h_mag = np.abs(trace.h_taps)
    pdp_std = np.sqrt(trace.pdp)
    markerline, stemlines, _ = ax.stem(tap_idx, h_mag, linefmt=NAVY, markerfmt="o", basefmt="k-")
    plt.setp(stemlines, linewidth=2.0)
    plt.setp(markerline, markersize=6.5, color=NAVY)
    ax.plot(tap_idx, pdp_std, "s--", color=AMBER, lw=1.5, ms=4.8, label="√p_l (PDP)")
    ax.set_xlim(-0.5, max(L - 0.2, 7.5))
    ax.set_ylim(0, max(float(np.max(h_mag)), float(np.max(pdp_std))) * 1.22)
    ax.set_xlabel("Độ trễ tap l")
    ax.set_ylabel("|h[l]|")
    ax.set_title(f"5. Đáp Ứng Xung Kênh Rayleigh h[l] (L = {L}, L-1 = {L - 1} ≤ N_CP)")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.45)
    _clean_axes(ax)

    # 6. Tín hiệu thu miền thời gian & vùng ISI
    ax = axes[2, 1]
    y_noisy_sym = trace.y_noisy_frames[sym_idx]
    y_clean_sym = trace.y_clean_frames[sym_idx]
    y_isi_sym = trace.y_isi_frames[sym_idx]
    ax.axvspan(0, N_cp - 1, color="#FFE4E6", alpha=0.5, label=f"CP cắt bỏ (0..{N_cp - 1})")
    ax.plot(n_cp_axis, np.abs(y_noisy_sym), color=NAVY, lw=1.55, label="|y_cp[n]| (Rayleigh + AWGN)")
    ax.plot(n_cp_axis, np.abs(y_clean_sym), color=TEAL, lw=1.1, ls="--", alpha=0.8, label="|y_clean[n]|")
    ax.fill_between(n_cp_axis, 0, np.abs(y_isi_sym), color=CORAL, alpha=0.75, label="|y_ISI[n]| (từ symbol trước)")
    ax.axvline(N_cp - 0.5, color=CORAL, ls="--", lw=1.3)
    ax.set_xlim(0, N + N_cp - 1)
    ax.set_xlabel("Mẫu thời gian n")
    ax.set_ylabel("Biên độ")
    ax.set_title("6. Dạng Sóng Thu y_cp[n] & Thành Phần ISI Trong CP")
    ax.legend(loc="upper right", fontsize=8.0)
    ax.grid(True, alpha=0.45)
    _clean_axes(ax)

    # 7. Phổ sau FFT vs Đáp ứng tần số kênh
    ax = axes[3, 0]
    H_mag = np.abs(trace.H_freq)
    Y_mag = np.abs(trace.Y_freq[sym_idx])
    deep_fades = np.where(H_mag < 0.35)[0]
    for df_k in deep_fades:
        ax.axvspan(df_k - 0.45, df_k + 0.45, color="#FFE4E6", alpha=0.7, zorder=0)
    ax.plot(k_axis, H_mag, "o-", color=CORAL, lw=1.9, ms=3.4, label="|H[k]|")
    ax.plot(k_axis, Y_mag, "s--", color=NAVY, lw=1.25, ms=2.9, alpha=0.85, label="|Y[k]|")
    ax.axhline(0.35, color=CORAL, ls=":", lw=1.0)
    ax.set_xlim(-1, N)
    ax.set_xlabel("Sóng mang con k")
    ax.set_ylabel("Biên độ")
    ax.set_title("7. Đáp Ứng Tần Số Kênh |H[k]| & Phổ Thu Sau FFT |Y[k]|")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.45)
    _clean_axes(ax)

    # 8. Độ lợi bộ cân bằng ZF vs LMMSE
    ax = axes[3, 1]
    G_zf_mag = np.abs(trace.equalizer_outputs["zf"].gain[0])
    G_lmmse_mag = np.abs(trace.equalizer_outputs["lmmse_biased"].gain[0])
    alpha_k = np.real(trace.equalizer_outputs["lmmse_biased"].alpha[0])
    for df_k in deep_fades:
        ax.axvspan(df_k - 0.45, df_k + 0.45, color="#FFE4E6", alpha=0.65, zorder=0)
    l1 = ax.plot(k_axis, np.minimum(G_zf_mag, 15.0), "^--", color=CORAL, lw=1.5, ms=3.4, label="|G_ZF[k]| (kẹp ≤ 15)")
    l2 = ax.plot(k_axis, G_lmmse_mag, "o-", color=TEAL, lw=1.9, ms=3.4, label="|G_LMMSE[k]|")
    ax.set_xlim(-1, N)
    ax.set_xlabel("Sóng mang con k")
    ax.set_ylabel("|G[k]|", color=NAVY)
    ax_r = ax.twinx()
    l3 = ax_r.plot(k_axis, alpha_k, "d:", color=EMERALD, lw=1.45, ms=2.9, label="α[k]")
    ax_r.set_ylabel(r"$\alpha[k]$", color=EMERALD)
    ax_r.set_ylim(0.0, 1.35)
    ax_r.spines["top"].set_visible(False)
    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=8.0)
    ax.set_title("8. Độ Lợi Cân Bằng |G_ZF[k]| vs |G_LMMSE[k]|")
    ax.grid(True, alpha=0.45)
    ax.spines["top"].set_visible(False)

    # 9. Khôi phục ký hiệu theo sóng mang con
    ax = axes[4, 0]
    x_zf = trace.equalizer_outputs["zf"].x_hat[sym_idx]
    x_lmmse_b = trace.equalizer_outputs["lmmse_biased"].x_hat[sym_idx]
    x_noeq = trace.equalizer_outputs["no_eq"].x_hat[sym_idx]
    ax.plot(k_axis, X_sym.real, "ko-", lw=1.55, ms=3.6, label="Re{X[k]}", zorder=5)
    ax.plot(k_axis, x_noeq.real, ":", color=SLATE, lw=1.15, alpha=0.75, label="Re{Y[k]}")
    ax.plot(k_axis, np.clip(x_zf.real, -2.5, 2.5), "^--", color=CORAL, lw=1.1, ms=3.0, alpha=0.8, label="Re{X̂_ZF[k]}")
    ax.plot(k_axis, x_lmmse_b.real, "s-", color=TEAL, lw=1.5, ms=3.0, alpha=0.9, label="Re{X̂_LMMSE[k]}")
    ax.set_xlim(-1, N)
    ax.set_ylim(-2.5, 2.5)
    ax.set_xlabel("Sóng mang con k")
    ax.set_ylabel("Thành phần I")
    ax.set_title("9. Khôi Phục Ký Hiệu Re{X̂[k]} So Với Tín Hiệu Gốc")
    ax.legend(loc="upper right", ncol=2, fontsize=8.0)
    ax.grid(True, alpha=0.45)
    _clean_axes(ax)

    # 10. Bản đồ lỗi bit theo sóng mang con
    ax = axes[4, 1]
    err_noeq = trace.subcarrier_bit_errors["no_eq"][sym_idx]
    err_lmmse = trace.subcarrier_bit_errors["lmmse_unbiased"][sym_idx]
    ax.bar(k_axis - 0.18, err_noeq, width=0.36, color="#CBD5E1", edgecolor=SLATE, lw=0.5, label=f"No-Eq (BER={trace.ber_summary['no_eq']:.3f})")
    ax.bar(k_axis + 0.18, err_lmmse, width=0.36, color=CORAL, edgecolor=NAVY, lw=0.5, label=f"LMMSE (BER={trace.ber_summary['lmmse_unbiased']:.3f})")
    ax.set_xlim(-1, N)
    ax.set_ylim(0, 6.6)
    ax.set_yticks(range(0, 7))
    ax.set_xlabel("Sóng mang con k")
    ax.set_ylabel("Số bit lỗi / 6 bit")
    ax_h = ax.twinx()
    ax_h.plot(k_axis, H_mag, color=TEAL, lw=1.45, ls="--", alpha=0.85, label="|H[k]|")
    ax_h.set_ylabel("|H[k]|", color=TEAL)
    ax_h.spines["top"].set_visible(False)
    ax.set_title("10. Phân Bố Lỗi Bit Theo Sóng Mang Con")
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax_h.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="upper right", fontsize=8.0)
    ax.grid(True, axis="y", alpha=0.45)
    ax.spines["top"].set_visible(False)

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.972))
    out_path = results_dir / "fig1_waveform_pipeline_atlas.png"
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _draw_64qam_grid(ax: plt.Axes, ideal_pts: np.ndarray, lim: float = 1.65) -> None:
    for th in SLICING_THRESHOLDS:
        ax.axhline(th, color="#CBD5E1", lw=0.65, ls="--", zorder=1)
        ax.axvline(th, color="#CBD5E1", lw=0.65, ls="--", zorder=1)
    ax.scatter(ideal_pts.real, ideal_pts.imag, s=22, color=NAVY, marker="x", lw=1.1, zorder=4)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("I")
    ax.set_ylabel("Q")
    _clean_axes(ax)


def plot_constellation_evolution(config: SimulationConfig, results_dir: Path) -> Path:
    """Vẽ Hình 2: Ma trận 6 khung diễn biến chòm sao 64-QAM tối giản (không hộp chữ che lưới)."""
    _apply_style()
    ideal_pts, ideal_lbls = get_ideal_constellation()
    snr_demo = 22.0

    rng = np.random.default_rng(config.seed + 55)
    pdp = get_pdp(config.channel_profile, num_taps=config.num_taps, beta=config.pdp_decay_beta)
    n_frames = config.constellation_frames
    bits = generate_bits(n_frames, config.n_fft, config.bits_per_symbol, rng=rng)
    X = modulate_64qam(bits)
    _, x_cp = ofdm_modulate(X, n_cp=config.n_cp)
    h_taps, H_freq = generate_rayleigh_channel(n_frames, config.n_fft, pdp, rng=rng)
    y_clean = apply_multipath_channel(x_cp, h_taps)
    y_noisy, _ = add_awgn(y_clean, snr_db=snr_demo, n_fft=config.n_fft, rng=rng)
    _, _, Y = ofdm_demodulate(y_noisy, n_fft=config.n_fft, n_cp=config.n_cp, num_symbols=1)
    eqs = equalize_all(Y, H_freq, snr_linear=10.0 ** (snr_demo / 10.0), sigma_e2=0.0)

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 10.4), dpi=250)
    fig.suptitle(
        f"Diễn Biến Chòm Sao 64-QAM (SNR = {snr_demo:.0f} dB, {n_frames * config.n_fft:,} ký hiệu)",
        fontsize=13.2,
        fontweight="bold",
        color=NAVY,
        y=0.985,
    )

    # 1. Chòm sao lý tưởng
    ax = axes[0, 0]
    _draw_64qam_grid(ax, ideal_pts, lim=1.45)
    ax.scatter(ideal_pts.real, ideal_pts.imag, s=40, color=TEAL, edgecolors=NAVY, lw=0.8, zorder=5)
    corners = {(-7, -7), (-7, 7), (7, -7), (7, 7)}
    for pt, lbl in zip(ideal_pts, ideal_lbls):
        coord = (int(round(pt.real * np.sqrt(42))), int(round(pt.imag * np.sqrt(42))))
        if coord in corners:
            ax.text(pt.real, pt.imag + 0.08, lbl, fontsize=7.5, fontweight="bold", color=NAVY, ha="center")
    ax.set_title("1. Phát 64-QAM Chuẩn Hóa (Es = 1)")

    # 2. Chưa cân bằng
    ax = axes[0, 1]
    pts_noeq = eqs["no_eq"].x_hat.reshape(-1)
    b_noeq, _ = demodulate_64qam(eqs["no_eq"].x_hat)
    _draw_64qam_grid(ax, ideal_pts, lim=1.65)
    ax.scatter(pts_noeq.real, pts_noeq.imag, s=6.5, color=SLATE, alpha=0.35, edgecolors="none", zorder=2)
    ax.set_title(f"2. Chưa Cân Bằng Y[k]\nBER = {compute_ber(bits, b_noeq):.3f} | SER = {compute_ser(bits, b_noeq):.3f}")

    # 3. Zero-Forcing
    ax = axes[0, 2]
    pts_zf = eqs["zf"].x_hat.reshape(-1)
    b_zf, _ = demodulate_64qam(eqs["zf"].x_hat)
    _draw_64qam_grid(ax, ideal_pts, lim=1.65)
    ax.scatter(pts_zf.real, pts_zf.imag, s=6.5, color=CORAL, alpha=0.35, edgecolors="none", zorder=2)
    ax.set_title(
        f"3. Zero-Forcing (ZF)\nBER = {compute_ber(bits, b_zf):.4f} | MSE = {compute_mse(X, eqs['zf'].x_hat):.3f}"
    )

    # 4. Biased LMMSE
    ax = axes[1, 0]
    pts_lb = eqs["lmmse_biased"].x_hat.reshape(-1)
    b_lb, _ = demodulate_64qam(eqs["lmmse_biased"].x_hat)
    _draw_64qam_grid(ax, ideal_pts, lim=1.65)
    ax.scatter(pts_lb.real, pts_lb.imag, s=6.5, color=AMBER, alpha=0.40, edgecolors="none", zorder=2)
    ax.set_title(
        f"4. Biased LMMSE\nBER = {compute_ber(bits, b_lb):.4f} | MSE = {compute_mse(X, eqs['lmmse_biased'].x_hat):.4f}"
    )

    # 5. Unbiased LMMSE
    ax = axes[1, 1]
    pts_lu = eqs["lmmse_unbiased"].x_hat.reshape(-1)
    b_lu, _ = demodulate_64qam(eqs["lmmse_unbiased"].x_hat)
    _draw_64qam_grid(ax, ideal_pts, lim=1.65)
    ax.scatter(pts_lu.real, pts_lu.imag, s=6.5, color=TEAL, alpha=0.38, edgecolors="none", zorder=2)
    ax.set_title(
        f"5. Unbiased LMMSE (X̂ / α[k])\nBER = {compute_ber(bits, b_lu):.4f} | SER = {compute_ser(bits, b_lu):.4f}"
    )

    # 6. Hội tụ theo SNR
    ax = axes[1, 2]
    for snr_v, col, lbl in [(10.0, CORAL, "10 dB"), (20.0, AMBER, "20 dB"), (32.0, EMERALD, "32 dB")]:
        tr = capture_system_trace(snr_db=snr_v, config=config, num_symbols=18, seed=config.seed + 88)
        pts = tr.equalizer_outputs["lmmse_biased"].x_hat.reshape(-1)
        mask = (pts.real >= -0.05) & (pts.imag >= -0.05)
        ax.scatter(pts[mask].real, pts[mask].imag, s=10, color=col, alpha=0.45, edgecolors="none", label=lbl)
    q1_ideal = ideal_pts[(ideal_pts.real > 0) & (ideal_pts.imag > 0)]
    for th in SLICING_THRESHOLDS[SLICING_THRESHOLDS >= 0]:
        ax.axhline(th, color="#94A3B8", lw=0.7, ls="--")
        ax.axvline(th, color="#94A3B8", lw=0.7, ls="--")
    ax.scatter(q1_ideal.real, q1_ideal.imag, s=38, color=NAVY, marker="x", lw=1.3, zorder=5)
    ax.set_xlim(0.0, 1.32)
    ax.set_ylim(0.0, 1.32)
    ax.set_aspect("equal")
    ax.set_xlabel("I (Góc phần tư I)")
    ax.set_ylabel("Q (Góc phần tư I)")
    ax.legend(loc="lower right", fontsize=8.2, markerscale=1.3)
    ax.set_title("6. Độ Tụ Chòm Sao Theo SNR")
    _clean_axes(ax)

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    out_path = results_dir / "fig2_constellation_evolution.png"
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_subsystem_interactions(
    config: SimulationConfig,
    cp_sweeps: Dict[int, SweepResults],
    csi_sweeps: Dict[str, SweepResults],
    results_dir: Path,
) -> Path:
    """Vẽ Hình 3: 4 khảo sát tương tác hệ thống (CP, PSD, PAPR CCDF, Kênh/CSI)."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.2), dpi=250)
    fig.suptitle(
        " Tương Tác Giữa Các Khối Hệ Thống (CP – Phổ PSD – PAPR – Cấu Hình Kênh & CSI)",
        fontsize=13.0,
        fontweight="bold",
        color=NAVY,
        y=0.985,
    )

    # (a) Độ dài CP vs Trải trễ đa đường
    ax = axes[0, 0]
    cp_styles = {
        0: (CORAL, "o--", "N_CP = 0"),
        3: (AMBER, "s--", "N_CP = 3"),
        7: (TEAL, "^-", "N_CP = 7 (= L - 1)"),
        16: (NAVY, "D-", "N_CP = 16"),
    }
    for cp_len, sw in cp_sweeps.items():
        col, fmt, lbl = cp_styles.get(cp_len, (SLATE, "o-", f"N_CP = {cp_len}"))
        ax.semilogy(sw.snr_db, sw.metric_array("ber", "lmmse_unbiased"), fmt, color=col, lw=1.9, ms=5.0, label=lbl)
    ax.set_xlim(0, 40)
    ax.set_ylim(5e-4, 0.7)
    ax.set_xlabel("SNR = Es / N0 (dB)")
    ax.set_ylabel("BER")
    ax.set_title("(a) Độ Dài Cyclic Prefix vs Kênh L = 8 Đường")
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="lower left")
    _clean_axes(ax)

    # (b) Phổ công suất PSD
    ax = axes[0, 1]
    rng = np.random.default_rng(config.seed + 901)
    bits_psd = generate_bits(200, config.n_fft, config.bits_per_symbol, rng=rng)
    X_psd = modulate_64qam(bits_psd)
    _, x_cp_psd = ofdm_modulate(X_psd, n_cp=config.n_cp)
    tx_stream = x_cp_psd.reshape(-1)
    pdp_l8 = get_pdp("exp_L8", beta=config.pdp_decay_beta)
    h_fixed, _ = generate_rayleigh_channel(1, config.n_fft, pdp_l8, rng=np.random.default_rng(config.seed))
    rx_stream = apply_multipath_channel(tx_stream, h_fixed[0])

    f_tx, psd_tx = compute_psd_welch(tx_stream, nperseg=256)
    f_rx, psd_rx = compute_psd_welch(rx_stream, nperseg=256)
    ref_db = float(np.max(psd_tx))
    ax.plot(f_tx, psd_tx - ref_db, color=NAVY, lw=1.9, label="Phát CP-OFDM")
    ax.plot(f_rx, psd_rx - ref_db, color=CORAL, lw=1.7, alpha=0.9, label="Thu sau Rayleigh L = 8")
    ax.fill_between(f_rx, psd_rx - ref_db, psd_tx - ref_db, where=(psd_rx < psd_tx), color="#FFE4E6", alpha=0.5)
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-28, 6)
    ax.set_xlabel("Tần số chuẩn hóa f / f_s")
    ax.set_ylabel("PSD tương đối (dB)")
    ax.set_title("(b) Biến Dạng Mật Độ Phổ Công Suất (PSD)")
    ax.grid(True, alpha=0.5)
    ax.legend(loc="lower left")
    _clean_axes(ax)

    # (c) PAPR CCDF
    ax = axes[1, 0]
    bits_papr = generate_bits(5000, config.n_fft, config.bits_per_symbol, rng=rng)
    X_papr = modulate_64qam(bits_papr)
    x_td_papr, _ = ofdm_modulate(X_papr, n_cp=0)
    papr_ofdm = compute_papr_db(x_td_papr)
    papr_sc = compute_papr_db(X_papr)

    thresholds = np.linspace(1.0, 12.0, 220)
    ccdf_ofdm = np.array([np.mean(papr_ofdm > t) for t in thresholds])
    ccdf_sc = np.array([np.mean(papr_sc > t) for t in thresholds])
    ax.semilogy(thresholds, np.maximum(ccdf_ofdm, 1e-4), color=TEAL, lw=2.2, label=f"OFDM (N={config.n_fft})")
    ax.semilogy(thresholds, np.maximum(ccdf_sc, 1e-4), color=AMBER, lw=1.9, ls="--", label="Đơn sóng mang 64-QAM")
    ax.set_xlim(1.0, 11.8)
    ax.set_ylim(2e-4, 1.15)
    ax.set_xlabel("Ngưỡng PAPR₀ (dB)")
    ax.set_ylabel("Pr(PAPR > PAPR₀)")
    ax.set_title("(c) Phân Bố CCDF Của PAPR Miền Thời Gian")
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="lower left")
    _clean_axes(ax)

    # (d) Kênh L=3 vs L=8 & Pilot CSI
    ax = axes[1, 1]
    sw_l8_p = csi_sweeps["L8_perfect"]
    sw_l3_p = csi_sweeps["L3_perfect"]
    sw_ls = csi_sweeps["L8_pilot_ls"]
    sw_lmmse = csi_sweeps["L8_pilot_lmmse"]

    ax.semilogy(sw_ls.snr_db, sw_ls.metric_array("ber", "zf"), "o--", color=CORAL, lw=1.8, ms=4.8, label="Pilot LS + ZF")
    ax.semilogy(sw_ls.snr_db, sw_ls.metric_array("ber", "lmmse_biased"), "s--", color=AMBER, lw=1.8, ms=4.6, label="Pilot LS + LMMSE")
    ax.semilogy(sw_lmmse.snr_db, sw_lmmse.metric_array("ber", "lmmse_unbiased"), "^-", color=TEAL, lw=2.2, ms=5.2, label="Pilot LMMSE + LMMSE")
    ax.semilogy(sw_l8_p.snr_db, sw_l8_p.metric_array("ber", "lmmse_unbiased"), "D-", color=NAVY, lw=1.8, ms=4.5, label="Perfect CSI (L = 8)")
    ax.semilogy(sw_l3_p.snr_db, sw_l3_p.metric_array("ber", "lmmse_unbiased"), "x:", color=EMERALD, lw=1.8, ms=5.8, label="Perfect CSI (L = 3)")
    ax.set_xlim(0, 40)
    ax.set_ylim(5e-4, 0.7)
    ax.set_xlabel("SNR = Es / N0 (dB)")
    ax.set_ylabel("BER")
    ax.set_title("(d) Kênh L=3 vs L=8 & Ước Lượng Kênh Pilot")
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="lower left", fontsize=8.2)
    _clean_axes(ax)

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    out_path = results_dir / "fig3_subsystem_interactions.png"
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_error_rate_axis(ax: plt.Axes, sweep: SweepResults, kind: str) -> None:
    """Dựng trục semilogy thoáng gọn cho BER và SER (dùng vòng tròn rỗng ZF để không che Unbiased LMMSE)."""
    snr = sweep.snr_db
    is_ber = kind == "ber"
    y_label = "BER" if is_ber else "SER"
    theory_ray = np.array([p.theory_ber_rayleigh if is_ber else p.theory_ser_rayleigh for p in sweep.points])
    theory_awgn = np.array([p.theory_ber_awgn if is_ber else p.theory_ser_awgn for p in sweep.points])
    sim_awgn = np.array([p.awgn_ber_sim if is_ber else p.awgn_ser_sim for p in sweep.points])

    ax.semilogy(snr, sweep.metric_array(kind, "no_eq"), "v:", color=SLATE, lw=1.6, ms=4.6, label="Không cân bằng (No-Eq)")
    ax.semilogy(snr, theory_ray, "-", color=NAVY, lw=1.7, alpha=0.9, label="Lý thuyết Rayleigh")
    ax.semilogy(snr, sweep.metric_array(kind, "lmmse_biased"), "s:", color=AMBER, lw=1.6, ms=4.5, label="Biased LMMSE")
    ax.semilogy(snr, sweep.metric_array(kind, "zf"), "o", mfc="none", mec=CORAL, mew=1.7, ms=7.6, label="Zero-Forcing (ZF)")
    ax.semilogy(snr, sweep.metric_array(kind, "lmmse_unbiased"), "^", color=TEAL, ms=4.4, label="Unbiased LMMSE")

    mask_awgn = theory_awgn >= 1e-5
    ax.semilogy(snr[mask_awgn], theory_awgn[mask_awgn], "--", color=EMERALD, lw=1.75, label="Lý thuyết AWGN")
    mask_sim_awgn = sim_awgn >= 1e-5
    ax.semilogy(snr[mask_sim_awgn], sim_awgn[mask_sim_awgn], "x", color=EMERALD, ms=5.2, mew=1.3, label="Mô phỏng AWGN")

    ax.set_xlim(float(snr[0]), float(snr[-1]))
    ax.set_ylim(2e-4 if is_ber else 1e-3, 1.08)
    ax.set_xlabel(r"SNR = $E_s / N_0$ (dB)")
    ax.set_ylabel(y_label)
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="lower left", fontsize=8.4)
    _clean_axes(ax)
    _add_ebn0_top_axis(ax)


def plot_monte_carlo_suite(sweep: SweepResults, results_dir: Path) -> Dict[str, Path]:
    """Sinh bộ biểu đồ BER_vs_SNR.png, SER_vs_SNR.png, MSE_vs_SNR.png và fig4_monte_carlo_summary.png."""
    _apply_style()
    saved: Dict[str, Path] = {}
    snr = sweep.snr_db

    # 1. BER_vs_SNR.png
    fig, ax = plt.subplots(figsize=(9.2, 6.0), dpi=300)
    _plot_error_rate_axis(ax, sweep, "ber")
    ax.set_title(f"BER Theo SNR – 64-QAM CP-OFDM ({sweep.channel_profile}, N={sweep.n_fft}, N_CP={sweep.n_cp})", pad=22)
    p_ber = results_dir / "BER_vs_SNR.png"
    fig.savefig(p_ber, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved["ber"] = p_ber

    # 2. SER_vs_SNR.png
    fig, ax = plt.subplots(figsize=(9.2, 6.0), dpi=300)
    _plot_error_rate_axis(ax, sweep, "ser")
    ax.set_title(f"SER Theo SNR – 64-QAM CP-OFDM ({sweep.channel_profile}, N={sweep.n_fft}, N_CP={sweep.n_cp})", pad=22)
    p_ser = results_dir / "SER_vs_SNR.png"
    fig.savefig(p_ser, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved["ser"] = p_ser

    # 3. MSE_vs_SNR.png
    fig, ax = plt.subplots(figsize=(9.0, 5.8), dpi=300)
    mse_lmmse_sim = sweep.metric_array("mse", "lmmse_biased")
    mse_zf_sim = sweep.metric_array("mse", "zf")
    mse_th = np.array([p.theory_mse_lmmse for p in sweep.points])
    ax.semilogy(snr, mse_zf_sim, "^--", color=CORAL, lw=1.7, ms=4.8, label="ZF (Mô phỏng)")
    ax.semilogy(snr, mse_lmmse_sim, "o", color=TEAL, ms=5.8, label="Biased LMMSE (Mô phỏng)")
    ax.semilogy(snr, mse_th, "-", color=NAVY, lw=2.1, label=r"LMMSE Lý thuyết: $\frac{1}{\gamma}e^{1/\gamma}E_1(1/\gamma)$")
    ax.set_xlim(float(snr[0]), float(snr[-1]))
    ax.set_ylim(5e-4, max(float(np.max(mse_zf_sim)) * 1.8, 12.0))
    ax.set_xlabel(r"SNR = $E_s / N_0$ (dB)")
    ax.set_ylabel(r"MSE = $\mathbb{E}\{|X[k] - \hat{X}[k]|^2\}$")
    ax.set_title("MSE Trước Bộ Cắt Quyết Định Theo SNR", pad=22)
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="lower left", fontsize=8.6)
    _clean_axes(ax)
    _add_ebn0_top_axis(ax)
    p_mse = results_dir / "MSE_vs_SNR.png"
    fig.savefig(p_mse, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved["mse"] = p_mse

    # 4. fig4_monte_carlo_summary.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.0), dpi=280)
    ax1.semilogy(snr, mse_zf_sim, "^--", color=CORAL, lw=1.6, ms=4.5, alpha=0.88, label="ZF (Mô phỏng)")
    ax1.semilogy(snr, mse_lmmse_sim, "o", color=TEAL, ms=5.5, label="Biased LMMSE (Mô phỏng)")
    ax1.semilogy(snr, mse_th, "-", color=NAVY, lw=2.1, label=r"LMMSE Lý thuyết $\frac{1}{\gamma}e^{1/\gamma}E_1(1/\gamma)$")
    ax1.set_xlim(float(snr[0]), float(snr[-1]))
    ax1.set_ylim(5e-4, max(float(np.max(mse_zf_sim)) * 1.8, 15.0))
    ax1.set_xlabel(r"SNR = $E_s / N_0$ (dB)")
    ax1.set_ylabel("MSE")
    ax1.set_title("(a) MSE vs SNR", pad=20)
    ax1.grid(True, which="both", alpha=0.5)
    ax1.legend(loc="lower left", fontsize=8.3)
    _clean_axes(ax1)
    _add_ebn0_top_axis(ax1)

    _plot_error_rate_axis(ax2, sweep, "ber")
    ax2.set_title("(b) BER vs SNR", pad=20)

    plt.tight_layout()
    p_sum = results_dir / "fig4_monte_carlo_summary.png"
    fig.savefig(p_sum, dpi=280, bbox_inches="tight")
    plt.close(fig)
    saved["summary"] = p_sum
    return saved
