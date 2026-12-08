"""
Sinh bộ hình ảnh tối giản, sắc nét (300 DPI) dành riêng cho báo cáo Google Docs về bộ cân bằng LMMSE:
- fig_r1_system_block_diagram.png: Sơ đồ khối hệ thống SISO 64-QAM CP-OFDM định vị rõ khối LMMSE & nhánh Pilot.
- fig_r2_channel_estimation_rhh.png: Lọc nhiễu ước lượng kênh Pilot LS vs LMMSE & ma trận tương quan |R_HH|.
- fig_r3_equalizer_gain_deep_fade.png: Độ lợi lý thuyết |G_ZF| vs |G_LMMSE| (đỉnh √γ/2) & đáp ứng thực trên 64 sóng mang.
- fig_r4_64qam_constellation.png: Dải 1×4 diễn biến chòm sao 64-QAM (No-Eq → ZF → Biased → Unbiased LMMSE).
- fig_r5_imperfect_csi_ber.png: So sánh hiệu năng khi có sai số ước lượng kênh (Imperfect CSI σe² & Pilot LS vs LMMSE).
- fig_r6_mse_ber_ser.png: Tổng hợp MSE, BER và SER mô phỏng so với lý thuyết Rayleigh & AWGN.
- fig_r7_cp_isi_interaction.png: Bằng chứng giam giữ ISI trong CP và sàn lỗi khi N_CP < L - 1.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from channel.awgn import add_awgn
from channel.rayleigh import apply_multipath_channel, generate_rayleigh_channel, get_pdp
from config import SimulationConfig
from evaluation.metrics import compute_ber, compute_mse, compute_ser
from pipeline.simulator import (
    capture_system_trace,
    run_cp_interaction_sweep,
    run_csi_channel_interaction_sweep,
    run_monte_carlo_sweep,
)
from receiver.channel_estimation import compute_channel_covariance, estimate_channel
from receiver.equalizers import equalize_all
from receiver.ofdm_receiver import ofdm_demodulate
from transmitter.generate_bits import generate_bits
from transmitter.ofdm_transmitter import ofdm_modulate
from transmitter.qam64 import (
    BITS_PER_SYMBOL,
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
SLATE = "#475569"


def _style() -> None:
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
            "font.size": 9.8,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.4,
            "legend.fontsize": 8.4,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
        }
    )


def _clean(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _make_fig1_block_diagram(out_dir: Path) -> Path:
    """Hình 1: Sơ đồ khối hệ thống SISO 64-QAM CP-OFDM định vị khối cân bằng LMMSE và nhánh Pilot."""
    _style()
    fig, ax = plt.subplots(figsize=(13.6, 3.7), dpi=300)
    ax.set_xlim(0, 14.2)
    ax.set_ylim(0, 3.7)
    ax.axis("off")

    # Các khối chính với khoảng hở rộng giữa các mũi tên để nhãn không chạm viền
    nodes = [
        (0.15, 1.55, 1.18, 1.15, "#F8FAFC", NAVY, "Nguồn Bit", "b[i] = 0, 1"),
        (1.90, 1.55, 1.38, 1.15, "#F8FAFC", NAVY, "Điều chế\n64-QAM", "Gray, Es = 1\nX[k]"),
        (3.88, 1.55, 1.38, 1.15, "#F8FAFC", NAVY, "OFDM Phát\nIFFT + CP", "N=64, Ncp=16\nx_cp[n]"),
        (5.92, 1.55, 1.52, 1.15, "#FFF1F2", CORAL, "Kênh Rayleigh\n+ AWGN", "L tap đa đường\ny_cp[n]"),
        (8.10, 1.55, 1.34, 1.15, "#F8FAFC", NAVY, "OFDM Thu\nBỏ CP + FFT", "Y[k] = H·X + W"),
        (10.04, 1.35, 1.84, 1.55, "#E0F2FE", TEAL, "KHỐI CÂN BẰNG\nLMMSE", "G[k] = H*/(|H|²+1/γ)\nX̂_LMMSE / X̂_U"),
        (12.46, 1.55, 1.62, 1.15, "#ECFDF5", EMERALD, "Giải điều chế\n64-QAM & BER", "Cắt cứng 7×7\nb̂[i], BER/SER"),
    ]

    for idx, (x, y, w, h, fc, ec, title, sub) in enumerate(nodes):
        lw = 2.2 if idx == 5 else 1.3
        box = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.14", facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.68, title, fontsize=8.8 if idx != 5 else 9.3, fontweight="bold", color=NAVY, ha="center", va="center")
        ax.text(x + w / 2, y + h * 0.24, sub, fontsize=7.6, color=SLATE, ha="center", va="center")

    arrows = [
        (1.37, 1.86, "b[i]"),
        (3.32, 3.84, "X[k]"),
        (5.30, 5.88, "x_cp[n]"),
        (7.48, 8.06, "y_cp[n]"),
        (9.48, 10.00, "Y[k]"),
        (11.92, 12.42, "X̂[k]"),
    ]
    for x0, x1, lbl in arrows:
        ax.annotate("", xy=(x1, 2.12), xytext=(x0, 2.12), arrowprops=dict(arrowstyle="->,head_width=0.22,head_length=0.22", color=NAVY, lw=1.4))
        ax.text((x0 + x1) / 2, 2.28, lbl, fontsize=7.5, color=SLATE, ha="center", va="bottom", fontweight="bold")

    est_box = FancyBboxPatch(
        (8.10, 0.20), 2.75, 0.78, boxstyle="round,pad=0.04,rounding_size=0.12", facecolor="#F5F3FF", edgecolor="#7C3AED", linewidth=1.3, linestyle="--"
    )
    ax.add_patch(est_box)
    ax.text(9.475, 0.70, "Ước lượng kênh (Pilot LS / LMMSE)", fontsize=8.3, fontweight="bold", color="#5B21B6", ha="center", va="center")
    ax.text(9.475, 0.40, "Cung cấp H[k] (hoặc Ĥ[k]) và γ = Es/N0", fontsize=7.4, color=SLATE, ha="center", va="center")

    ax.annotate("", xy=(8.76, 1.02), xytext=(8.76, 1.52), arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.2, ls="--"))
    ax.annotate("", xy=(10.45, 1.32), xytext=(10.45, 1.02), arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.4))
    ax.text(10.60, 1.15, "H[k] / Ĥ[k], γ", fontsize=7.6, fontweight="bold", color="#5B21B6", ha="left", va="center")

    ax.text(10.96, 3.22, "Trọng tâm triển khai (Phần 5 & 7)", fontsize=8.5, fontweight="bold", color=TEAL, ha="center")
    ax.annotate("", xy=(10.96, 2.94), xytext=(10.96, 3.13), arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.3))

    out = out_dir / "fig_r1_system_block_diagram.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out


def _make_fig2_channel_estimation(cfg: SimulationConfig, out_dir: Path) -> Path:
    """Hình 2: Ước lượng kênh Pilot LS vs Pilot LMMSE và ma trận hiệp phương sai tần số |R_HH|."""
    _style()
    pdp = get_pdp("exp_L8", beta=cfg.pdp_decay_beta)
    rng = np.random.default_rng(cfg.seed + 7)
    h_demo = None
    for _ in range(100):
        ht, Hf = generate_rayleigh_channel(1, cfg.n_fft, pdp, rng=rng)
        if 0.08 < float(np.min(np.abs(Hf[0]))) < 0.22 and int(np.sum(np.abs(Hf[0]) < 0.35)) >= 3:
            h_demo, H_true = ht[0], Hf[0]
            break
    if h_demo is None:
        ht, Hf = generate_rayleigh_channel(1, cfg.n_fft, pdp, rng=rng)
        H_true = Hf[0]

    snr_db = 12.0
    snr_lin = 10.0 ** (snr_db / 10.0)
    H_ls, _ = estimate_channel(H_true[None, :], pdp, snr_lin, mode="pilot_ls", rng=np.random.default_rng(99))
    H_lmmse, _ = estimate_channel(H_true[None, :], pdp, snr_lin, mode="pilot_lmmse", rng=np.random.default_rng(99))
    mse_ls = compute_mse(H_true, H_ls[0])
    mse_lm = compute_mse(H_true, H_lmmse[0])
    R_hh = compute_channel_covariance(cfg.n_fft, pdp)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})
    k = np.arange(cfg.n_fft)
    ax1.plot(k, np.abs(H_true), "-", color=NAVY, lw=2.1, label="Kênh thực |H[k]|")
    ax1.plot(k, np.abs(H_ls[0]), "o:", color=CORAL, lw=1.0, ms=3.5, alpha=0.82, label=f"Pilot LS |Ĥ_LS[k]| (MSE={mse_ls:.4f})")
    ax1.plot(k, np.abs(H_lmmse[0]), "s-", color=TEAL, lw=1.7, ms=3.0, label=f"Pilot LMMSE |Ĥ_LMMSE[k]| (MSE={mse_lm:.4f})")
    ax1.set_xlim(0, cfg.n_fft - 1)
    ax1.set_xlabel("Sóng mang con k")
    ax1.set_ylabel("Biên độ đáp ứng kênh")
    ax1.set_title(rf"(a) Lọc Nhiễu Ước Lượng Kênh Tại SNR = {snr_db:.0f} dB ($L = 8 \ll N = 64$)")
    ax1.legend(loc="upper right", fontsize=8.2)
    ax1.grid(True, alpha=0.45)
    _clean(ax1)

    im = ax2.imshow(np.abs(R_hh), cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="equal")
    cb = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cb.set_label("|R_HH[k, m]|", fontsize=8.8)
    ax2.set_xlabel("Chỉ số sóng mang con m")
    ax2.set_ylabel("Chỉ số sóng mang con k")
    ax2.set_title("(b) Ma Trận Tương Quan Tần Số |R_HH| (Ma Trận Đầy)")

    plt.tight_layout()
    out = out_dir / "fig_r2_channel_estimation_rhh.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def _make_fig3_equalizer_gain(cfg: SimulationConfig, out_dir: Path) -> Path:
    """Hình 3: (a) Đường cong độ lợi lý thuyết |G_ZF| vs |G_LMMSE| theo |H|, (b) Trên 64 sóng mang thực."""
    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5), dpi=300)

    # (a) Analytical gain vs |H|
    h_mag = np.linspace(0.02, 1.5, 400)
    g_zf = 1.0 / h_mag
    ax1.plot(h_mag, np.minimum(g_zf, 12.0), "--", color=CORAL, lw=2.0, label="|G_ZF| = 1/|H| (phân kỳ khi |H|→0)")
    for snr_db, col in [(0.0, SLATE), (10.0, AMBER), (20.0, TEAL)]:
        gamma = 10.0 ** (snr_db / 10.0)
        g_lm = h_mag / (h_mag**2 + 1.0 / gamma)
        peak_h = 1.0 / np.sqrt(gamma)
        peak_g = np.sqrt(gamma) / 2.0
        ax1.plot(h_mag, g_lm, "-", color=col, lw=2.0, label=f"|G_LMMSE| (SNR={snr_db:.0f} dB, đỉnh √γ/2={peak_g:.2f})")
        ax1.scatter([peak_h], [peak_g], color=col, s=28, zorder=5)
    ax1.set_xlim(0.0, 1.5)
    ax1.set_ylim(0.0, 11.5)
    ax1.set_xlabel("Biên độ đáp ứng kênh |H|")
    ax1.set_ylabel("Độ lợi bộ cân bằng |G|")
    ax1.set_title("(a) Độ Lợi Lý Thuyết: ZF Bùng Nổ vs. LMMSE Đạt Đỉnh √γ/2")
    ax1.legend(loc="upper right", fontsize=8.0)
    ax1.grid(True, alpha=0.45)
    _clean(ax1)

    # (b) Real 64-subcarrier trace at 20 dB
    pdp = get_pdp("exp_L8", beta=cfg.pdp_decay_beta)
    rng = np.random.default_rng(cfg.seed + 7)
    h_demo = None
    for _ in range(100):
        ht, Hf = generate_rayleigh_channel(1, cfg.n_fft, pdp, rng=rng)
        if 0.08 < float(np.min(np.abs(Hf[0]))) < 0.22 and int(np.sum(np.abs(Hf[0]) < 0.35)) >= 3:
            h_demo = ht[0]
            break
    trace = capture_system_trace(snr_db=20.0, config=cfg, num_symbols=2, seed=cfg.seed + 20, h_taps_override=h_demo)
    k = np.arange(cfg.n_fft)
    H_mag = np.abs(trace.H_freq)
    deep_fades = np.where(H_mag < 0.35)[0]
    G_zf = np.abs(trace.equalizer_outputs["zf"].gain[0])
    G_lm = np.abs(trace.equalizer_outputs["lmmse_biased"].gain[0])
    alpha = np.real(trace.equalizer_outputs["lmmse_biased"].alpha[0])

    for df_k in deep_fades:
        ax2.axvspan(df_k - 0.45, df_k + 0.45, color="#FFE4E6", alpha=0.68, zorder=0)
    l1 = ax2.plot(k, np.minimum(G_zf, 14.0), "^--", color=CORAL, lw=1.5, ms=3.2, label="|G_ZF[k]| (kẹp ≤ 14)")
    l2 = ax2.plot(k, G_lm, "o-", color=TEAL, lw=1.9, ms=3.2, label="|G_LMMSE[k]|")
    ax2.set_xlim(-1, cfg.n_fft)
    ax2.set_xlabel("Sóng mang con k (0..63)")
    ax2.set_ylabel("|G[k]|", color=NAVY)
    ax2_r = ax2.twinx()
    l3 = ax2_r.plot(k, alpha, "d:", color=EMERALD, lw=1.5, ms=2.8, label="α[k]")
    ax2_r.set_ylabel(r"$\alpha[k]$", color=EMERALD)
    ax2_r.set_ylim(0.0, 1.35)
    ax2_r.spines["top"].set_visible(False)
    lines = l1 + l2 + l3
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=8.0)
    ax2.set_title("(b) Đáp Ứng Thực Trên 64 Sóng Mang Con (SNR = 20 dB)")
    ax2.grid(True, alpha=0.45)
    ax2.spines["top"].set_visible(False)

    plt.tight_layout()
    out = out_dir / "fig_r3_equalizer_gain_deep_fade.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def _make_fig4_constellation_strip(cfg: SimulationConfig, out_dir: Path) -> Path:
    """Hình 4: Dải 1×4 diễn biến chòm sao 64-QAM (No-Eq → ZF → Biased → Unbiased LMMSE)."""
    _style()
    ideal_pts, _ = get_ideal_constellation()
    snr_demo = 22.0
    rng = np.random.default_rng(cfg.seed + 55)
    pdp = get_pdp(cfg.channel_profile, num_taps=cfg.num_taps, beta=cfg.pdp_decay_beta)
    n_frames = 35
    bits = generate_bits(n_frames, cfg.n_fft, cfg.bits_per_symbol, rng=rng)
    X = modulate_64qam(bits)
    _, x_cp = ofdm_modulate(X, n_cp=cfg.n_cp)
    h_taps, H_freq = generate_rayleigh_channel(n_frames, cfg.n_fft, pdp, rng=rng)
    y_clean = apply_multipath_channel(x_cp, h_taps)
    y_noisy, _ = add_awgn(y_clean, snr_db=snr_demo, n_fft=cfg.n_fft, rng=rng)
    _, _, Y = ofdm_demodulate(y_noisy, n_fft=cfg.n_fft, n_cp=cfg.n_cp, num_symbols=1)
    eqs = equalize_all(Y, H_freq, snr_linear=10.0 ** (snr_demo / 10.0), sigma_e2=0.0)

    panels = [
        ("no_eq", SLATE, "(a) Chưa cân bằng Y[k]"),
        ("zf", CORAL, "(b) Zero-Forcing (ZF)"),
        ("lmmse_biased", AMBER, "(c) Biased LMMSE"),
        ("lmmse_unbiased", TEAL, "(d) Unbiased LMMSE"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.9), dpi=300)
    for ax, (key, col, title) in zip(axes, panels):
        pts = eqs[key].x_hat.reshape(-1)
        b_hat, _ = demodulate_64qam(eqs[key].x_hat)
        ber = compute_ber(bits, b_hat)
        mse = compute_mse(X, eqs[key].x_hat)
        for th in SLICING_THRESHOLDS:
            ax.axhline(th, color="#CBD5E1", lw=0.6, ls="--", zorder=1)
            ax.axvline(th, color="#CBD5E1", lw=0.6, ls="--", zorder=1)
        ax.scatter(pts.real, pts.imag, s=5.5, color=col, alpha=0.38, edgecolors="none", zorder=2)
        ax.scatter(ideal_pts.real, ideal_pts.imag, s=16, color=NAVY, marker="x", lw=0.95, zorder=4)
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.6, 1.6)
        ax.set_aspect("equal")
        ax.set_xlabel("I")
        if key == "no_eq":
            ax.set_ylabel("Q")
        mse_str = f"MSE={mse:.4f}" if key == "lmmse_biased" else (f"MSE={mse:.3f}" if key == "zf" else f"SER={compute_ser(bits, b_hat):.3f}")
        ax.set_title(f"{title}\nBER={ber:.4f} | {mse_str}", fontsize=9.2)
        _clean(ax)

    plt.tight_layout()
    out = out_dir / "fig_r4_64qam_constellation.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def _make_fig5_imperfect_csi(cfg: SimulationConfig, out_dir: Path) -> Path:
    """Hình 5: Hiệu năng BER trong điều kiện ước lượng kênh không hoàn hảo (Imperfect & Pilot CSI)."""
    _style()
    snr_grid = (0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0)
    csi_sweeps = run_csi_channel_interaction_sweep(config=cfg, snr_grid=snr_grid, num_frames=2500)

    # Bổ sung thí nghiệm MSE khi có sai số CSI cố định sigma_e^2 = 0.02 (ZF ngây thơ vs Robust LMMSE)
    rng = np.random.default_rng(cfg.seed + 555)
    pdp = get_pdp("exp_L8", beta=cfg.pdp_decay_beta)
    sigma_e2 = 0.02
    mse_zf_imp, mse_rob_imp, mse_pf = [], [], []
    n_f = 2500
    for snr_db in snr_grid:
        gamma = 10.0 ** (snr_db / 10.0)
        bits = generate_bits(n_f, cfg.n_fft, cfg.bits_per_symbol, rng=rng)
        X = modulate_64qam(bits)
        _, H = generate_rayleigh_channel(n_f, cfg.n_fft, pdp, rng=rng)
        n_std = np.sqrt(1.0 / (2.0 * gamma))
        W = (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape)) * n_std
        Y = H * X + W
        e_std = np.sqrt(sigma_e2 / 2.0)
        H_hat = H + (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape)) * e_std
        x_zf = Y / (H_hat + 1e-15)
        x_rob = (np.conj(H_hat) / (np.abs(H_hat) ** 2 + sigma_e2 + 1.0 / gamma)) * Y
        x_pf = (np.conj(H) / (np.abs(H) ** 2 + 1.0 / gamma)) * Y
        mse_zf_imp.append(compute_mse(X, x_zf))
        mse_rob_imp.append(compute_mse(X, x_rob))
        mse_pf.append(compute_mse(X, x_pf))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), dpi=300)

    ax1.semilogy(snr_grid, mse_zf_imp, "o--", color=CORAL, lw=1.9, ms=5.0, label="ZF ngây thơ (1 / Ĥ)")
    ax1.semilogy(snr_grid, mse_rob_imp, "s-", color=TEAL, lw=2.1, ms=5.0, label="Robust LMMSE (có σe² = 0.02)")
    ax1.semilogy(snr_grid, mse_pf, "D:", color=NAVY, lw=1.6, ms=4.2, label="LMMSE Perfect CSI (σe² = 0)")
    ax1.set_xlim(0, 40)
    ax1.set_ylim(5e-4, max(float(np.max(mse_zf_imp)) * 1.8, 10.0))
    ax1.set_xlabel("SNR = Es / N0 (dB)")
    ax1.set_ylabel("MSE")
    ax1.set_title("(a) Sai Số MSE Khi CSI Có Nhiễu Cố Định (σe² = 0.02)")
    ax1.grid(True, which="both", alpha=0.45)
    ax1.legend(loc="lower left", fontsize=8.3)
    _clean(ax1)

    sw_ls = csi_sweeps["L8_pilot_ls"]
    sw_lm = csi_sweeps["L8_pilot_lmmse"]
    sw_pf = csi_sweeps["L8_perfect"]
    ax2.semilogy(sw_ls.snr_db, sw_ls.metric_array("ber", "zf"), "o--", color=CORAL, lw=1.9, ms=4.8, label="Pilot LS + ZF")
    ax2.semilogy(sw_ls.snr_db, sw_ls.metric_array("ber", "lmmse_biased"), "s--", color=AMBER, lw=1.8, ms=4.6, label="Pilot LS + Robust LMMSE")
    ax2.semilogy(sw_lm.snr_db, sw_lm.metric_array("ber", "lmmse_unbiased"), "^-", color=TEAL, lw=2.2, ms=5.2, label="Pilot LMMSE + LMMSE")
    ax2.semilogy(sw_pf.snr_db, sw_pf.metric_array("ber", "lmmse_unbiased"), "D:", color=NAVY, lw=1.7, ms=4.4, label="Perfect CSI (L = 8)")
    ax2.set_xlim(0, 40)
    ax2.set_ylim(5e-4, 0.7)
    ax2.set_xlabel("SNR = Es / N0 (dB)")
    ax2.set_ylabel("BER")
    ax2.set_title("(b) Ước Lượng Kênh Bằng Pilot (LS vs. LMMSE Wiener)")
    ax2.grid(True, which="both", alpha=0.45)
    ax2.legend(loc="lower left", fontsize=8.3)
    _clean(ax2)

    plt.tight_layout()
    out = out_dir / "fig_r5_imperfect_csi_ber.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def _make_fig7_cp_isi(cfg: SimulationConfig, out_dir: Path) -> Path:
    """Hình 7: (a) Giam giữ đuôi ISI trong khoảng CP, (b) Sàn lỗi BER khi N_CP < L - 1."""
    _style()
    cp_sweeps = run_cp_interaction_sweep(config=cfg, cp_lengths=(0, 3, 7, 16), num_frames=2000)
    trace = capture_system_trace(snr_db=20.0, config=cfg, num_symbols=3, seed=cfg.seed + 20)
    n_axis = np.arange(cfg.n_fft + cfg.n_cp)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5), dpi=300)

    ax1.axvspan(0, cfg.n_cp - 1, color="#FFE4E6", alpha=0.52, label=f"CP bị cắt bỏ (0..{cfg.n_cp - 1})")
    ax1.plot(n_axis, np.abs(trace.y_noisy_frames[1]), color=NAVY, lw=1.55, label="|y_cp[n]| (Rayleigh + AWGN)")
    ax1.fill_between(n_axis, 0, np.abs(trace.y_isi_frames[1]), color=CORAL, alpha=0.78, label="Đuôi ISI từ symbol trước")
    ax1.axvline(cfg.n_cp - 0.5, color=CORAL, ls="--", lw=1.3)
    ax1.set_xlim(0, cfg.n_fft + cfg.n_cp - 1)
    ax1.set_xlabel("Mẫu thời gian n (0..79)")
    ax1.set_ylabel("Biên độ")
    ax1.set_title("(a) Đuôi ISI Bị Giam Giữ Hoàn Toàn Trong CP (N_CP=16 ≥ L-1=7)")
    ax1.legend(loc="upper right", fontsize=8.0)
    ax1.grid(True, alpha=0.45)
    _clean(ax1)

    styles = {
        0: (CORAL, "o--", "N_CP = 0 (< L-1)"),
        3: (AMBER, "s--", "N_CP = 3 (< L-1)"),
        7: (TEAL, "^-", "N_CP = 7 (= L-1)"),
        16: (NAVY, "D-", "N_CP = 16 (Chuẩn)"),
    }
    for cp_l, sw in cp_sweeps.items():
        col, fmt, lbl = styles[cp_l]
        ax2.semilogy(sw.snr_db, sw.metric_array("ber", "lmmse_unbiased"), fmt, color=col, lw=1.9, ms=5.0, label=lbl)
    ax2.set_xlim(0, 40)
    ax2.set_ylim(5e-4, 0.7)
    ax2.set_xlabel("SNR = Es / N0 (dB)")
    ax2.set_ylabel("BER")
    ax2.set_title("(b) Sàn Lỗi ISI/ICI Của LMMSE 1-Tap Khi N_CP < L - 1 (L = 8)")
    ax2.grid(True, which="both", alpha=0.45)
    ax2.legend(loc="lower left", fontsize=8.3)
    _clean(ax2)

    plt.tight_layout()
    out = out_dir / "fig_r7_cp_isi_interaction.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    cfg = SimulationConfig()
    out_dir = cfg.results_dir / "report_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        _make_fig1_block_diagram(out_dir),
        _make_fig2_channel_estimation(cfg, out_dir),
        _make_fig3_equalizer_gain(cfg, out_dir),
        _make_fig4_constellation_strip(cfg, out_dir),
        _make_fig5_imperfect_csi(cfg, out_dir),
        _make_fig7_cp_isi(cfg, out_dir),
    ]
    for p in paths:
        print("Generated:", p)


if __name__ == "__main__":
    main()
