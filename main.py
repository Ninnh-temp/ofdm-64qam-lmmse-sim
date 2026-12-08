"""
Điểm chạy chính (CLI Orchestrator) cho hệ thống mô phỏng SISO 64-QAM CP-OFDM trên kênh Rayleigh đa đường.
"""

import time
from pathlib import Path
import numpy as np

from channel.rayleigh import generate_rayleigh_channel, get_pdp
from config import GROUND_TRUTH_BENCHMARKS, SimulationConfig
from evaluation.interactive_explorer import generate_interactive_explorer
from evaluation.plot_results import (
    export_csv_results,
    plot_constellation_evolution,
    plot_monte_carlo_suite,
    plot_subsystem_interactions,
    plot_waveform_pipeline_atlas,
)
from pipeline.simulator import (
    capture_system_trace,
    run_cp_interaction_sweep,
    run_csi_channel_interaction_sweep,
    run_monte_carlo_sweep,
)


def _select_illustrative_channel(cfg: SimulationConfig) -> np.ndarray:
    """Chọn một hiện thực kênh Rayleigh L=8 có hố fading sâu rõ nét để quan sát dạng sóng."""
    pdp = get_pdp(cfg.channel_profile, num_taps=cfg.num_taps, beta=cfg.pdp_decay_beta)
    rng = np.random.default_rng(cfg.seed + 7)
    for _ in range(100):
        h_taps, H_freq = generate_rayleigh_channel(1, cfg.n_fft, pdp, rng=rng)
        mags = np.abs(H_freq[0])
        if 0.08 < float(np.min(mags)) < 0.22 and int(np.sum(mags < 0.35)) >= 3:
            return h_taps[0]
    h_taps, _ = generate_rayleigh_channel(1, cfg.n_fft, pdp, rng=rng)
    return h_taps[0]


def print_benchmark_summary(sweep) -> None:
    """In bảng đối chiếu số liệu mô phỏng với mốc chuẩn ra màn hình."""
    print("\n" + "=" * 96)
    print("BẢNG ĐỐI CHIẾU KẾT QUẢ MÔ PHỎNG VỚI MỐC CHUẨN (N=64, N_CP=16, L=8, β=2.0)")
    print("=" * 96)
    header = (
        f"{'SNR(dB)':>7} | {'Frames':>6} | {'MSE(Th)':>7} | {'MSE(Sim)':>8} | "
        f"{'BER NoEq':>8} | {'BER Biased':>10} | {'BER Unb/ZF':>10} | {'SER Unb':>8} | {'BER Th':>8}"
    )
    print(header)
    print("-" * 96)
    for p in sweep.points:
        if p.snr_db in GROUND_TRUTH_BENCHMARKS or p.snr_db in (4.0, 12.0, 24.0, 32.0):
            print(
                f"{p.snr_db:7.1f} | {p.total_frames:6d} | {p.theory_mse_lmmse:7.4f} | "
                f"{p.mse['lmmse_biased']:8.4f} | {p.ber['no_eq']:8.4f} | "
                f"{p.ber['lmmse_biased']:10.5f} | {p.ber['lmmse_unbiased']:10.5f} | "
                f"{p.ser['lmmse_unbiased']:8.4f} | {p.theory_ber_rayleigh:8.5f}"
            )
    print("=" * 96)


def main() -> None:
    t0 = time.perf_counter()
    cfg = SimulationConfig()
    results_dir: Path = cfg.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Đang chạy mô phỏng Monte Carlo thích nghi (SNR = 0:2:40 dB)...")
    main_sweep = run_monte_carlo_sweep(config=cfg)
    export_csv_results(main_sweep, results_dir)
    print_benchmark_summary(main_sweep)

    print("\n[2/5] Đang chạy thí nghiệm tương tác khối (CP vs ISI, L=3 vs L=8, Pilot LS/LMMSE)...")
    cp_sweeps = run_cp_interaction_sweep(config=cfg)
    csi_sweeps = run_csi_channel_interaction_sweep(config=cfg)

    print("[3/5] Đang ghi vết tín hiệu 10 chặng (SystemTrace) tại SNR = 20 dB...")
    h_demo = _select_illustrative_channel(cfg)
    trace_20db = capture_system_trace(
        snr_db=cfg.probe_snr_db,
        config=cfg,
        num_symbols=cfg.probe_burst_symbols,
        seed=cfg.seed + 20,
        h_taps_override=h_demo,
    )

    print("[4/5] Đang vẽ bộ biểu đồ PNG...")
    p_atlas = plot_waveform_pipeline_atlas(trace_20db, results_dir)
    p_const = plot_constellation_evolution(cfg, results_dir)
    p_inter = plot_subsystem_interactions(cfg, cp_sweeps, csi_sweeps, results_dir)
    mc_paths = plot_monte_carlo_suite(main_sweep, results_dir)

    print("[5/5] Đang tạo giao diện tương tác HTML5...")
    p_html = generate_interactive_explorer(cfg, results_dir)

    elapsed = time.perf_counter() - t0
    print(f"\nHoàn tất toàn bộ mô phỏng sau {elapsed:.2f} giây!")
    print("Danh sách tệp đầu ra:")
    for path in [
        results_dir / "simulation_metrics.csv",
        results_dir / "ber_results.csv",
        results_dir / "ser_results.csv",
        p_atlas,
        p_const,
        p_inter,
        mc_paths["summary"],
        mc_paths["ber"],
        mc_paths["ser"],
        mc_paths["mse"],
        p_html,
    ]:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
