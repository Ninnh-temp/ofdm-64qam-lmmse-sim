"""
Đường ống mô phỏng đầu-cuối SISO 64-QAM CP-OFDM hợp nhất (Unified Pipeline & Telemetry Engine).

Cung cấp hai luồng chạy dùng chung hoàn toàn một bộ hàm vật lý DSP:
1. capture_system_trace(): Chạy một burst nhiều symbol OFDM liên tiếp và ghi lại toàn bộ trạng thái
   tín hiệu sau MỌI khối xử lý (bits -> 64-QAM -> IFFT -> CP -> Rayleigh + tách ISI -> AWGN -> gỡ CP
   -> FFT -> 4 bộ cân bằng -> giải điều chế -> bản đồ lỗi sóng mang con) để quan sát sự tương tác.
2. run_monte_carlo_sweep(): Chạy quét SNR thích nghi (Adaptive Monte Carlo) đánh giá đồng thời
   No-Eq, ZF, Biased LMMSE, Unbiased LMMSE và mốc AWGN trên cùng hiện thực kênh/nhiễu.
3. run_cp_interaction_sweep() & run_csi_channel_interaction_sweep(): Các thí nghiệm khảo sát tương tác
   giữa độ dài CP với độ trải trễ đa đường (L=8), cấu hình L=3 vs L=8, và ước lượng kênh pilot LS/LMMSE.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence
import numpy as np

from channel.awgn import add_awgn
from channel.rayleigh import (
    apply_multipath_channel,
    decompose_burst_isi,
    generate_rayleigh_channel,
    get_pdp,
)
from config import SimulationConfig
from evaluation.metrics import (
    compute_ber,
    compute_mse,
    compute_papr_db,
    compute_ser,
    theoretical_64qam_awgn,
    theoretical_64qam_rayleigh,
    theoretical_lmmse_mse_rayleigh,
)
from receiver.channel_estimation import estimate_channel
from receiver.equalizers import EqualizerOutput, equalize_all, equalize_subcarriers
from receiver.ofdm_receiver import ofdm_demodulate
from transmitter.generate_bits import generate_bits
from transmitter.ofdm_transmitter import ofdm_modulate, serialize_burst
from transmitter.qam64 import BITS_PER_SYMBOL, demodulate_64qam, modulate_64qam

EQUALIZER_METHODS = ("no_eq", "zf", "lmmse_biased", "lmmse_unbiased")


@dataclass
class SystemTrace:
    """Gói dữ liệu vết tín hiệu đầy đủ qua toàn bộ 10 công đoạn của một burst OFDM."""

    snr_db: float
    n_fft: int
    n_cp: int
    channel_profile: str
    csi_mode: str
    num_symbols: int

    # Tín hiệu máy phát (kích thước theo symbol trong burst)
    bits_tx: np.ndarray            # (S, N*6)
    X_freq: np.ndarray             # (S, N)
    x_td: np.ndarray               # (S, N)
    x_cp: np.ndarray               # (S, N + N_CP)
    tx_stream: np.ndarray          # (S * (N + N_CP),)

    # Kênh truyền & tách thành phần ISI thực giữa các symbol liền kề
    pdp: np.ndarray                # (L,)
    h_taps: np.ndarray             # (L,)
    H_freq: np.ndarray             # (N,)
    H_hat: np.ndarray              # (N,)
    sigma_e2: float
    y_clean_frames: np.ndarray     # (S, N + N_CP)
    y_self_frames: np.ndarray      # (S, N + N_CP)
    y_isi_frames: np.ndarray       # (S, N + N_CP) - đuôi symbol trước tràn sang
    noise_frames: np.ndarray       # (S, N + N_CP)
    y_noisy_frames: np.ndarray     # (S, N + N_CP)

    # Tín hiệu máy thu & kết quả từng bộ cân bằng
    rx_cp_discarded: np.ndarray    # (S, N_CP)
    rx_no_cp: np.ndarray           # (S, N)
    Y_freq: np.ndarray             # (S, N)
    equalizer_outputs: Dict[str, EqualizerOutput]
    bits_rx: Dict[str, np.ndarray]
    sliced_symbols: Dict[str, np.ndarray]
    subcarrier_bit_errors: Dict[str, np.ndarray]  # (S, N) số bit sai trên từng sóng mang con

    # Thống kê nhanh trên burst
    papr_db: np.ndarray
    ber_summary: Dict[str, float]
    ser_summary: Dict[str, float]
    mse_summary: Dict[str, float]


@dataclass
class MonteCarloPoint:
    """Kết quả thống kê tại một điểm SNR trong phép quét Monte Carlo."""

    snr_db: float
    eb_n0_db: float
    total_frames: int
    total_bits: int
    ber: Dict[str, float]
    ser: Dict[str, float]
    mse: Dict[str, float]
    awgn_ber_sim: float
    awgn_ser_sim: float
    theory_mse_lmmse: float
    theory_ber_awgn: float
    theory_ser_awgn: float
    theory_ber_rayleigh: float
    theory_ser_rayleigh: float


@dataclass
class SweepResults:
    """Tập kết quả đầy đủ của phép quét SNR Monte Carlo."""

    channel_profile: str
    csi_mode: str
    n_fft: int
    n_cp: int
    points: List[MonteCarloPoint] = field(default_factory=list)

    @property
    def snr_db(self) -> np.ndarray:
        return np.array([p.snr_db for p in self.points], dtype=np.float64)

    def metric_array(self, metric_name: str, method: str) -> np.ndarray:
        return np.array([getattr(p, metric_name)[method] for p in self.points], dtype=np.float64)


def capture_system_trace(
    snr_db: float = 20.0,
    config: Optional[SimulationConfig] = None,
    channel_profile: Optional[str] = None,
    n_cp: Optional[int] = None,
    csi_mode: str = "perfect",
    num_symbols: Optional[int] = None,
    seed: int = 2026,
    h_taps_override: Optional[np.ndarray] = None,
) -> SystemTrace:
    """
    Chạy một burst gồm nhiều symbol OFDM liên tiếp qua toàn bộ hệ thống và ghi nhận đầy đủ
    trạng thái tín hiệu ở mọi điểm đo (như máy hiện sóng đa kênh).
    """
    cfg = config if config is not None else SimulationConfig()
    profile = channel_profile if channel_profile is not None else cfg.channel_profile
    cp_len = n_cp if n_cp is not None else cfg.n_cp
    n_sym = num_symbols if num_symbols is not None else cfg.probe_burst_symbols
    rng = np.random.default_rng(seed)

    # 1-2. Sinh bit và điều chế 64-QAM (Es = 1)
    bits_tx = generate_bits(n_sym, cfg.n_fft, cfg.bits_per_symbol, rng=rng)
    X_freq = modulate_64qam(bits_tx)

    # 3-4. IFFT, chèn Cyclic Prefix và ghép chuỗi liên tục nhiều symbol
    x_td, x_cp = ofdm_modulate(X_freq, n_cp=cp_len)
    tx_stream = serialize_burst(x_cp)

    # 5. Kênh Rayleigh đa đường (có tách riêng phần ISI tràn từ symbol trước)
    pdp = get_pdp(profile=profile, num_taps=cfg.num_taps, beta=cfg.pdp_decay_beta)
    if h_taps_override is not None:
        h_taps = np.asarray(h_taps_override, dtype=np.complex128).reshape(-1)
        H_freq = np.fft.fft(h_taps, n=cfg.n_fft)
    else:
        h_taps_2d, H_freq_2d = generate_rayleigh_channel(
            1, cfg.n_fft, pdp, rng=rng, ideal_awgn=(profile == "ideal_awgn")
        )
        h_taps, H_freq = h_taps_2d[0], H_freq_2d[0]

    y_clean_frames, y_self_frames, y_isi_frames = decompose_burst_isi(
        x_cp, h_taps, n_fft=cfg.n_fft, n_cp=cp_len
    )

    # 6. Cộng nhiễu AWGN hiệu chuẩn Parseval
    y_noisy_frames, noise_frames = add_awgn(y_clean_frames, snr_db=snr_db, n_fft=cfg.n_fft, rng=rng)

    # 7-8. Loại bỏ CP và thực hiện FFT
    rx_cp_discarded, rx_no_cp, Y_freq = ofdm_demodulate(
        y_noisy_frames, n_fft=cfg.n_fft, n_cp=cp_len, num_symbols=1
    )

    # 9. Ước lượng kênh CSI và chạy đồng thời cả 4 bộ cân bằng
    snr_linear = 10.0 ** (snr_db / 10.0)
    H_hat_2d, sigma_e2 = estimate_channel(
        H_freq[None, :], pdp=pdp, snr_linear=snr_linear, mode=csi_mode, rng=rng
    )
    H_hat = H_hat_2d[0]
    eq_outputs = equalize_all(Y_freq, H_hat[None, :], snr_linear=snr_linear, sigma_e2=sigma_e2)

    # 10. Giải điều chế 64-QAM và thống kê bản đồ lỗi theo từng sóng mang con
    bits_rx: Dict[str, np.ndarray] = {}
    sliced_syms: Dict[str, np.ndarray] = {}
    subcarrier_err: Dict[str, np.ndarray] = {}
    ber_sum: Dict[str, float] = {}
    ser_sum: Dict[str, float] = {}
    mse_sum: Dict[str, float] = {}

    bits_tx_grouped = bits_tx.reshape(n_sym, cfg.n_fft, BITS_PER_SYMBOL)
    for method, out in eq_outputs.items():
        b_hat, s_hat = demodulate_64qam(out.x_hat)
        bits_rx[method] = b_hat
        sliced_syms[method] = s_hat
        b_hat_grouped = b_hat.reshape(n_sym, cfg.n_fft, BITS_PER_SYMBOL)
        subcarrier_err[method] = np.sum(bits_tx_grouped != b_hat_grouped, axis=-1)
        ber_sum[method] = compute_ber(bits_tx, b_hat)
        ser_sum[method] = compute_ser(bits_tx, b_hat)
        mse_sum[method] = compute_mse(X_freq, out.x_hat)

    return SystemTrace(
        snr_db=snr_db,
        n_fft=cfg.n_fft,
        n_cp=cp_len,
        channel_profile=profile,
        csi_mode=csi_mode,
        num_symbols=n_sym,
        bits_tx=bits_tx,
        X_freq=X_freq,
        x_td=x_td,
        x_cp=x_cp,
        tx_stream=tx_stream,
        pdp=pdp,
        h_taps=h_taps,
        H_freq=H_freq,
        H_hat=H_hat,
        sigma_e2=sigma_e2,
        y_clean_frames=y_clean_frames,
        y_self_frames=y_self_frames,
        y_isi_frames=y_isi_frames,
        noise_frames=noise_frames,
        y_noisy_frames=y_noisy_frames,
        rx_cp_discarded=rx_cp_discarded,
        rx_no_cp=rx_no_cp,
        Y_freq=Y_freq,
        equalizer_outputs=eq_outputs,
        bits_rx=bits_rx,
        sliced_symbols=sliced_syms,
        subcarrier_bit_errors=subcarrier_err,
        papr_db=compute_papr_db(x_td),
        ber_summary=ber_sum,
        ser_summary=ser_sum,
        mse_summary=mse_sum,
    )


def run_monte_carlo_sweep(
    config: Optional[SimulationConfig] = None,
    snr_grid: Optional[Sequence[float]] = None,
    channel_profile: Optional[str] = None,
    n_cp: Optional[int] = None,
    csi_mode: str = "perfect",
    min_frames: Optional[int] = None,
    max_frames: Optional[int] = None,
    target_bit_errors: Optional[int] = None,
    seed: Optional[int] = None,
) -> SweepResults:
    """
    Thực hiện mô phỏng Monte Carlo thích nghi theo lưới SNR.
    Truyền mỗi lô (batch) khung OFDM vector hóa qua đầy đủ chuỗi Tx -> Channel -> Rx,
    dừng khi đạt >= min_frames VÀ (số bit lỗi của LMMSE Unbiased >= target_bit_errors hoặc đạt max_frames).
    """
    cfg = config if config is not None else SimulationConfig()
    grid = tuple(snr_grid) if snr_grid is not None else cfg.snr_db_grid
    profile = channel_profile if channel_profile is not None else cfg.channel_profile
    cp_len = n_cp if n_cp is not None else cfg.n_cp
    f_min = min_frames if min_frames is not None else cfg.min_frames
    f_max = max_frames if max_frames is not None else cfg.max_frames
    err_target = target_bit_errors if target_bit_errors is not None else cfg.target_bit_errors
    rng = np.random.default_rng(seed if seed is not None else cfg.seed)

    pdp = get_pdp(profile=profile, num_taps=cfg.num_taps, beta=cfg.pdp_decay_beta)
    snr_arr = np.array(grid, dtype=np.float64)

    # Tính trước toàn bộ các đường chuẩn lý thuyết (chính xác dạng đóng)
    mse_th_all = theoretical_lmmse_mse_rayleigh(snr_arr)
    ber_awgn_th, ser_awgn_th = theoretical_64qam_awgn(snr_arr)
    ber_ray_th, ser_ray_th = theoretical_64qam_rayleigh(snr_arr)

    results = SweepResults(
        channel_profile=profile,
        csi_mode=csi_mode,
        n_fft=cfg.n_fft,
        n_cp=cp_len,
    )

    eb_offset_db = 10.0 * np.log10(cfg.bits_per_symbol)  # +7.7815 dB cho 64-QAM

    for idx, snr_db in enumerate(grid):
        snr_linear = 10.0 ** (snr_db / 10.0)
        total_frames = 0
        total_bits = 0
        total_syms = 0

        bit_err_acc = {m: 0 for m in EQUALIZER_METHODS}
        sym_err_acc = {m: 0 for m in EQUALIZER_METHODS}
        sq_err_acc = {m: 0.0 for m in EQUALIZER_METHODS}
        awgn_bit_err = 0
        awgn_sym_err = 0

        while total_frames < f_max:
            n_batch = min(cfg.batch_frames, f_max - total_frames)

            # 1-4. Máy phát: Bit -> 64-QAM -> IFFT + CP (burst 2 symbol/khối để giữ ISI thật nếu N_CP < L-1)
            # Khi chạy theo lô khung độc lập có symbol tiền nhiệm ngẫu nhiên, ta ghép cặp 2 symbol liên tiếp
            # và đánh giá trên symbol thứ 2 (đảm bảo chịu đủ đuôi đa đường của symbol thứ 1 khi N_CP < L-1).
            bits_prev = generate_bits(n_batch, cfg.n_fft, cfg.bits_per_symbol, rng=rng)
            bits_curr = generate_bits(n_batch, cfg.n_fft, cfg.bits_per_symbol, rng=rng)
            X_prev = modulate_64qam(bits_prev)
            X_curr = modulate_64qam(bits_curr)

            _, x_cp_prev = ofdm_modulate(X_prev, n_cp=cp_len)
            _, x_cp_curr = ofdm_modulate(X_curr, n_cp=cp_len)
            tx_pair = np.concatenate([x_cp_prev, x_cp_curr], axis=-1)

            # 5. Kênh Rayleigh đa đường (chập tuyến tính trên chuỗi 2 symbol liên tiếp)
            h_taps, H_freq = generate_rayleigh_channel(
                n_batch, cfg.n_fft, pdp, rng=rng, ideal_awgn=(profile == "ideal_awgn")
            )
            y_pair_clean = apply_multipath_channel(tx_pair, h_taps)
            # Lấy phần ứng với symbol thứ 2 (đã gánh đầy đủ đuôi ISI từ symbol 1)
            sym_len = cfg.n_fft + cp_len
            y_curr_clean = y_pair_clean[:, sym_len:]

            # 6. Cộng nhiễu AWGN hiệu chuẩn Parseval
            y_curr_noisy, noise_curr = add_awgn(y_curr_clean, snr_db=snr_db, n_fft=cfg.n_fft, rng=rng)

            # 7-8. Gỡ CP và FFT
            _, _, Y_freq = ofdm_demodulate(y_curr_noisy, n_fft=cfg.n_fft, n_cp=cp_len, num_symbols=1)

            # Kênh AWGN đối chiếu (cùng X_curr và cùng nhiễu noise_curr, không fading)
            y_awgn_noisy = x_cp_curr + noise_curr
            _, _, Y_awgn = ofdm_demodulate(y_awgn_noisy, n_fft=cfg.n_fft, n_cp=cp_len, num_symbols=1)
            b_awgn_hat, _ = demodulate_64qam(Y_awgn)
            awgn_diff = bits_curr != b_awgn_hat
            awgn_bit_err += int(np.sum(awgn_diff))
            awgn_sym_err += int(np.sum(np.any(awgn_diff.reshape(n_batch, cfg.n_fft, BITS_PER_SYMBOL), axis=-1)))

            # 9-10. Ước lượng kênh + 4 bộ cân bằng + giải điều chế 64-QAM
            H_hat, sigma_e2 = estimate_channel(
                H_freq, pdp=pdp, snr_linear=snr_linear, mode=csi_mode, rng=rng
            )
            eq_outputs = equalize_all(Y_freq, H_hat, snr_linear=snr_linear, sigma_e2=sigma_e2)

            for method, out in eq_outputs.items():
                b_hat, _ = demodulate_64qam(out.x_hat)
                bit_diff = bits_curr != b_hat
                bit_err_acc[method] += int(np.sum(bit_diff))
                sym_err_acc[method] += int(
                    np.sum(np.any(bit_diff.reshape(n_batch, cfg.n_fft, BITS_PER_SYMBOL), axis=-1))
                )
                sq_err_acc[method] += float(np.sum(np.abs(X_curr - out.x_hat) ** 2))

            total_frames += n_batch
            total_syms += n_batch * cfg.n_fft
            total_bits += n_batch * cfg.n_fft * cfg.bits_per_symbol

            # Điều kiện dừng thích nghi: đã đủ min_frames và đủ số lỗi thống kê tin cậy
            if total_frames >= f_min and bit_err_acc["lmmse_unbiased"] >= err_target:
                break

        point = MonteCarloPoint(
            snr_db=float(snr_db),
            eb_n0_db=float(snr_db - eb_offset_db),
            total_frames=total_frames,
            total_bits=total_bits,
            ber={m: bit_err_acc[m] / total_bits for m in EQUALIZER_METHODS},
            ser={m: sym_err_acc[m] / total_syms for m in EQUALIZER_METHODS},
            mse={m: sq_err_acc[m] / total_syms for m in EQUALIZER_METHODS},
            awgn_ber_sim=awgn_bit_err / total_bits,
            awgn_ser_sim=awgn_sym_err / total_syms,
            theory_mse_lmmse=float(mse_th_all[idx]),
            theory_ber_awgn=float(ber_awgn_th[idx]),
            theory_ser_awgn=float(ser_awgn_th[idx]),
            theory_ber_rayleigh=float(ber_ray_th[idx]),
            theory_ser_rayleigh=float(ser_ray_th[idx]),
        )
        results.points.append(point)

    return results


def run_cp_interaction_sweep(
    config: Optional[SimulationConfig] = None,
    cp_lengths: Sequence[int] = (0, 3, 7, 16),
    snr_grid: Sequence[float] = (0.0, 6.0, 12.0, 18.0, 24.0, 30.0, 36.0, 40.0),
    num_frames: int = 2000,
) -> Dict[int, SweepResults]:
    """
    Thí nghiệm tương tác CP vs Độ trải trễ đa đường (L=8 -> ngưỡng lý thuyết L-1 = 7):
    Chứng minh sàn lỗi ISI/ICI khi N_CP < 7 và triệt hoàn toàn ISI khi N_CP >= 7.
    """
    cfg = config if config is not None else SimulationConfig()
    out: Dict[int, SweepResults] = {}
    for idx, cp_len in enumerate(cp_lengths):
        out[cp_len] = run_monte_carlo_sweep(
            config=cfg,
            snr_grid=snr_grid,
            channel_profile="exp_L8",
            n_cp=cp_len,
            csi_mode="perfect",
            min_frames=num_frames,
            max_frames=num_frames,
            seed=cfg.seed + 100 + idx,
        )
    return out


def run_csi_channel_interaction_sweep(
    config: Optional[SimulationConfig] = None,
    snr_grid: Sequence[float] = (0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0),
    num_frames: int = 2500,
) -> Dict[str, SweepResults]:
    """
    Thí nghiệm tương tác cấu hình kênh (L=3 đề cương nhóm vs L=8 chuẩn) và ước lượng kênh
    (Perfect CSI vs Pilot LS vs Pilot LMMSE) để thấy ưu thế thực tế của lọc LMMSE khi CSI có nhiễu.
    """
    cfg = config if config is not None else SimulationConfig()
    scenarios = {
        "L8_perfect": ("exp_L8", "perfect", 16),
        "L3_perfect": ("brief_L3", "perfect", 16),
        "L8_pilot_ls": ("exp_L8", "pilot_ls", 16),
        "L8_pilot_lmmse": ("exp_L8", "pilot_lmmse", 16),
    }
    out: Dict[str, SweepResults] = {}
    for idx, (label, (profile, csi, cp_len)) in enumerate(scenarios.items()):
        out[label] = run_monte_carlo_sweep(
            config=cfg,
            snr_grid=snr_grid,
            channel_profile=profile,
            n_cp=cp_len,
            csi_mode=csi,
            min_frames=num_frames,
            max_frames=num_frames,
            seed=cfg.seed + 300 + idx,
        )
    return out
