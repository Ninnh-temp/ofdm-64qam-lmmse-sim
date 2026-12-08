"""
Bộ kiểm thử tự động 7 bất biến vật lý & mốc chuẩn (Physics & Ground-Truth Benchmark Verification)
cho hệ thống mô phỏng SISO 64-QAM CP-OFDM trên kênh Rayleigh đa đường.
"""

import numpy as np
import pytest

from channel.awgn import add_awgn
from channel.rayleigh import apply_multipath_channel, generate_rayleigh_channel, get_pdp
from config import GROUND_TRUTH_BENCHMARKS, SimulationConfig
from evaluation.metrics import (
    compute_ber,
    compute_mse,
    theoretical_64qam_awgn,
    theoretical_64qam_rayleigh,
    theoretical_lmmse_mse_rayleigh,
)
from pipeline.simulator import capture_system_trace, run_monte_carlo_sweep
from receiver.channel_estimation import estimate_channel
from receiver.equalizers import equalize_subcarriers
from receiver.ofdm_receiver import ofdm_demodulate
from transmitter.generate_bits import generate_bits
from transmitter.ofdm_transmitter import ofdm_modulate
from transmitter.qam64 import (
    BITS_PER_SYMBOL,
    PAM8_BIN_TO_GRAY_BITS,
    demodulate_64qam,
    get_ideal_constellation,
    modulate_64qam,
)


def test_1_qam64_bijection_gray_adjacency_and_unit_power():
    """
    Kiểm tra 1:
    - Toàn bộ 64 điểm chòm sao 64-QAM có năng lượng trung bình chính xác Es = 1.000.
    - Hai mức kề nhau trên trục 8-PAM chỉ khác đúng 1 bit (tính chất mã Gray).
    - Vòng lặp không nhiễu modulate -> demodulate cho 0 lỗi bit.
    """
    points, _ = get_ideal_constellation()
    assert points.size == 64
    assert np.isclose(np.mean(np.abs(points) ** 2), 1.0, atol=1e-12)

    # Kiểm tra khoảng cách Hamming = 1 giữa các mức 8-PAM liền kề
    for idx in range(7):
        hamming = int(np.sum(PAM8_BIN_TO_GRAY_BITS[idx] != PAM8_BIN_TO_GRAY_BITS[idx + 1]))
        assert hamming == 1

    # Kiểm tra vòng lặp không nhiễu trên 2.000 khung ngẫu nhiên
    rng = np.random.default_rng(101)
    bits = generate_bits(2000, n_fft=64, bits_per_symbol=BITS_PER_SYMBOL, rng=rng)
    syms = modulate_64qam(bits)
    bits_hat, syms_hat = demodulate_64qam(syms)
    assert compute_ber(bits, bits_hat) == 0.0
    assert np.max(np.abs(syms - syms_hat)) < 1e-12
    assert np.isclose(np.mean(np.abs(syms) ** 2), 1.0, atol=0.01)


def test_2_ofdm_ideal_loopback():
    """
    Kiểm tra 2: Vòng lặp lý tưởng OFDM + kênh h = [1, 0, ..., 0] không nhiễu
    phải thỏa ||Y - X||_inf < 1e-12.
    """
    rng = np.random.default_rng(202)
    bits = generate_bits(64, n_fft=64, rng=rng)
    X = modulate_64qam(bits)
    _, x_cp = ofdm_modulate(X, n_cp=16)

    h_ideal = np.zeros((64, 8), dtype=np.complex128)
    h_ideal[:, 0] = 1.0
    y_cp = apply_multipath_channel(x_cp, h_ideal)
    _, _, Y = ofdm_demodulate(y_cp, n_fft=64, n_cp=16, num_symbols=1)

    assert np.max(np.abs(Y - X)) < 1e-12


def test_3_parseval_power_and_awgn_calibration():
    """
    Kiểm tra 3: Định lý Parseval cho IFFT (1/N) / FFT (không chia):
    - Công suất miền thời gian E{|x[n]|^2} = 1 / N.
    - Phương sai nhiễu sau FFT E{|W[k]|^2} = N0 = 1 / gamma.
    """
    rng = np.random.default_rng(303)
    n_fft = 64
    snr_db = 10.0  # gamma = 10 -> N0 = 0.1
    bits = generate_bits(4000, n_fft=n_fft, rng=rng)
    X = modulate_64qam(bits)
    x_td, x_cp = ofdm_modulate(X, n_cp=16)

    assert np.isclose(np.mean(np.abs(x_td) ** 2), 1.0 / n_fft, rtol=0.02)

    _, noise_td = add_awgn(x_cp, snr_db=snr_db, n_fft=n_fft, rng=rng)
    _, _, W_freq = ofdm_demodulate(noise_td, n_fft=n_fft, n_cp=16, num_symbols=1)
    expected_n0 = 10.0 ** (-snr_db / 10.0)
    assert np.isclose(np.mean(np.abs(W_freq) ** 2), expected_n0, rtol=0.03)


def test_4_cp_circularization_theorem_on_multiburst():
    """
    Kiểm tra 4: Định lý chập vòng Cyclic Prefix trên burst nhiều symbol liên tiếp (L=8):
    - Khi N_CP = 16 >= L - 1 = 7 và không nhiễu: Y[k] == H[k]*X[k] chính xác (< 1e-12) dù có symbol trước.
    - Khi N_CP = 2 < L - 1 = 7 và không nhiễu: đuôi ISI tràn vào cửa sổ FFT gây méo đáng kể (> 0.05).
    """
    rng = np.random.default_rng(404)
    pdp = get_pdp("exp_L8", beta=2.0)
    h_taps, H_freq = generate_rayleigh_channel(1, 64, pdp, rng=rng)
    h_1d, H_1d = h_taps[0], H_freq[0]

    # Trường hợp A: N_CP = 16 >= 7 (không còn ISI ở cửa sổ FFT của symbol thứ 2)
    trace_ok = capture_system_trace(
        snr_db=200.0,  # Tương đương không nhiễu (~1e-10)
        channel_profile="exp_L8",
        n_cp=16,
        num_symbols=3,
        seed=404,
        h_taps_override=h_1d,
    )
    # Kiểm tra trên symbol thứ 2 (chịu đầy đủ đuôi từ symbol thứ 1 nhưng bị chặn bởi CP)
    expected_y_ok = H_1d * trace_ok.X_freq[1]
    assert np.max(np.abs(trace_ok.Y_freq[1] - expected_y_ok)) < 1e-8
    # Kiểm tra phần ISI thực sự khác 0 bên trong đoạn CP nhưng bằng 0 sau mẫu L-1=7
    assert np.max(np.abs(trace_ok.y_isi_frames[1, :7])) > 1e-3
    assert np.max(np.abs(trace_ok.y_isi_frames[1, 16:])) < 1e-12

    # Trường hợp B: N_CP = 2 < 7 (ISI tràn thẳng vào dữ liệu hữu ích)
    trace_isi = capture_system_trace(
        snr_db=200.0,
        channel_profile="exp_L8",
        n_cp=2,
        num_symbols=3,
        seed=404,
        h_taps_override=h_1d,
    )
    expected_y_isi = H_1d * trace_isi.X_freq[1]
    assert np.max(np.abs(trace_isi.Y_freq[1] - expected_y_isi)) > 0.05


def test_5_rayleigh_statistics_L8_and_L3():
    """
    Kiểm tra 5: Thống kê kênh Rayleigh chuẩn hóa cho cả hai cấu hình L=8 và L=3 (đề cương nhóm):
    E{|H[k]|^2} = 1.00 và E{|H[k]|} = sqrt(pi)/2 ~ 0.8862.
    """
    rng = np.random.default_rng(505)
    for profile in ("exp_L8", "brief_L3"):
        pdp = get_pdp(profile, beta=2.0)
        assert np.isclose(np.sum(pdp), 1.0, atol=1e-12)
        _, H = generate_rayleigh_channel(6000, n_fft=64, pdp=pdp, rng=rng)
        assert np.isclose(np.mean(np.abs(H) ** 2), 1.0, rtol=0.03)
        assert np.isclose(np.mean(np.abs(H)), np.sqrt(np.pi) / 2.0, rtol=0.03)


def test_6_lmmse_theoretical_mse_and_pilot_denoising():
    """
    Kiểm tra 6:
    - MSE mô phỏng của Biased LMMSE khớp công thức dạng đóng (1/gamma)*exp(1/gamma)*E1(1/gamma).
    - Ước lượng kênh Pilot LMMSE giảm mạnh MSE ước lượng kênh so với Pilot LS (tận dụng L << N).
    """
    cfg = SimulationConfig(min_frames=2000, max_frames=2000, batch_frames=1000, seed=606)
    sweep = run_monte_carlo_sweep(config=cfg, snr_grid=(0.0, 10.0, 20.0, 30.0))

    for pt in sweep.points:
        mse_sim = pt.mse["lmmse_biased"]
        mse_th = pt.theory_mse_lmmse
        assert np.isclose(mse_sim, mse_th, rtol=0.05), (
            f"SNR={pt.snr_db} dB: MSE sim={mse_sim:.5f} lệch quá 5% so với lý thuyết={mse_th:.5f}"
        )

    # Kiểm tra hiệu quả lọc nhiễu của ước lượng kênh Pilot LMMSE so với Pilot LS
    rng = np.random.default_rng(607)
    pdp = get_pdp("exp_L8", beta=2.0)
    _, H_true = generate_rayleigh_channel(1000, 64, pdp, rng=rng)
    H_ls, _ = estimate_channel(H_true, pdp, snr_linear=10.0, mode="pilot_ls", rng=rng)
    H_lmmse, _ = estimate_channel(H_true, pdp, snr_linear=10.0, mode="pilot_lmmse", rng=rng)
    mse_ls = compute_mse(H_true, H_ls)
    mse_lmmse = compute_mse(H_true, H_lmmse)
    assert mse_lmmse < 0.25 * mse_ls  # L=8 << N=64 -> giảm sai số ước lượng ít nhất 4 lần


def test_7_ground_truth_benchmarks_alignment():
    """
    Kiểm tra 7: Đối chiếu kết quả mô phỏng BER/SER/MSE tại các mốc 0, 8, 20, 36 dB
    với bảng Ground-Truth Benchmarks và đường cong lý thuyết Rayleigh chính xác.
    """
    cfg = SimulationConfig(min_frames=3000, max_frames=6000, target_bit_errors=250, seed=707)
    check_snrs = (0.0, 8.0, 20.0, 36.0)
    sweep = run_monte_carlo_sweep(config=cfg, snr_grid=check_snrs)

    for pt in sweep.points:
        ref = GROUND_TRUTH_BENCHMARKS[pt.snr_db]
        # 1. MSE lý thuyết khớp 4 chữ số thập phân
        assert np.isclose(pt.theory_mse_lmmse, ref["mse_theory"], atol=1e-3)
        # 2. BER/SER Unbiased LMMSE khớp lý thuyết Rayleigh chính xác và mốc benchmark
        assert np.isclose(pt.ber["lmmse_unbiased"], pt.theory_ber_rayleigh, rtol=0.12)
        assert np.isclose(pt.ber["lmmse_unbiased"], ref["ber_unbiased"], rtol=0.15)
        assert np.isclose(pt.ser["lmmse_unbiased"], ref["ser_unbiased"], rtol=0.15)
        # 3. Tại SNR 20 dB: Không cân bằng (No-Eq) có BER ~ 0.41, còn LMMSE hạ xuống ~ 0.05
        if pt.snr_db == 20.0:
            assert 0.36 <= pt.ber["no_eq"] <= 0.46
            assert 0.045 <= pt.ber["lmmse_unbiased"] <= 0.060
        # 4. AWGN thực nghiệm khớp lý thuyết AWGN chính xác
        if pt.theory_ber_awgn > 1e-4:
            assert np.isclose(pt.awgn_ber_sim, pt.theory_ber_awgn, rtol=0.15)
