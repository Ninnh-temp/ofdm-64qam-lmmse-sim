"""
Các chỉ số đánh giá hiệu năng thực nghiệm (BER, SER, MSE, PAPR, PSD) và công thức lý thuyết
chính xác cho 64-QAM OFDM trên kênh AWGN và kênh Rayleigh đa đường.
"""

from typing import Tuple
import numpy as np
from scipy.integrate import quad
from scipy.signal import welch
from scipy.special import erfc, exp1

from transmitter.qam64 import (
    BITS_PER_SYMBOL,
    NORM_FACTOR,
    PAM8_BIN_TO_GRAY_BITS,
    PAM8_LEVELS_NORM,
    SLICING_THRESHOLDS,
)


def _q_func(x: np.ndarray | float) -> np.ndarray | float:
    """Hàm Q chuẩn: Q(x) = 0.5 * erfc(x / sqrt(2))."""
    return 0.5 * erfc(np.asarray(x, dtype=np.float64) / np.sqrt(2.0))


def compute_ber(bits_tx: np.ndarray, bits_rx: np.ndarray) -> float:
    """Tính tỷ lệ lỗi bit BER = N_bit_loi / N_bit_truyen."""
    return float(np.mean(np.asarray(bits_tx) != np.asarray(bits_rx)))


def compute_ser(bits_tx: np.ndarray, bits_rx: np.ndarray, bits_per_symbol: int = BITS_PER_SYMBOL) -> float:
    """
    Tính tỷ lệ lỗi ký hiệu SER = N_symbol_loi / N_symbol_truyen.
    Một ký hiệu 64-QAM được tính là lỗi nếu có ít nhất 1 trong 6 bit của nó bị sai.
    """
    tx = np.asarray(bits_tx).reshape(-1, bits_per_symbol)
    rx = np.asarray(bits_rx).reshape(-1, bits_per_symbol)
    symbol_errors = np.any(tx != rx, axis=-1)
    return float(np.mean(symbol_errors))


def compute_mse(x_true: np.ndarray, x_hat: np.ndarray) -> float:
    """Tính sai số bình phương trung bình MSE = E{|X[k] - X_hat[k]|^2}."""
    diff = np.asarray(x_true, dtype=np.complex128) - np.asarray(x_hat, dtype=np.complex128)
    return float(np.mean(np.abs(diff) ** 2))


def compute_papr_db(time_symbols: np.ndarray) -> np.ndarray:
    """
    Tính tỷ số công suất đỉnh trên công suất trung bình PAPR (dB) cho từng symbol OFDM:
        PAPR_dB = 10 * log10(max_n |x[n]|^2 / mean_n |x[n]|^2).
    """
    power = np.abs(np.asarray(time_symbols, dtype=np.complex128)) ** 2
    peak = np.max(power, axis=-1)
    avg = np.mean(power, axis=-1)
    return 10.0 * np.log10(peak / np.maximum(avg, 1e-30))


def compute_psd_welch(signal_stream: np.ndarray, nperseg: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """
    Ước lượng mật độ phổ công suất (PSD) bằng phương pháp Welch cho tín hiệu băng gốc phức.

    Trả về:
        freqs: Tần số chuẩn hóa thuộc [-0.5, 0.5) (đã fftshift).
        psd_db: Mật độ phổ công suất tính theo dB/Hz (chuẩn hóa về đỉnh 0 dB).
    """
    sig = np.asarray(signal_stream, dtype=np.complex128).reshape(-1)
    seg = min(nperseg, sig.size)
    freqs, psd = welch(sig, fs=1.0, nperseg=seg, return_onesided=False)
    freqs_shift = np.fft.fftshift(freqs)
    psd_shift = np.fft.fftshift(psd)
    psd_db = 10.0 * np.log10(np.maximum(psd_shift, 1e-20))
    return freqs_shift, psd_db


def theoretical_lmmse_mse_rayleigh(snr_db: np.ndarray | float) -> np.ndarray:
    """
    Công thức dạng đóng cho MSE trung bình của bộ cân bằng LMMSE chuẩn trên kênh Rayleigh:
        MSE_LMMSE(gamma) = E[1 / (1 + gamma * |H|^2)] = (1 / gamma) * exp(1 / gamma) * E1(1 / gamma).
    """
    snr_arr = np.atleast_1d(np.asarray(snr_db, dtype=np.float64))
    gamma = 10.0 ** (snr_arr / 10.0)
    x = 1.0 / gamma
    return x * np.exp(x) * exp1(x)


# Tiền tính ma trận khoảng cách Hamming (8 x 8) giữa các mức 8-PAM theo đúng bảng Gray của máy phát
_HAMMING_8PAM = np.sum(
    PAM8_BIN_TO_GRAY_BITS[:, None, :] != PAM8_BIN_TO_GRAY_BITS[None, :, :], axis=-1
).astype(np.float64)


def _exact_64qam_awgn_scalar(gamma: float) -> Tuple[float, float]:
    """
    Tính chính xác tuyệt đối (không xấp xỉ SNR cao) SER và BER của 64-QAM mã Gray trên kênh AWGN
    tại mức SNR tuyến tính gamma = Es / N0 bằng tích phân xác suất chuyển mức trên trục 8-PAM.
    """
    sigma = np.sqrt(1.0 / (2.0 * gamma))
    # Biên khoảng quyết định trên trục thực I (gồm -inf, 7 ngưỡng, +inf)
    edges = np.concatenate(([-np.inf], SLICING_THRESHOLDS, [np.inf]))

    # Tính ma trận xác suất chuyển P(quyết định mức j | phát mức i) cho 8-PAM
    # P(j | i) = Phi((edge_{j+1} - mu_i)/sigma) - Phi((edge_j - mu_i)/sigma)
    # Với Phi(u) = 0.5 * erfc(-u / sqrt(2))
    mu = PAM8_LEVELS_NORM[:, None]  # (8, 1)
    cdf_edges = 0.5 * erfc(-(edges[None, :] - mu) / (sigma * np.sqrt(2.0)))  # (8, 9)
    trans_prob = np.diff(cdf_edges, axis=1)  # (8, 8)

    # Xác suất lỗi ký hiệu trên 1 trục 8-PAM và trên chòm sao 64-QAM 2 chiều độc lập
    p_correct_1d = float(np.mean(np.diag(trans_prob)))
    ser_2d = 1.0 - p_correct_1d ** 2

    # BER chính xác: trung bình số bit sai trên 3 bit của 1 trục (đối xứng cho cả nhánh I và Q)
    ber_exact = float(np.sum(trans_prob * _HAMMING_8PAM) / (8.0 * 3.0))
    return ber_exact, ser_2d


def theoretical_64qam_awgn(snr_db: np.ndarray | float) -> Tuple[np.ndarray, np.ndarray]:
    """Trả về (BER_AWGN, SER_AWGN) lý thuyết chính xác cho 64-QAM mã Gray."""
    snr_arr = np.atleast_1d(np.asarray(snr_db, dtype=np.float64))
    gamma_arr = 10.0 ** (snr_arr / 10.0)
    ber_out = np.zeros_like(gamma_arr)
    ser_out = np.zeros_like(gamma_arr)
    for idx, gamma in enumerate(gamma_arr):
        ber_out[idx], ser_out[idx] = _exact_64qam_awgn_scalar(float(gamma))
    return ber_out, ser_out


def theoretical_64qam_rayleigh(snr_db: np.ndarray | float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tính chính xác (BER_Rayleigh, SER_Rayleigh) lý thuyết cho 64-QAM trên kênh Rayleigh Perfect CSI
    bằng tích phân kỳ vọng trên biến công suất fading Z = |H[k]|^2 ~ Exp(1):
        P_Rayleigh(gamma) = int_0^inf P_AWGN(gamma * z) * exp(-z) dz.
    """
    snr_arr = np.atleast_1d(np.asarray(snr_db, dtype=np.float64))
    gamma_arr = 10.0 ** (snr_arr / 10.0)
    ber_out = np.zeros_like(gamma_arr)
    ser_out = np.zeros_like(gamma_arr)

    for idx, gamma in enumerate(gamma_arr):
        g = float(gamma)
        # Đổi biến u = exp(-z) -> z = -ln(u), u thuộc (0, 1] giúp tích phân số hội tụ cực nhanh & chính xác
        ber_val, _ = quad(
            lambda u: _exact_64qam_awgn_scalar(g * (-np.log(u)))[0],
            1e-12,
            1.0 - 1e-12,
            epsabs=1e-9,
            epsrel=1e-7,
            limit=120,
        )
        ser_val, _ = quad(
            lambda u: _exact_64qam_awgn_scalar(g * (-np.log(u)))[1],
            1e-12,
            1.0 - 1e-12,
            epsabs=1e-9,
            epsrel=1e-7,
            limit=120,
        )
        ber_out[idx] = ber_val
        ser_out[idx] = ser_val

    return ber_out, ser_out
