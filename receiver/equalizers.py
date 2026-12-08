"""
Ngân hàng bộ cân bằng kênh miền tần số (1-tap Frequency-Domain Equalizer Bank).

Hỗ trợ đồng thời 4 chế độ để so sánh trực tiếp tương tác giữa kênh fading và bộ cân bằng:
1. 'no_eq': Không cân bằng (X_hat = Y) -> thấy rõ chòm sao bị xoay pha và méo biên độ hoàn toàn.
2. 'zf': Zero-Forcing G_ZF[k] = H*[k] / |H[k]|^2 -> đảo ngược kênh hoàn toàn nhưng khuếch đại nhiễu
   cực mạnh tại các sóng mang con rơi vào hố fading sâu (|H[k]| -> 0).
3. 'lmmse_biased': LMMSE chuẩn (tối thiểu hóa MSE) G_LMMSE[k] = H*[k] / (|H[k]|^2 + sigma_e^2 + 1/gamma)
   -> kiềm chế khuếch đại nhiễu nhưng gây co cụm biên độ alpha[k] < 1 cho vòng ngoài +/-7 của 64-QAM.
4. 'lmmse_unbiased': LMMSE khử độ lệch X_U[k] = X_LMMSE[k] / alpha[k] -> đưa chòm sao về đúng lưới
   quyết định cứng 64-QAM (lưu ý: với Perfect CSI trên sóng mang con rời rạc, chia cho alpha[k]
   sẽ triệt tiêu mẫu số về mặt đại số, trùng quyết định cứng với ZF nhưng khác bản chất ở Imperfect CSI).
"""

from dataclasses import dataclass
from typing import Dict
import numpy as np

EPS_DENOM = 1e-15


@dataclass
class EqualizerOutput:
    """Kết quả đầu ra đầy đủ của một bộ cân bằng kênh để phân tích cả dạng sóng và thống kê."""

    method: str
    x_hat: np.ndarray  # Ký hiệu 64-QAM sau cân bằng
    gain: np.ndarray   # Hệ số khuếch đại cân bằng G[k] trên từng sóng mang con
    alpha: np.ndarray  # Hệ số suy giảm tín hiệu hiệu dụng alpha[k] = G[k] * H_hat[k]


def equalize_subcarriers(
    Y_freq: np.ndarray,
    H_hat: np.ndarray,
    snr_linear: float,
    method: str = "lmmse_unbiased",
    sigma_e2: float = 0.0,
) -> EqualizerOutput:
    """
    Thực hiện cân bằng kênh một nhánh (one-tap) trên từng sóng mang con OFDM.

    Tham số:
        Y_freq: Tín hiệu miền tần số sau FFT kích thước (..., N).
        H_hat: Đáp ứng kênh (hoàn hảo hoặc ước lượng) cùng kích thước hoặc có thể broadcast với Y_freq.
        snr_linear: Tỷ số tín hiệu trên nhiễu tuyến tính gamma = Es / N0 (với Es = 1).
        method: Một trong {'no_eq', 'zf', 'lmmse_biased', 'lmmse_unbiased'}.
        sigma_e2: Phương sai sai số ước lượng kênh (0.0 khi Perfect CSI, >0 khi Robust LMMSE).

    Trả về:
        EqualizerOutput gồm ký hiệu khôi phục x_hat, hệ số lọc gain G[k], và hệ số co alpha[k].
    """
    Y = np.asarray(Y_freq, dtype=np.complex128)
    H = np.asarray(H_hat, dtype=np.complex128)
    H_mag2 = np.abs(H) ** 2

    if method == "no_eq":
        gain = np.ones_like(H, dtype=np.complex128)
        alpha = H.copy()
        return EqualizerOutput(method=method, x_hat=Y.copy(), gain=gain, alpha=alpha)

    if method == "zf":
        # Đảo ngược hoàn toàn kênh truyền; cộng EPS_DENOM cực nhỏ chỉ để tránh chia 0 tuyệt đối
        gain = np.conj(H) / (H_mag2 + EPS_DENOM)
        alpha = np.ones_like(H, dtype=np.float64)
        return EqualizerOutput(method=method, x_hat=gain * Y, gain=gain, alpha=alpha)

    noise_reg = (1.0 / snr_linear) + sigma_e2
    gain_lmmse = np.conj(H) / (H_mag2 + noise_reg)
    alpha_lmmse = H_mag2 / (H_mag2 + noise_reg)  # Thuộc khoảng (0, 1)

    if method == "lmmse_biased":
        return EqualizerOutput(
            method=method,
            x_hat=gain_lmmse * Y,
            gain=gain_lmmse,
            alpha=alpha_lmmse,
        )

    if method == "lmmse_unbiased":
        # Với Imperfect CSI (sigma_e2 > 0), dùng hệ số khử lệch ổn định có ràng buộc tránh nổ biên độ
        if sigma_e2 > 0.0:
            # Trung bình hóa alpha theo khung hoặc tránh chia cho alpha gần 0 khi H_hat bị nhiễu nặng
            alpha_safe = np.maximum(alpha_lmmse, 1e-6)
            # Khi có sai số CSI, ước lượng công suất kênh hiệu dụng E{|H|^2 | H_hat}
            gain_eff = gain_lmmse / alpha_safe
            return EqualizerOutput(
                method=method,
                x_hat=gain_eff * Y,
                gain=gain_eff,
                alpha=alpha_lmmse,
            )
        # Perfect CSI: chia đúng theo từng sóng mang con alpha[k] = |H[k]|^2 / (|H[k]|^2 + 1/gamma)
        gain_unbiased = gain_lmmse / np.maximum(alpha_lmmse, EPS_DENOM)
        return EqualizerOutput(
            method=method,
            x_hat=gain_unbiased * Y,
            gain=gain_unbiased,
            alpha=alpha_lmmse,
        )

    raise ValueError(f"Phương pháp cân bằng không hợp lệ: '{method}'.")


def equalize_all(
    Y_freq: np.ndarray,
    H_hat: np.ndarray,
    snr_linear: float,
    sigma_e2: float = 0.0,
) -> Dict[str, EqualizerOutput]:
    """Chạy đồng thời cả 4 bộ cân bằng trên cùng một dữ liệu thu Y[k] để so sánh công bằng."""
    methods = ("no_eq", "zf", "lmmse_biased", "lmmse_unbiased")
    return {
        m: equalize_subcarriers(Y_freq, H_hat, snr_linear, method=m, sigma_e2=sigma_e2)
        for m in methods
    }
