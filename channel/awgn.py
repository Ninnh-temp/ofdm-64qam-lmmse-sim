"""
Bộ cộng nhiễu trắng Gauss phức (AWGN) hiệu chuẩn chính xác theo định lý Parseval cho OFDM.

Vì máy phát dùng IFFT (chia N) và máy thu dùng FFT (không chia N):
- Công suất miền thời gian mỗi mẫu là E{|x[n]|^2} = Es / N = 1 / N.
- Để phương sai nhiễu sau FFT trên mỗi sóng mang con đúng bằng N0 = 1 / gamma,
  nhiễu miền thời gian w[n] bắt buộc phải có phương sai N0 / N:
      w[n] = sqrt(N0 / (2 * N)) * (n_I[n] + j * n_Q[n]),  n_I, n_Q ~ N(0, 1).
"""

from typing import Optional, Tuple
import numpy as np


def add_awgn(
    signal_td: np.ndarray,
    snr_db: float,
    n_fft: int = 64,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cộng nhiễu trắng Gauss phức đã hiệu chuẩn Parseval vào tín hiệu miền thời gian.

    Tham số:
        signal_td: Tín hiệu phức miền thời gian sau kênh truyền (kích thước bất kỳ).
        snr_db: Tỷ số tín hiệu trên nhiễu Es/N0 theo đơn vị dB.
        n_fft: Kích thước FFT của hệ thống OFDM để quy đổi công suất miền thời gian <-> tần số.
        rng: Bộ sinh số ngẫu nhiên NumPy.

    Trả về:
        noisy_signal: Tín hiệu thu y[n] = signal_td + w[n].
        noise_td: Hiện thực nhiễu w[n] đã cộng (lưu lại để phục vụ vẽ dạng sóng & kiểm chứng).
    """
    sig = np.asarray(signal_td, dtype=np.complex128)
    generator = rng if rng is not None else np.random.default_rng()

    snr_linear = 10.0 ** (snr_db / 10.0)
    n0 = 1.0 / snr_linear  # Với chuẩn hóa Es = 1
    sigma_per_dim = np.sqrt(n0 / (2.0 * n_fft))

    noise_real = generator.standard_normal(sig.shape) * sigma_per_dim
    noise_imag = generator.standard_normal(sig.shape) * sigma_per_dim
    noise_td = noise_real + 1j * noise_imag

    return sig + noise_td, noise_td
