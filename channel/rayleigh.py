"""
Mô hình kênh truyền Rayleigh đa đường (Multipath Rayleigh Fading Channel) dạng Block Fading.

Hỗ trợ các cấu hình kênh chuẩn:
- 'exp_L8': 8 đường đa đường (L=8) có Power Delay Profile (PDP) suy giảm hàm mũ beta=2.0 (chuẩn benchmark).
- 'brief_L3': 3 đường đa đường h = [h0, h1, h2] theo đặc tả nhóm, tổng công suất chuẩn hóa = 1.
- 'flat_L1': Kênh Rayleigh phẳng 1 đường (L=1) để đối chiếu hiện tượng chọn lọc tần số.
- 'ideal_awgn': Kênh lý tưởng h = [1] không fading để đối chiếu cận dưới AWGN.
"""

from typing import Optional, Tuple
import numpy as np


def get_pdp(profile: str = "exp_L8", num_taps: int = 8, beta: float = 2.0) -> np.ndarray:
    """
    Tính phân bố công suất theo độ trễ (Power Delay Profile - PDP) đã chuẩn hóa sum(p_l) = 1.

    Tham số:
        profile: Tên cấu hình kênh ('exp_L8', 'brief_L3', 'flat_L1', 'ideal_awgn', hoặc 'exp_custom').
        num_taps: Số tap L (chỉ dùng cho 'exp_custom' hoặc mặc định của 'exp_L8').
        beta: Hằng số suy giảm hàm mũ exp(-l / beta).

    Trả về:
        Mảng float64 độ dài L thỏa mãn sum(pdp) == 1.0.
    """
    if profile == "exp_L8":
        l_idx = np.arange(8, dtype=np.float64)
        raw = np.exp(-l_idx / beta)
        return raw / np.sum(raw)
    if profile == "brief_L3":
        # Mô hình 3 đường h = [h0, h1, h2] theo đề cương nhóm với suy giảm trễ thực tế
        l_idx = np.arange(3, dtype=np.float64)
        raw = np.exp(-l_idx / beta)
        return raw / np.sum(raw)
    if profile in ("flat_L1", "ideal_awgn"):
        return np.array([1.0], dtype=np.float64)
    if profile == "exp_custom":
        l_idx = np.arange(num_taps, dtype=np.float64)
        raw = np.exp(-l_idx / beta)
        return raw / np.sum(raw)
    raise ValueError(f"Cấu hình kênh không hợp lệ: '{profile}'.")


def generate_rayleigh_channel(
    num_blocks: int,
    n_fft: int,
    pdp: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    ideal_awgn: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sinh đáp ứng xung miền thời gian h[l] và đáp ứng tần số H[k] = FFT(h, N).

    Vì h_l ~ CN(0, p_l) độc lập và sum(p_l) = 1, mọi sóng mang con đều tuân theo
    phân bố H[k] ~ CN(0, 1) với E{|H[k]|^2} = 1 và biên độ |H[k]| có phân bố Rayleigh.

    Tham số:
        num_blocks: Số hiện thực kênh độc lập cần sinh.
        n_fft: Số sóng mang con N để tính H[k] = FFT(h, N).
        pdp: Mảng công suất các đường đa đường độ dài L.
        rng: Bộ sinh số ngẫu nhiên NumPy.
        ideal_awgn: Nếu True, trả về kênh lý tưởng h = [1] và H[k] = 1 trên mọi sóng mang.

    Trả về:
        h_taps: Mảng complex128 kích thước (num_blocks, L).
        H_freq: Mảng complex128 kích thước (num_blocks, n_fft).
    """
    pdp_arr = np.asarray(pdp, dtype=np.float64)
    num_taps = pdp_arr.size

    if ideal_awgn:
        h_taps = np.zeros((num_blocks, num_taps), dtype=np.complex128)
        h_taps[:, 0] = 1.0 + 0.0j
        H_freq = np.ones((num_blocks, n_fft), dtype=np.complex128)
        return h_taps, H_freq

    generator = rng if rng is not None else np.random.default_rng()
    # Mỗi thành phần thực và ảo có phương sai p_l / 2 để tổng công suất phức bằng p_l
    std_per_dim = np.sqrt(pdp_arr / 2.0)[None, :]
    h_real = generator.standard_normal((num_blocks, num_taps)) * std_per_dim
    h_imag = generator.standard_normal((num_blocks, num_taps)) * std_per_dim
    h_taps = h_real + 1j * h_imag

    H_freq = np.fft.fft(h_taps, n=n_fft, axis=-1)
    return h_taps, H_freq


def apply_multipath_channel(tx_stream: np.ndarray, h_taps: np.ndarray) -> np.ndarray:
    """
    Thực hiện phép chập tuyến tính nhân quả (causal linear convolution) giữa tín hiệu phát
    và đáp ứng xung đa đường h[l]: y[n] = sum_{l=0}^{L-1} h[l] * x[n - l].

    Tham số:
        tx_stream: Luồng tín hiệu miền thời gian kích thước (num_blocks, stream_len) hoặc (stream_len,).
        h_taps: Đáp ứng xung kênh kích thước (num_blocks, L) hoặc (L,).

    Trả về:
        Tín hiệu sau kênh Rayleigh (chưa có AWGN), cùng kích thước với tx_stream.
    """
    tx = np.asarray(tx_stream, dtype=np.complex128)
    h = np.asarray(h_taps, dtype=np.complex128)

    squeeze_1d = tx.ndim == 1
    if squeeze_1d:
        tx = tx[None, :]
    if h.ndim == 1:
        h = np.broadcast_to(h[None, :], (tx.shape[0], h.shape[0]))

    num_taps = h.shape[1]
    y = np.zeros_like(tx, dtype=np.complex128)

    # Tính chập tuyến tính vector hóa theo từng tap l (rất nhanh vì L nhỏ: 1..8)
    for tap_idx in range(num_taps):
        if tap_idx == 0:
            y += h[:, 0:1] * tx
        else:
            y[:, tap_idx:] += h[:, tap_idx : tap_idx + 1] * tx[:, :-tap_idx]

    return y[0] if squeeze_1d else y


def decompose_burst_isi(
    x_cp_symbols: np.ndarray,
    h_taps_1d: np.ndarray,
    n_fft: int,
    n_cp: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Tách riêng thành phần tín hiệu hữu ích và thành phần nhiễu xuyên ký hiệu (ISI) từ symbol
    OFDM liền trước tràn sang symbol hiện tại trong một burst liên tiếp.

    Công cụ chẩn đoán này dùng cho biểu đồ Atlas dạng sóng để chứng minh trực quan:
    - Khi N_CP >= L - 1: toàn bộ ISI bị giam hoàn toàn trong đoạn CP sẽ bị loại bỏ.
    - Khi N_CP < L - 1: đuôi ISI tràn thẳng vào cửa sổ FFT và làm vỡ chòm sao 64-QAM.

    Tham số:
        x_cp_symbols: Mảng (num_symbols, n_fft + n_cp) của 1 burst.
        h_taps_1d: Vector đáp ứng xung kênh 1D độ dài L.
        n_fft: Số sóng mang con N.
        n_cp: Độ dài Cyclic Prefix.

    Trả về:
        y_total: Luồng tín hiệu tổng sau chập tuyến tính kích thước (num_symbols, sym_len).
        y_self: Thành phần do chính mỗi symbol OFDM tự tạo ra (không có tràn từ symbol trước).
        y_isi_from_prev: Thành phần nhiễu ISI do các symbol liền trước tràn vào đầu symbol hiện tại.
    """
    num_symbols, sym_len = x_cp_symbols.shape
    stream = x_cp_symbols.reshape(-1)
    y_total = apply_multipath_channel(stream, h_taps_1d).reshape(num_symbols, sym_len)

    # Tách đáp ứng riêng lẻ của từng symbol nếu đứng độc lập (không có symbol đứng trước)
    y_self = np.zeros_like(y_total)
    for m in range(num_symbols):
        y_self[m] = apply_multipath_channel(x_cp_symbols[m], h_taps_1d)

    # Hiệu số chính là phần đuôi đa đường của các symbol trước tràn vào symbol hiện tại (ISI)
    y_isi_from_prev = y_total - y_self
    return y_total, y_self, y_isi_from_prev
