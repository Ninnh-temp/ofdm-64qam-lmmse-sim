"""
Bộ điều chế và giải điều chế 64-QAM sử dụng mã Gray chuẩn và chuẩn hóa năng lượng đơn vị (Es = 1).

Cấu trúc ánh xạ 6 bit -> 1 symbol phức (I + jQ):
- 3 bit đầu (b0, b1, b2) ánh xạ thành phần thực I thuộc {-7, -5, -3, -1, +1, +3, +5, +7}.
- 3 bit sau (b3, b4, b5) ánh xạ thành phần ảo Q thuộc {-7, -5, -3, -1, +1, +3, +5, +7}.
- Hai mức biên độ kề nhau trên mỗi trục chỉ khác nhau đúng 1 bit (mã Gray) nhằm tối thiểu hóa BER.
- Chia toàn bộ chòm sao cho sqrt(42) để năng lượng ký hiệu trung bình Es = E{|X|^2} = 1.
"""

from typing import Tuple
import numpy as np

BITS_PER_SYMBOL = 6
NORM_FACTOR = np.sqrt(42.0)

# Bảng tra mã Gray 3 bit (chỉ số 0..7 theo giá trị nhị phân b0*4 + b1*2 + b2) -> mức biên độ 8-PAM:
#   000 (0) -> -7 | 001 (1) -> -5 | 011 (3) -> -3 | 010 (2) -> -1
#   110 (6) -> +1 | 111 (7) -> +3 | 101 (5) -> +5 | 100 (4) -> +7
GRAY_3BIT_TO_PAM8 = np.array([-7.0, -5.0, -1.0, -3.0, 7.0, 5.0, 1.0, 3.0], dtype=np.float64)

# Bảng tra ngược: chỉ số khoảng quyết định 0..7 tương ứng mức [-7, -5, -3, -1, +1, +3, +5, +7] -> 3 bit Gray
PAM8_BIN_TO_GRAY_BITS = np.array(
    [
        [0, 0, 0],  # -7
        [0, 0, 1],  # -5
        [0, 1, 1],  # -3
        [0, 1, 0],  # -1
        [1, 1, 0],  # +1
        [1, 1, 1],  # +3
        [1, 0, 1],  # +5
        [1, 0, 0],  # +7
    ],
    dtype=np.uint8,
)

# Các mức biên độ chuẩn hóa 8-PAM và 7 ngưỡng quyết định cứng (hard-decision thresholds)
PAM8_LEVELS_NORM = np.array([-7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0]) / NORM_FACTOR
SLICING_THRESHOLDS = np.array([-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0]) / NORM_FACTOR


def modulate_64qam(bits: np.ndarray) -> np.ndarray:
    """
    Điều chế chuỗi bit thành các ký hiệu phức 64-QAM đã chuẩn hóa Es = 1.

    Tham số:
        bits: Mảng nhị phân kích thước (..., N * 6) có chiều cuối chia hết cho 6.

    Trả về:
        Mảng complex128 kích thước (..., N) biểu diễn các symbol X[k] = (I + jQ) / sqrt(42).
    """
    bits_arr = np.asarray(bits, dtype=np.uint8)
    if bits_arr.shape[-1] % BITS_PER_SYMBOL != 0:
        raise ValueError(
            f"Số bit ở chiều cuối ({bits_arr.shape[-1]}) phải chia hết cho {BITS_PER_SYMBOL}."
        )

    lead_shape = bits_arr.shape[:-1]
    n_symbols = bits_arr.shape[-1] // BITS_PER_SYMBOL
    grouped = bits_arr.reshape(*lead_shape, n_symbols, BITS_PER_SYMBOL)

    # Tách 3 bit cho nhánh I và 3 bit cho nhánh Q
    i_idx = (grouped[..., 0] << 2) | (grouped[..., 1] << 1) | grouped[..., 2]
    q_idx = (grouped[..., 3] << 2) | (grouped[..., 4] << 1) | grouped[..., 5]

    i_val = GRAY_3BIT_TO_PAM8[i_idx]
    q_val = GRAY_3BIT_TO_PAM8[q_idx]
    return (i_val + 1j * q_val) / NORM_FACTOR


def demodulate_64qam(symbols: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Giải điều chế quyết định cứng (Hard-Decision Slicing) cho chòm sao 64-QAM chuẩn hóa.

    Tham số:
        symbols: Mảng complex kích thước (..., N) chứa các ký hiệu nhận được sau cân bằng.

    Trả về:
        bits_hat: Mảng uint8 kích thước (..., N * 6) chứa chuỗi bit khôi phục.
        sliced_symbols: Mảng complex128 kích thước (..., N) chứa các điểm chòm sao gần nhất.
    """
    sym_arr = np.asarray(symbols, dtype=np.complex128)
    lead_shape = sym_arr.shape[:-1]
    n_symbols = sym_arr.shape[-1]

    # Phân vùng quyết định cứng độc lập trên trục I và trục Q bằng 7 ngưỡng cố định
    i_bins = np.digitize(sym_arr.real, SLICING_THRESHOLDS)
    q_bins = np.digitize(sym_arr.imag, SLICING_THRESHOLDS)

    i_bits = PAM8_BIN_TO_GRAY_BITS[i_bins]  # (..., N, 3)
    q_bits = PAM8_BIN_TO_GRAY_BITS[q_bins]  # (..., N, 3)
    bits_hat = np.concatenate([i_bits, q_bits], axis=-1).reshape(*lead_shape, n_symbols * BITS_PER_SYMBOL)

    sliced_symbols = PAM8_LEVELS_NORM[i_bins] + 1j * PAM8_LEVELS_NORM[q_bins]
    return bits_hat, sliced_symbols


def get_ideal_constellation() -> Tuple[np.ndarray, list[str]]:
    """
    Trả về toàn bộ 64 điểm chòm sao 64-QAM lý tưởng (Es = 1) kèm nhãn 6 bit Gray tương ứng.
    Hữu ích cho việc vẽ lưới chòm sao và chú giải phân vùng quyết định.
    """
    all_ints = np.arange(64, dtype=np.uint8)
    bits = ((all_ints[:, None] >> np.arange(5, -1, -1)) & 1).astype(np.uint8)
    points = modulate_64qam(bits.reshape(1, -1)).reshape(-1)
    labels = ["".join(str(b) for b in row) for row in bits]
    return points, labels
