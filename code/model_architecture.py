"""
Attention U-Net Architecture — Brain Tumor Segmentation
========================================================

Kiến trúc Attention U-Net cho bài toán Binary Segmentation khối u não.

Reference:
  - U-Net: Ronneberger et al., "U-Net: Convolutional Networks for 
    Biomedical Image Segmentation", MICCAI 2015
  - Attention Gate: Oktay et al., "Attention U-Net: Learning Where 
    to Look for the Pancreas", MIDL 2018

Kiến trúc:
  ┌─────────── ENCODER (Contracting Path) ───────────┐
  │  Conv 64 → Conv 64 → MaxPool   (256→128)        │──── Skip 1 + Attention
  │  Conv 128 → Conv 128 → MaxPool (128→64)          │──── Skip 2 + Attention
  │  Conv 256 → Conv 256 → MaxPool (64→32)           │──── Skip 3 + Attention
  │  Conv 512 → Conv 512 → MaxPool (32→16)           │──── Skip 4 + Attention
  └──────────────────────────────────────────────────┘
                      ↓
            ┌─── BOTTLENECK ───┐
            │ Conv 1024 → 1024 │  (16×16 — đặc trưng sâu nhất)
            └──────────────────┘
                      ↓
  ┌─────────── DECODER (Expanding Path) ─────────────┐
  │  UpConv → Attention(Skip4) → Concat → Conv 512  │
  │  UpConv → Attention(Skip3) → Concat → Conv 256  │
  │  UpConv → Attention(Skip2) → Concat → Conv 128  │
  │  UpConv → Attention(Skip1) → Concat → Conv 64   │
  └──────────────────────────────────────────────────┘
                      ↓
            Conv 1×1 + Sigmoid → Output (256×256×1)

Phương pháp trích chọn đặc trưng:
  1. CNN Convolution layers: Tự động học filter tối ưu cho từng mức
     - Tầng nông: cạnh, góc, contrast (đặc trưng mức thấp)
     - Tầng sâu: texture, hình dạng u não (đặc trưng mức cao)
  2. Multi-Scale Feature Extraction: Encoder trích xuất ở 4 mức độ khác nhau
  3. Attention Gate: Học cách "chú ý" vào vùng tumor, bỏ qua background
  4. Skip Connections: Kết hợp đặc trưng chi tiết (WHERE) + trừu tượng (WHAT)
"""

from config import (
    IMG_SIZE, IMG_CHANNELS, 
    ENCODER_FILTERS, BOTTLENECK_FILTERS,
    DROPOUT_RATES, BOTTLENECK_DROPOUT
)

import tensorflow as tf
from tensorflow.keras import layers, Model


# ============================================================
# BUILDING BLOCKS
# ============================================================

def conv_block(x, filters, dropout_rate=0.0, name_prefix=""):
    """
    Double Convolution Block: (Conv2D → BatchNorm → ReLU) × 2
    
    Mỗi block gồm 2 lớp convolution liên tiếp:
    - Conv2D 3×3 với padding='same' (giữ nguyên kích thước)
    - BatchNormalization: Ổn định training, chuẩn hóa đặc trưng
    - ReLU: Activation phi tuyến, tránh vanishing gradient
    - Dropout (optional): Chống overfitting
    
    Parameters:
        x: Input tensor
        filters: Số filter (channels output)
        dropout_rate: Tỉ lệ dropout (0 = không dropout)
    
    Returns:
        Output tensor cùng spatial size, khác channels
    """
    # Conv 1
    x = layers.Conv2D(
        filters, (3, 3), padding='same',
        kernel_initializer='he_normal',
        name=f"{name_prefix}_conv1" if name_prefix else None
    )(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_bn1" if name_prefix else None)(x)
    x = layers.Activation('relu', name=f"{name_prefix}_relu1" if name_prefix else None)(x)
    
    # Conv 2
    x = layers.Conv2D(
        filters, (3, 3), padding='same',
        kernel_initializer='he_normal',
        name=f"{name_prefix}_conv2" if name_prefix else None
    )(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_bn2" if name_prefix else None)(x)
    x = layers.Activation('relu', name=f"{name_prefix}_relu2" if name_prefix else None)(x)
    
    # Dropout
    if dropout_rate > 0:
        x = layers.Dropout(dropout_rate, name=f"{name_prefix}_drop" if name_prefix else None)(x)
    
    return x


def attention_gate(skip_feature, gating_signal, inter_channels, name_prefix=""):
    """
    Attention Gate — Cơ chế chú ý cho Skip Connection
    
    ĐÂY LÀ PHƯƠNG PHÁP MỚI (chưa học trên lớp):
    
    Ý tưởng: Không phải mọi vùng trong skip connection đều quan trọng.
    Attention Gate tự động học hệ số attention α ∈ (0, 1) cho mỗi pixel:
    - α ≈ 1: Vùng quan trọng (tumor) → giữ nguyên thông tin
    - α ≈ 0: Vùng không quan trọng (background) → loại bỏ
    
    Cách hoạt động:
        1. θ(x) = Conv1×1(skip_feature)    → Project skip features
        2. φ(g) = Conv1×1(gating_signal)    → Project gating signal  
        3. f = ReLU(θ(x) + φ(g))           → Kết hợp hai nguồn thông tin
        4. α = Sigmoid(Conv1×1(f))          → Tính hệ số attention [0, 1]
        5. output = skip_feature × α        → Weighted skip features
    
    Parameters:
        skip_feature: Feature map từ encoder (chi tiết không gian cao)
        gating_signal: Feature map từ decoder (ngữ cảnh trừu tượng)
        inter_channels: Số channels trung gian
    
    Returns:
        Weighted feature map (cùng shape với skip_feature)
    
    Reference: Oktay et al., "Attention U-Net", MIDL 2018
    """
    # θ(x): Project skip connection features
    theta_x = layers.Conv2D(
        inter_channels, (1, 1), padding='same',
        kernel_initializer='he_normal',
        name=f"{name_prefix}_theta" if name_prefix else None
    )(skip_feature)
    
    # φ(g): Project gating signal (from decoder)
    phi_g = layers.Conv2D(
        inter_channels, (1, 1), padding='same',
        kernel_initializer='he_normal',
        name=f"{name_prefix}_phi" if name_prefix else None
    )(gating_signal)
    
    # f = ReLU(θ(x) + φ(g))
    add_xg = layers.Add(name=f"{name_prefix}_add" if name_prefix else None)([theta_x, phi_g])
    relu_xg = layers.Activation('relu', name=f"{name_prefix}_relu" if name_prefix else None)(add_xg)
    
    # α = Sigmoid(Conv1×1(f)) → Attention coefficients ∈ (0, 1)
    psi = layers.Conv2D(
        1, (1, 1), padding='same',
        kernel_initializer='he_normal',
        name=f"{name_prefix}_psi" if name_prefix else None
    )(relu_xg)
    alpha = layers.Activation('sigmoid', name=f"{name_prefix}_sigmoid" if name_prefix else None)(psi)
    
    # output = skip_feature × α (element-wise multiplication)
    weighted_skip = layers.Multiply(
        name=f"{name_prefix}_multiply" if name_prefix else None
    )([skip_feature, alpha])
    
    return weighted_skip


# ============================================================
# ATTENTION U-NET MODEL
# ============================================================

def build_attention_unet(input_shape=None, num_classes=1):
    """
    Build Attention U-Net model
    
    Kiến trúc:
        Encoder: 4 levels [64, 128, 256, 512] + MaxPool + Dropout
        Bottleneck: [1024] channels
        Decoder: 4 levels [512, 256, 128, 64] + Attention Gate
        Output: Conv 1×1 + Sigmoid
    
    Parameters:
        input_shape: (H, W, C) — default from config (256, 256, 3)
        num_classes: Số class output — 1 cho binary segmentation
    
    Returns:
        tf.keras.Model — compiled model
    """
    if input_shape is None:
        input_shape = (IMG_SIZE, IMG_SIZE, IMG_CHANNELS)
    
    inputs = layers.Input(shape=input_shape, name='input_image')
    
    # ==================== ENCODER ====================
    # Mỗi encoder block: Conv Block → MaxPool
    # Feature maps giảm spatial size, tăng channels
    # Trích xuất đặc trưng từ mức thấp (cạnh) → mức cao (cấu trúc u)
    
    skip_connections = []
    x = inputs
    
    for i, (filters, dropout) in enumerate(zip(ENCODER_FILTERS, DROPOUT_RATES)):
        # Conv block
        conv = conv_block(x, filters, dropout_rate=dropout, name_prefix=f"enc{i+1}")
        skip_connections.append(conv)
        
        # MaxPool 2×2: Giảm spatial size ×2
        x = layers.MaxPooling2D((2, 2), name=f"enc{i+1}_pool")(conv)
    
    # ==================== BOTTLENECK ====================
    # Đặc trưng trừu tượng nhất (16×16 × 1024 channels)
    # Mỗi channel encode một đặc trưng khác nhau của khối u
    bottleneck = conv_block(
        x, BOTTLENECK_FILTERS, 
        dropout_rate=BOTTLENECK_DROPOUT, 
        name_prefix="bottleneck"
    )
    
    # ==================== DECODER ====================
    # Mỗi decoder block: UpConv → Attention Gate → Concatenate → Conv Block
    # Feature maps tăng spatial size, giảm channels
    # Khôi phục vị trí chính xác của tumor
    
    x = bottleneck
    
    for i in range(len(ENCODER_FILTERS) - 1, -1, -1):
        filters = ENCODER_FILTERS[i]
        skip = skip_connections[i]
        
        # Conv2DTranspose: Upsampling ×2 (learnable upsampling)
        x = layers.Conv2DTranspose(
            filters, (2, 2), strides=(2, 2), padding='same',
            kernel_initializer='he_normal',
            name=f"dec{i+1}_upconv"
        )(x)
        
        # Attention Gate: Weighted skip connection
        # gating_signal = x (from decoder, chứa ngữ cảnh)
        # skip_feature = skip (from encoder, chứa chi tiết)
        attn_skip = attention_gate(
            skip_feature=skip,
            gating_signal=x,
            inter_channels=filters // 2,
            name_prefix=f"attn{i+1}"
        )
        
        # Concatenate: Ghép decoder features + weighted skip features
        x = layers.Concatenate(name=f"dec{i+1}_concat")([x, attn_skip])
        
        # Conv block
        dropout = DROPOUT_RATES[i]
        x = conv_block(x, filters, dropout_rate=dropout, name_prefix=f"dec{i+1}")
    
    # ==================== OUTPUT ====================
    # Conv 1×1: Giảm channels xuống 1
    # Sigmoid: Output xác suất ∈ (0, 1) cho mỗi pixel
    # dtype='float32': Đảm bảo output float32 khi dùng mixed precision
    outputs = layers.Conv2D(
        num_classes, (1, 1), 
        activation='sigmoid',
        kernel_initializer='glorot_normal',
        dtype='float32',  # Quan trọng cho mixed precision
        name='output_mask'
    )(x)
    
    # Build model
    model = Model(inputs=inputs, outputs=outputs, name='Attention_UNet')
    
    return model


# ============================================================
# MODEL SUMMARY (chạy standalone để xem kiến trúc)
# ============================================================

if __name__ == '__main__':
    print("Building Attention U-Net...")
    model = build_attention_unet()
    model.summary()
    print(f"\nTotal parameters: {model.count_params():,}")
    print(f"Input shape: {model.input_shape}")
    print(f"Output shape: {model.output_shape}")
