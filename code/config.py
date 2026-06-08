"""
Brain Tumor Segmentation — Configuration
==========================================
Tất cả hyperparameters và đường dẫn được quản lý tập trung tại đây.
Thay đổi config ở file này, KHÔNG sửa trực tiếp trong train_model.py.
"""

import os

# ============================================================
# CUDA / cuDNN PATH SETUP (Windows GPU)
# ============================================================
# TF 2.10 cần tìm cudart64_110.dll và cudnn64_8.dll trong PATH
CUDA_PATH = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2\bin"
CUDNN_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", 
    "venv", "Lib", "site-packages", "nvidia", "cudnn", "bin"
)
for p in [CUDA_PATH, CUDNN_PATH]:
    if os.path.exists(p) and p not in os.environ.get("PATH", ""):
        os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")

# ============================================================
# PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)  # AI/ (thư mục cha)
DATA_DIR = os.path.join(PROJECT_DIR, "kaggle_3m")  # AI/kaggle_3m/
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
PRED_DIR = os.path.join(OUTPUT_DIR, "predictions")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

# ============================================================
# IMAGE SETTINGS
# ============================================================
IMG_SIZE = 256          # Resize ảnh về 256×256
IMG_CHANNELS = 3        # 3 channels: pre-contrast, FLAIR, post-contrast
MASK_CHANNELS = 1       # Mask binary 1 channel

# ============================================================
# TRAINING HYPERPARAMETERS
# ============================================================
BATCH_SIZE = 2          # RTX 3050 4GB VRAM (3.5GB cho TF) → batch 4
EPOCHS = 100            # Tối đa 100, EarlyStopping sẽ dừng sớm
LEARNING_RATE = 1e-3    # Adam default, ReduceLR sẽ giảm dần
MIN_LEARNING_RATE = 1e-6

# ============================================================
# DATA SPLIT (chia theo bệnh nhân, KHÔNG theo slice)
# ============================================================
TRAIN_RATIO = 0.70      # 70% bệnh nhân cho training
VAL_RATIO = 0.15        # 15% cho validation
TEST_RATIO = 0.15       # 15% cho test (đánh giá cuối cùng)
RANDOM_SEED = 42        # Reproducible results

# ============================================================
# CALLBACKS
# ============================================================
EARLY_STOPPING_PATIENCE = 15    # Dừng nếu val_dice không cải thiện sau 15 epochs
REDUCE_LR_PATIENCE = 7         # Giảm LR nếu val_loss plateau sau 7 epochs
REDUCE_LR_FACTOR = 0.5         # Giảm LR xuống 50%

# ============================================================
# DATA AUGMENTATION
# ============================================================
AUGMENTATION = True
AUG_HORIZONTAL_FLIP = True
AUG_VERTICAL_FLIP = True
AUG_ROTATION_RANGE = 15         # ±15 độ
AUG_ZOOM_RANGE = (0.85, 1.15)   # Zoom 85%-115%
AUG_BRIGHTNESS_RANGE = (0.8, 1.2)  # Brightness ±20%
AUG_PROBABILITY = 0.5           # Xác suất áp dụng mỗi augmentation

# ============================================================
# PREDICTION
# ============================================================
THRESHOLD = 0.5         # Pixel ≥ 0.5 → tumor, < 0.5 → background

# ============================================================
# MODEL
# ============================================================
MODEL_NAME = "attention_unet_brain_tumor"
USE_MIXED_PRECISION = False  # Tắt FP16 — trên VRAM nhỏ, FP16+FP32 master copies tốn hơn FP32 thuần

# ============================================================
# ENCODER FILTER SIZES
# ============================================================
ENCODER_FILTERS = [32, 64, 128, 256]   # Giảm 50% filters cho VRAM nhỏ
BOTTLENECK_FILTERS = 512               # 512 thay vì 1024
DROPOUT_RATES = [0.1, 0.1, 0.2, 0.2]  # Dropout cho mỗi encoder level
BOTTLENECK_DROPOUT = 0.3
