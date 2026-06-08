# config.py -- Cau hinh chung cho toan bo pipeline
import os
import numpy as np

# --- GPU FIXES (phai dat truoc khi import tensorflow) ----------------------
_CUDNN_BIN = r"C:\Users\ASUS\miniconda3\envs\brain-tumor\Library\bin"
if os.path.isdir(_CUDNN_BIN) and _CUDNN_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _CUDNN_BIN + ";" + os.environ.get("PATH", "")
os.environ["TF_CPP_MIN_LOG_LEVEL"]      = "2"
os.environ["TF_CUDNN_USE_AUTOTUNE"]     = "0"   # Fix: CUDNN_STATUS_EXECUTION_FAILED
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true" # Fix: OOM tren RTX 3050 4GB
# ---------------------------------------------------------------------------

import tensorflow as tf

# ============================================================
# DUONG DAN
# ============================================================
DATASET_PATH = r"c:\Users\ASUS\Desktop\AI\kaggle_3m"
OUTPUT_PATH  = r"c:\Users\ASUS\Desktop\AI\outputs"
LOG_PATH     = r"c:\Users\ASUS\Desktop\AI\logs"
# ============================================================

IMG_SIZE       = (256, 256)   # Nang len 256x256 de giu nhieu chi tiet bien khoi u
BATCH_SIZE     = 8            # CNN (nhe, it tham so)
BATCH_UNET     = 4            # U-Net 256x256 (batch=8 OOM, 4 la trung gian)
BATCH_VGG16    = 2            # VGG16+Attention (batch=4 OOM, fallback ve 2)
SEED           = 42
TRAIN_RATIO    = 0.70
VAL_RATIO      = 0.15

# --- CAU HINH GPU ------------------------------------------
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"[GPU] {len(gpus)} GPU(s): {[g.name for g in gpus]}")
    except RuntimeError as e:
        print(f"[GPU] Loi: {e}")
else:
    print("[CPU] Khong co GPU — dung CPU")

USE_GPU = len(gpus) > 0

# Co dinh seed
np.random.seed(SEED)
tf.random.set_seed(SEED)
