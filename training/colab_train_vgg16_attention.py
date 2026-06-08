# ==============================================================================
# COLAB: U-Net + VGG16 + Attention Gate — Brain Tumor Segmentation
# ==============================================================================
# HUONG DAN:
# 1. Upload thu muc kaggle_3m len Google Drive (My Drive/kaggle_3m/)
# 2. Mo Google Colab → New Notebook
# 3. Runtime → Change runtime type → GPU (T4)
# 4. Copy toan bo file nay vao 1 cell, hoac upload file roi chay:
#    !python colab_train_vgg16_attention.py
# ==============================================================================

import os
import time
import glob
import numpy as np
import cv2
from collections import defaultdict

# --- Mount Google Drive -------------------------------------------------------
import sys

if '--local-data' in sys.argv:
    # Data da copy sang local: !cp -r Drive/kaggle_3m /content/kaggle_3m
    DATASET_PATH = "/content/kaggle_3m"
    OUTPUT_PATH  = "/content/drive/MyDrive/AI_outputs"  # Van luu ket qua len Drive
    ON_COLAB = True
    print("[OK] Doc data tu local disk (nhanh hon Drive!)")
elif '--mounted' in sys.argv or os.path.isdir('/content/drive/MyDrive'):
    DATASET_PATH = "/content/drive/MyDrive/kaggle_3m"
    OUTPUT_PATH  = "/content/drive/MyDrive/AI_outputs"
    ON_COLAB = True
    print("[OK] Google Drive da mount san!")
else:
    DATASET_PATH = r"c:\Users\ASUS\Desktop\AI\kaggle_3m"
    OUTPUT_PATH  = r"c:\Users\ASUS\Desktop\AI\outputs"
    ON_COLAB = False
    print("[INFO] Chay local (khong phai Colab)")

os.makedirs(OUTPUT_PATH, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_PATH, "models"), exist_ok=True)

# --- Cau hinh ----------------------------------------------------------------
IMG_SIZE       = (256, 256)
BATCH          = 8            # Colab T4 (15GB) cho phep batch=8-16
EPOCHS_FROZEN  = 20
EPOCHS_FINE    = 60
LR_FROZEN      = 1e-4
LR_FINETUNE    = 1e-5
SEED           = 42
TRAIN_RATIO    = 0.70
VAL_RATIO      = 0.15

MODEL_NAME     = "U-Net + VGG16 + Attention"
MODEL_SAVE     = os.path.join(OUTPUT_PATH, "models", "model_unet_vgg16_attention.h5")
REPORT_DIR     = os.path.join(OUTPUT_PATH, "reports", "unet_vgg16_attention")

np.random.seed(SEED)

# --- Install dependencies (Colab) --------------------------------------------
if ON_COLAB:
    os.system("pip install -q albumentations opencv-python-headless")

import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (Input, Conv2D, Conv2DTranspose,
    concatenate, BatchNormalization, Activation, Multiply, UpSampling2D)
from tensorflow.keras.applications import VGG16
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import albumentations as A
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

tf.random.set_seed(SEED)

# Kiem tra GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"[GPU] {gpus[0].name}")
    # Hien thi VRAM
    os.system("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
else:
    print("[CPU] Khong co GPU!")

# ==============================================================================
# DATA LOADING (tu-contained, khong can utils.py)
# ==============================================================================

def load_split_dataset():
    """Load dataset, patient-level split, MinMax normalization, RGB."""
    patient_data = defaultdict(lambda: {"images": [], "masks": []})

    for patient_dir in sorted(glob.glob(os.path.join(DATASET_PATH, "TCGA_*"))):
        patient_id = os.path.basename(patient_dir)
        for mask_path in sorted(glob.glob(os.path.join(patient_dir, "*_mask.tif"))):
            img_path = mask_path.replace("_mask.tif", ".tif")
            if not os.path.exists(img_path):
                continue

            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            mask = cv2.resize(mask, IMG_SIZE)
            if mask.max() == 0:
                continue  # Bo mask trong

            img = cv2.imread(img_path, cv2.IMREAD_COLOR)  # RGB cho VGG16
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, IMG_SIZE)

            patient_data[patient_id]["images"].append(img)
            patient_data[patient_id]["masks"].append(mask)

    patient_ids = sorted(patient_data.keys())
    np.random.shuffle(patient_ids)

    n = len(patient_ids)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)

    train_ids = patient_ids[:n_train]
    val_ids   = patient_ids[n_train:n_train + n_val]
    test_ids  = patient_ids[n_train + n_val:]

    def collect(ids):
        imgs, msks = [], []
        for pid in ids:
            imgs.extend(patient_data[pid]["images"])
            msks.extend(patient_data[pid]["masks"])
        return np.array(imgs), np.array(msks)

    X_train, y_train = collect(train_ids)
    X_val, y_val     = collect(val_ids)
    X_test, y_test   = collect(test_ids)

    # MinMax normalization per image
    def minmax(arr):
        out = np.zeros_like(arr, dtype=np.float32)
        for i in range(len(arr)):
            mn, mx = arr[i].min(), arr[i].max()
            if mx > mn:
                out[i] = (arr[i] - mn) / (mx - mn)
            else:
                out[i] = 0.0
        return out

    X_train = minmax(X_train)
    X_val   = minmax(X_val)
    X_test  = minmax(X_test)

    y_train = (y_train / 255.0).astype(np.float32)
    y_val   = (y_val / 255.0).astype(np.float32)
    y_test  = (y_test / 255.0).astype(np.float32)

    if y_train.ndim == 3:
        y_train = y_train[..., np.newaxis]
        y_val   = y_val[..., np.newaxis]
        y_test  = y_test[..., np.newaxis]

    print(f"  Patient split: {len(train_ids)} train / {len(val_ids)} val / {len(test_ids)} test")
    print(f"  Images: Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ==============================================================================
# AUGMENTATION
# ==============================================================================

def get_augmentation_pipeline():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1,
                           rotate_limit=20, border_mode=cv2.BORDER_REFLECT, p=0.5),
        A.ElasticTransform(alpha=80, sigma=10, p=0.3),
        A.GaussNoise(p=0.3),
        A.PadIfNeeded(min_height=IMG_SIZE[0], min_width=IMG_SIZE[1],
                      border_mode=cv2.BORDER_REFLECT),
        A.CenterCrop(height=IMG_SIZE[0], width=IMG_SIZE[1]),
    ], additional_targets={'mask': 'mask'})


def create_augmented_generator(X, y, batch_size, aug_pipeline):
    n = len(X)
    while True:
        idx = np.random.permutation(n)
        for start in range(0, n, batch_size):
            batch_idx = idx[start:start + batch_size]
            if len(batch_idx) < batch_size:
                continue
            imgs, masks = [], []
            for i in batch_idx:
                aug = aug_pipeline(image=X[i], mask=y[i])
                imgs.append(aug['image'])
                masks.append(aug['mask'])
            yield np.array(imgs), np.array(masks)


# ==============================================================================
# LOSS & METRICS
# ==============================================================================

def dice_coefficient(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.cast(tf.reshape(y_true, [-1]), tf.float32)
    y_pred_f = tf.cast(tf.reshape(y_pred, [-1]), tf.float32)
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)

def iou_score(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.cast(tf.reshape(y_true, [-1]), tf.float32)
    y_pred_f = tf.cast(tf.reshape(y_pred, [-1]), tf.float32)
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    union = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)

def dice_bce_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    dice = 1.0 - dice_coefficient(y_true, y_pred)
    return bce + dice

CUSTOM_OBJECTS = {
    'dice_bce_loss': dice_bce_loss,
    'dice_coefficient': dice_coefficient,
    'iou_score': iou_score,
}


# ==============================================================================
# MODEL: U-Net + VGG16 + Attention Gate
# ==============================================================================

def conv_bn_relu(x, filters, prefix=""):
    x = Conv2D(filters, 3, padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    return x

def attention_gate(x, g, filters, prefix=""):
    """Attention Gate: loc chi giu vung quan trong."""
    Wx = Conv2D(filters, 1, padding='same', use_bias=False, name=f"{prefix}_Wx")(x)
    Wg = Conv2D(filters, 1, padding='same', use_bias=False, name=f"{prefix}_Wg")(g)

    if x.shape[1] is not None and g.shape[1] is not None:
        scale = x.shape[1] // g.shape[1]
        if scale > 1:
            Wg = UpSampling2D(size=(scale, scale), name=f"{prefix}_up")(Wg)

    psi = Activation('relu', name=f"{prefix}_relu")(Wx + Wg)
    psi = Conv2D(1, 1, padding='same', activation='sigmoid', name=f"{prefix}_psi")(psi)
    return Multiply(name=f"{prefix}_attended")([x, psi])

def decoder_block_attention(x, skip, filters, prefix=""):
    x = Conv2DTranspose(filters, 2, strides=2, padding='same', name=f"{prefix}_upconv")(x)
    skip_att = attention_gate(skip, x, filters // 2, prefix=f"{prefix}_att")
    x = concatenate([x, skip_att], name=f"{prefix}_concat")
    x = conv_bn_relu(x, filters, prefix=f"{prefix}_c1")
    x = conv_bn_relu(x, filters, prefix=f"{prefix}_c2")
    return x

def build_model():
    input_shape = (*IMG_SIZE, 3)
    vgg_base = VGG16(weights='imagenet', include_top=False, input_shape=input_shape)
    vgg_base.trainable = False

    skip1 = vgg_base.get_layer("block1_conv2").output
    skip2 = vgg_base.get_layer("block2_conv2").output
    skip3 = vgg_base.get_layer("block3_conv3").output
    skip4 = vgg_base.get_layer("block4_conv3").output
    bottleneck = vgg_base.get_layer("block5_conv3").output

    d4 = decoder_block_attention(bottleneck, skip4, 512, prefix="dec4")
    d3 = decoder_block_attention(d4, skip3, 256, prefix="dec3")
    d2 = decoder_block_attention(d3, skip2, 128, prefix="dec2")
    d1 = decoder_block_attention(d2, skip1, 64, prefix="dec1")

    x = Conv2D(32, 3, padding='same')(d1)
    x = conv_bn_relu(x, 32, prefix="dec_final")
    outputs = Conv2D(1, 1, activation='sigmoid', name='output')(x)

    model = Model(inputs=vgg_base.input, outputs=outputs, name='UNet_VGG16_Attention')
    return model, vgg_base


class MergedHistory:
    def __init__(self, h1, h2):
        all_keys = set(list(h1.history.keys()) + list(h2.history.keys()))
        self.history = {}
        for k in all_keys:
            self.history[k] = h1.history.get(k, []) + h2.history.get(k, [])


# ==============================================================================
# REPORT
# ==============================================================================

def export_report(model, history, X_test, y_test):
    os.makedirs(REPORT_DIR, exist_ok=True)

    # Evaluate
    y_pred = model.predict(X_test, batch_size=BATCH, verbose=1)
    y_pred_bin = (y_pred > 0.5).astype(np.float32)

    # Metrics
    dice = dice_coefficient(y_test, y_pred_bin).numpy()
    iou  = iou_score(y_test, y_pred_bin).numpy()

    y_flat = y_test.flatten()
    p_flat = y_pred.flatten()
    b_flat = y_pred_bin.flatten()

    auc = roc_auc_score(y_flat, p_flat)
    prec, rec, f1, _ = precision_recall_fscore_support(y_flat, b_flat, average='binary', zero_division=0)

    tp = np.sum((b_flat == 1) & (y_flat == 1))
    tn = np.sum((b_flat == 0) & (y_flat == 0))
    fp = np.sum((b_flat == 1) & (y_flat == 0))
    fn = np.sum((b_flat == 0) & (y_flat == 1))
    acc = (tp + tn) / (tp + tn + fp + fn)
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0

    print(f"\n{'='*60}")
    print(f"  KET QUA: {MODEL_NAME}")
    print(f"{'='*60}")
    print(f"  Dice Coefficient : {dice:.4f} ({dice*100:.2f}%)")
    print(f"  IoU Score        : {iou:.4f} ({iou*100:.2f}%)")
    print(f"  AUC-ROC          : {auc:.4f} ({auc*100:.2f}%)")
    print(f"  Precision        : {prec:.4f}")
    print(f"  Recall           : {rec:.4f}")
    print(f"  F1 Score         : {f1:.4f}")
    print(f"  Pixel Accuracy   : {acc:.4f}")
    print(f"  Specificity      : {spec:.4f}")
    print(f"  TP={tp:,} TN={tn:,} FP={fp:,} FN={fn:,}")
    print(f"{'='*60}\n")

    # Save metrics
    with open(os.path.join(REPORT_DIR, "metrics_summary.txt"), 'w') as f:
        f.write(f"Model: {MODEL_NAME}\n")
        f.write(f"Batch: {BATCH}\n")
        f.write(f"Dice: {dice:.4f}\nIoU: {iou:.4f}\nAUC-ROC: {auc:.4f}\n")
        f.write(f"Precision: {prec:.4f}\nRecall: {rec:.4f}\nF1: {f1:.4f}\n")
        f.write(f"Accuracy: {acc:.4f}\nSpecificity: {spec:.4f}\n")
        f.write(f"TP={tp} TN={tn} FP={fp} FN={fn}\n")

    # Loss curve
    if hasattr(history, 'history') and 'loss' in history.history:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].plot(history.history['loss'], label='Train Loss')
        axes[0].plot(history.history['val_loss'], label='Val Loss')
        axes[0].set_title('Loss'); axes[0].legend()
        axes[1].plot(history.history['dice_coefficient'], label='Train Dice')
        axes[1].plot(history.history['val_dice_coefficient'], label='Val Dice')
        axes[1].set_title('Dice Coefficient'); axes[1].legend()
        plt.tight_layout()
        plt.savefig(os.path.join(REPORT_DIR, "loss_curve.png"), dpi=150)
        plt.close()

    # Sample predictions
    n_show = min(5, len(X_test))
    fig, axes = plt.subplots(n_show, 3, figsize=(12, 4 * n_show))
    for i in range(n_show):
        axes[i, 0].imshow(X_test[i])
        axes[i, 0].set_title("Input MRI")
        axes[i, 1].imshow(y_test[i, :, :, 0], cmap='gray')
        axes[i, 1].set_title("Ground Truth")
        axes[i, 2].imshow(y_pred[i, :, :, 0], cmap='gray')
        axes[i, 2].set_title(f"Prediction (Dice={dice:.2%})")
        for ax in axes[i]:
            ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "sample_predictions.png"), dpi=150)
    plt.close()

    return {'dice': dice, 'iou': iou, 'auc': auc}


# ==============================================================================
# MAIN TRAINING
# ==============================================================================

def main():
    print(f"\n{'='*62}")
    print(f"  [TRAIN] {MODEL_NAME}")
    print(f"  Batch={BATCH} | IMG={IMG_SIZE} | GPU={'Colab' if ON_COLAB else 'Local'}")
    print(f"{'='*62}\n")
    t0 = time.time()

    # Load data
    print("[B1] Load RGB + patient-level split (256x256 + MinMax)...")
    X_train, X_val, X_test, y_train, y_val, y_test = load_split_dataset()

    print("[B2] Cau hinh Augmentation...")
    aug = get_augmentation_pipeline()

    print("[B3] Xay dung U-Net + VGG16 + Attention Gate...")
    model, vgg_base = build_model()
    print(f"  Tong tham so: {model.count_params():,} ({model.count_params()/1e6:.2f}M)")

    os.makedirs(os.path.dirname(MODEL_SAVE), exist_ok=True)
    steps_per_epoch = max(1, len(X_train) // BATCH)

    # --- GIAI DOAN 1: VGG16 FROZEN -------------------------------------------
    print(f"\n{'-'*62}")
    print(f"  GIAI DOAN 1: VGG16 FROZEN — {EPOCHS_FROZEN} epochs, batch={BATCH}")
    print(f"{'-'*62}\n")

    vgg_base.trainable = False
    model.compile(optimizer=Adam(LR_FROZEN), loss=dice_bce_loss,
                  metrics=[dice_coefficient, iou_score])

    cb1 = [
        ModelCheckpoint(MODEL_SAVE, monitor='val_dice_coefficient',
                        mode='max', save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_dice_coefficient', mode='max',
                      patience=8, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=4, min_lr=1e-7, verbose=1),
    ]

    hist1 = model.fit(
        create_augmented_generator(X_train, y_train, BATCH, aug),
        steps_per_epoch=steps_per_epoch,
        validation_data=(X_val, y_val),
        validation_batch_size=BATCH,
        epochs=EPOCHS_FROZEN,
        callbacks=cb1,
        verbose=1
    )
    phase1_epochs = len(hist1.history['loss'])
    print(f"\n  [OK] Giai doan 1 xong sau {phase1_epochs} epochs.")

    # --- GIAI DOAN 2: UNFREEZE VGG16 -----------------------------------------
    print(f"\n{'-'*62}")
    print(f"  GIAI DOAN 2: UNFREEZE VGG16 — fine-tune {EPOCHS_FINE} epochs")
    print(f"{'-'*62}\n")

    vgg_base.trainable = True
    model.compile(optimizer=Adam(LR_FINETUNE), loss=dice_bce_loss,
                  metrics=[dice_coefficient, iou_score])

    cb2 = [
        ModelCheckpoint(MODEL_SAVE, monitor='val_dice_coefficient',
                        mode='max', save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_dice_coefficient', mode='max',
                      patience=12, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=5, min_lr=1e-8, verbose=1),
    ]

    total_epochs = phase1_epochs + EPOCHS_FINE
    hist2 = model.fit(
        create_augmented_generator(X_train, y_train, BATCH, aug),
        steps_per_epoch=steps_per_epoch,
        validation_data=(X_val, y_val),
        validation_batch_size=BATCH,
        epochs=total_epochs,
        initial_epoch=phase1_epochs,
        callbacks=cb2,
        verbose=1
    )

    merged = MergedHistory(hist1, hist2)

    # --- REPORT ---------------------------------------------------------------
    print(f"\n[B5] Load best model va xuat bao cao...")
    best_model = load_model(MODEL_SAVE, custom_objects=CUSTOM_OBJECTS)
    metrics = export_report(best_model, merged, X_test, y_test)

    elapsed = (time.time() - t0) / 60.0
    print(f"\n{'='*62}")
    print(f"  [OK] {MODEL_NAME} HOAN THANH!")
    print(f"  Thoi gian : {elapsed:.1f} phut")
    print(f"  Dice      : {metrics['dice']:.4f} ({metrics['dice']*100:.2f}%)")
    print(f"  IoU       : {metrics['iou']:.4f}")
    print(f"  AUC-ROC   : {metrics['auc']:.4f}")
    print(f"  Model     : {MODEL_SAVE}")
    print(f"{'='*62}\n")

    if ON_COLAB:
        print("=" * 62)
        print("  FILE DA LUU TREN GOOGLE DRIVE:")
        print(f"  Model  : {MODEL_SAVE}")
        print(f"  Report : {REPORT_DIR}/")
        print("  → Download model_unet_vgg16_attention.h5 ve may tinh")
        print("  → Copy vao c:\\Users\\ASUS\\Desktop\\AI\\outputs\\models\\")
        print("=" * 62)


if __name__ == '__main__':
    main()
