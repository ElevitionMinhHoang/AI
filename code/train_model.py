"""
Brain Tumor Segmentation — Main Training Script
=================================================

🧠 Attention U-Net Training Pipeline

Usage:
    python train_model.py

Pipeline:
    1. Scan dataset (110 bệnh nhân, ~3000+ ảnh MRI)
    2. Split theo bệnh nhân: Train 70% / Val 15% / Test 15%
    3. Tạo Data Generators với augmentation
    4. Build Attention U-Net (~31M parameters)
    5. Train với callbacks: EarlyStopping, ModelCheckpoint, ReduceLR
    6. Đánh giá trên test set: Dice, IoU
    7. Tạo visualizations: Loss curves, sample predictions, metric distributions
    8. Lưu model (.h5) và kết quả

Output:
    output/
    ├── models/
    │   ├── attention_unet_brain_tumor_best.h5   ← Model tốt nhất (val_dice cao nhất)
    │   └── attention_unet_brain_tumor_final.h5  ← Model cuối cùng
    ├── plots/
    │   ├── training_history.png                 ← Biểu đồ Loss/Dice/IoU qua epochs
    │   ├── sample_predictions.png               ← So sánh Original/GT/Prediction
    │   ├── metric_distribution.png              ← Phân bố Dice/IoU trên test set
    │   └── evaluation_results.txt               ← Kết quả chi tiết
    ├── predictions/                             ← Ảnh prediction mẫu
    └── logs/                                    ← TensorBoard logs

Hardware: Tối ưu cho NVIDIA RTX 3050 Laptop GPU (4GB VRAM)
"""

import os
import sys
import io

# Fix Windows console encoding (cp1252 không hỗ trợ emoji/unicode)
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend (lưu file, không hiện window)
import matplotlib.pyplot as plt
from datetime import datetime

# Project modules — import config FIRST để set CUDA PATH trước khi TF load DLLs
from config import *

import tensorflow as tf
from model_architecture import build_attention_unet
from data_pipeline import (
    scan_dataset, split_by_patient, 
    BrainTumorDataGenerator, compute_dataset_stats
)


# ============================================================
# CUSTOM LOSS & METRICS
# ============================================================
# Tại sao dùng Dice + BCE kết hợp?
# - BCE: Phạt từng pixel sai → gradient ổn định ở đầu training
# - Dice: Phạt overlap kém → focus vào vùng tumor, xử lý class imbalance
# - Kết hợp = bổ sung cho nhau → kết quả tốt nhất

def dice_coefficient(y_true, y_pred, smooth=1e-6):
    """
    Dice Coefficient = 2 × |A ∩ B| / (|A| + |B|)
    
    Đo mức độ overlap giữa prediction và ground truth.
    Dice = 1.0 → hoàn hảo, Dice = 0.0 → hoàn toàn sai
    """
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (
        tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth
    )


def dice_loss(y_true, y_pred):
    """Dice Loss = 1 - Dice Coefficient (minimize → Dice tăng)"""
    return 1.0 - dice_coefficient(y_true, y_pred)


def bce_dice_loss(y_true, y_pred):
    """
    Combined Loss = BCE + Dice Loss
    
    - BCE: Binary Cross-Entropy — phạt từng pixel sai
    - Dice Loss: 1 - Dice — phạt overlap kém
    """
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    d_loss = dice_loss(y_true, y_pred)
    return bce + d_loss


def iou_metric(y_true, y_pred, smooth=1e-6):
    """
    IoU (Intersection over Union) = |A ∩ B| / |A ∪ B|
    
    IoU luôn ≤ Dice (nghiêm ngặt hơn)
    """
    y_pred_binary = tf.cast(y_pred > 0.5, tf.float32)
    intersection = tf.keras.backend.sum(y_true * y_pred_binary)
    union = tf.keras.backend.sum(y_true) + tf.keras.backend.sum(y_pred_binary) - intersection
    return (intersection + smooth) / (union + smooth)


# ============================================================
# PLOTTING FUNCTIONS
# ============================================================

def plot_training_history(history, save_dir):
    """Vẽ biểu đồ training history — Loss, Dice, IoU qua epochs"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Training History — Attention U-Net\nBrain Tumor Segmentation', 
                 fontsize=14, fontweight='bold')
    
    # ---- Loss ----
    axes[0, 0].plot(history.history['loss'], label='Train Loss', 
                    color='#3b82f6', linewidth=2)
    axes[0, 0].plot(history.history['val_loss'], label='Val Loss', 
                    color='#ef4444', linewidth=2)
    axes[0, 0].set_title('Loss (BCE + Dice)', fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # ---- Dice Coefficient ----
    axes[0, 1].plot(history.history['dice_coefficient'], label='Train Dice', 
                    color='#3b82f6', linewidth=2)
    axes[0, 1].plot(history.history['val_dice_coefficient'], label='Val Dice', 
                    color='#10b981', linewidth=2)
    axes[0, 1].set_title('Dice Coefficient', fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Dice')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # ---- IoU ----
    axes[1, 0].plot(history.history['iou_metric'], label='Train IoU', 
                    color='#3b82f6', linewidth=2)
    axes[1, 0].plot(history.history['val_iou_metric'], label='Val IoU', 
                    color='#f59e0b', linewidth=2)
    axes[1, 0].set_title('IoU (Intersection over Union)', fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('IoU')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # ---- Accuracy ----
    if 'accuracy' in history.history:
        axes[1, 1].plot(history.history['accuracy'], label='Train Accuracy', 
                        color='#3b82f6', linewidth=2)
        axes[1, 1].plot(history.history['val_accuracy'], label='Val Accuracy', 
                        color='#8b5cf6', linewidth=2)
        axes[1, 1].set_title('Pixel Accuracy', fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'training_history.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   📊 Training history plot saved: {save_path}")


def generate_sample_predictions(model, test_gen, save_dir, num_samples=8):
    """Tạo ảnh so sánh: Original | Ground Truth | Prediction | Overlay"""
    X_batch, y_batch = test_gen[0]
    y_pred = model.predict(X_batch, verbose=0)
    
    n = min(num_samples, len(X_batch))
    
    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))
    fig.suptitle(
        'Sample Predictions — Attention U-Net\n'
        '(Original MRI | Ground Truth Mask | Predicted Mask | Overlay)',
        fontsize=13, fontweight='bold', y=1.01
    )
    
    if n == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(n):
        img = X_batch[i]
        gt = y_batch[i, :, :, 0]
        pred_raw = y_pred[i, :, :, 0]
        pred_binary = (pred_raw > THRESHOLD).astype(np.float32)
        
        # Tính Dice cho từng ảnh
        inter = np.sum(gt * pred_binary)
        s = np.sum(gt) + np.sum(pred_binary)
        dice_val = (2 * inter + 1e-6) / (s + 1e-6) if s > 0 else 1.0
        
        # 1. Original MRI
        axes[i, 0].imshow(img)
        axes[i, 0].set_title('Original MRI', fontsize=10)
        axes[i, 0].axis('off')
        
        # 2. Ground Truth (màu đỏ)
        axes[i, 1].imshow(gt, cmap='Reds', vmin=0, vmax=1)
        tumor_pix_gt = int(np.sum(gt))
        axes[i, 1].set_title(f'Ground Truth ({tumor_pix_gt} px)', fontsize=10)
        axes[i, 1].axis('off')
        
        # 3. Prediction (màu xanh)
        axes[i, 2].imshow(pred_binary, cmap='Blues', vmin=0, vmax=1)
        axes[i, 2].set_title(f'Prediction (Dice={dice_val:.3f})', fontsize=10)
        axes[i, 2].axis('off')
        
        # 4. Overlay (xanh = GT, đỏ = Prediction, vàng = overlap)
        overlay = img.copy()
        overlay_mask = np.zeros_like(img)
        overlay_mask[:, :, 1] = gt * 0.5           # Green = Ground Truth
        overlay_mask[:, :, 0] = pred_binary * 0.5   # Red = Prediction
        overlay = np.clip(overlay + overlay_mask, 0, 1)
        axes[i, 3].imshow(overlay)
        axes[i, 3].set_title('Overlay (G=GT, R=Pred)', fontsize=10)
        axes[i, 3].axis('off')
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'sample_predictions.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   🖼️  Sample predictions saved: {save_path}")


def evaluate_on_test(model, test_gen, save_dir):
    """
    Đánh giá model trên toàn bộ test set
    
    Tính:
    - Dice Coefficient (mean, std, min, max) 
    - IoU (mean, std, min, max)
    - Phân bố metrics
    """
    import cv2
    
    print("\n📊 Đánh giá trên test set...")
    
    all_dice = []
    all_iou = []
    
    for batch_idx in range(len(test_gen)):
        X_batch, y_batch = test_gen[batch_idx]
        y_pred = model.predict(X_batch, verbose=0)
        
        for j in range(len(X_batch)):
            y_true = y_batch[j, :, :, 0]
            y_p = (y_pred[j, :, :, 0] > THRESHOLD).astype(np.float32)
            
            intersection = np.sum(y_true * y_p)
            sum_both = np.sum(y_true) + np.sum(y_p)
            
            if sum_both > 0:
                dice = (2 * intersection + 1e-6) / (sum_both + 1e-6)
                union = sum_both - intersection
                iou = (intersection + 1e-6) / (union + 1e-6)
            else:
                # Cả GT và Prediction đều trống → prediction đúng
                dice = 1.0
                iou = 1.0
            
            all_dice.append(dice)
            all_iou.append(iou)
    
    # ---- Print Results ----
    print(f"\n   {'═' * 50}")
    print(f"   📈 KẾT QUẢ TEST ({len(all_dice)} ảnh)")
    print(f"   {'═' * 50}")
    print(f"   Dice Coefficient:")
    print(f"     Mean:  {np.mean(all_dice):.4f}")
    print(f"     Std:   {np.std(all_dice):.4f}")
    print(f"     Min:   {np.min(all_dice):.4f}")
    print(f"     Max:   {np.max(all_dice):.4f}")
    print(f"     Median:{np.median(all_dice):.4f}")
    print(f"   IoU (Intersection over Union):")
    print(f"     Mean:  {np.mean(all_iou):.4f}")
    print(f"     Std:   {np.std(all_iou):.4f}")
    print(f"     Min:   {np.min(all_iou):.4f}")
    print(f"     Max:   {np.max(all_iou):.4f}")
    print(f"     Median:{np.median(all_iou):.4f}")
    print(f"   {'═' * 50}")
    
    # ---- Save Results to File ----
    results_path = os.path.join(save_dir, 'evaluation_results.txt')
    with open(results_path, 'w', encoding='utf-8') as f:
        f.write("=" * 50 + "\n")
        f.write("Brain Tumor Segmentation — Test Results\n")
        f.write("=" * 50 + "\n")
        f.write(f"Model: Attention U-Net\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Test images: {len(all_dice)}\n")
        f.write(f"Threshold: {THRESHOLD}\n\n")
        f.write(f"Dice Coefficient:\n")
        f.write(f"  Mean:   {np.mean(all_dice):.4f}\n")
        f.write(f"  Std:    {np.std(all_dice):.4f}\n")
        f.write(f"  Min:    {np.min(all_dice):.4f}\n")
        f.write(f"  Max:    {np.max(all_dice):.4f}\n")
        f.write(f"  Median: {np.median(all_dice):.4f}\n\n")
        f.write(f"IoU (Intersection over Union):\n")
        f.write(f"  Mean:   {np.mean(all_iou):.4f}\n")
        f.write(f"  Std:    {np.std(all_iou):.4f}\n")
        f.write(f"  Min:    {np.min(all_iou):.4f}\n")
        f.write(f"  Max:    {np.max(all_iou):.4f}\n")
        f.write(f"  Median: {np.median(all_iou):.4f}\n")
        f.write("=" * 50 + "\n")
    
    print(f"   📄 Results saved: {results_path}")
    
    # ---- Plot Distribution ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle('Metric Distribution on Test Set', fontsize=13, fontweight='bold')
    
    axes[0].hist(all_dice, bins=30, color='#3b82f6', alpha=0.75, edgecolor='white')
    axes[0].axvline(np.mean(all_dice), color='#ef4444', linestyle='--', linewidth=2,
                    label=f'Mean = {np.mean(all_dice):.3f}')
    axes[0].set_title('Dice Coefficient Distribution', fontweight='bold')
    axes[0].set_xlabel('Dice')
    axes[0].set_ylabel('Count')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    axes[1].hist(all_iou, bins=30, color='#10b981', alpha=0.75, edgecolor='white')
    axes[1].axvline(np.mean(all_iou), color='#ef4444', linestyle='--', linewidth=2,
                    label=f'Mean = {np.mean(all_iou):.3f}')
    axes[1].set_title('IoU Distribution', fontweight='bold')
    axes[1].set_xlabel('IoU')
    axes[1].set_ylabel('Count')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    dist_path = os.path.join(save_dir, 'metric_distribution.png')
    plt.savefig(dist_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   📊 Distribution plot saved: {dist_path}")
    
    return np.mean(all_dice), np.mean(all_iou)


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def main():
    """Main training pipeline"""
    start_time = datetime.now()
    
    print("=" * 60)
    print("🧠 Brain Tumor Segmentation — Attention U-Net")
    print("=" * 60)
    print(f"   Thời gian bắt đầu: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"   TensorFlow version: {tf.__version__}")
    
    # ============================================================
    # GPU SETUP
    # ============================================================
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            # Memory growth: TF sẽ lấy dần VRAM cần thiết (không cấp cố định)
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"   ✅ GPU detected: {gpus[0].name}")
        except RuntimeError as e:
            print(f"   ⚠️ GPU setup error: {e}")
    else:
        print("   ⚠️ No GPU detected — training on CPU (sẽ rất chậm)")
    
    # Mixed Precision (FP16) — chỉ có ý nghĩa khi có GPU
    if USE_MIXED_PRECISION and gpus:
        try:
            policy = tf.keras.mixed_precision.Policy('mixed_float16')
            tf.keras.mixed_precision.set_global_policy(policy)
            print("   ✅ Mixed precision (FP16) enabled — tăng tốc ~1.5x trên RTX 3050")
        except Exception as e:
            print(f"   ⚠️ Mixed precision không hỗ trợ, dùng FP32: {e}")
    elif not gpus:
        print("   ℹ️ CPU mode — Mixed precision đã tắt (FP16 chậm hơn trên CPU)")
    
    # Tạo thư mục output
    for d in [OUTPUT_DIR, MODEL_DIR, PLOT_DIR, PRED_DIR, LOG_DIR]:
        os.makedirs(d, exist_ok=True)
    
    # ============================================================
    # 1. SCAN DATASET
    # ============================================================
    print(f"\n{'─' * 60}")
    print("📂 Bước 1: Scan dataset...")
    print(f"{'─' * 60}")
    
    patient_map = scan_dataset(DATA_DIR)
    total_pairs = sum(len(v) for v in patient_map.values())
    print(f"   Tìm thấy {len(patient_map)} bệnh nhân, {total_pairs} cặp ảnh-mask")
    
    if total_pairs == 0:
        print("❌ Không tìm thấy dữ liệu! Kiểm tra đường dẫn:", DATA_DIR)
        sys.exit(1)
    
    # ============================================================
    # 2. SPLIT DATA
    # ============================================================
    print(f"\n{'─' * 60}")
    print(f"✂️ Bước 2: Chia dữ liệu theo bệnh nhân ({TRAIN_RATIO}/{VAL_RATIO}/{TEST_RATIO})")
    print(f"{'─' * 60}")
    
    (train_pairs, val_pairs, test_pairs,
     train_patients, val_patients, test_patients) = split_by_patient(patient_map)
    
    print(f"   Train: {len(train_patients):>3} bệnh nhân → {len(train_pairs):>5} ảnh")
    print(f"   Val:   {len(val_patients):>3} bệnh nhân → {len(val_pairs):>5} ảnh")
    print(f"   Test:  {len(test_patients):>3} bệnh nhân → {len(test_pairs):>5} ảnh")
    
    # Dataset statistics
    print("\n   📊 Thống kê dataset (trên train set):")
    stats = compute_dataset_stats(train_pairs, sample_size=200)
    print(f"      Ảnh có tumor:    {stats['tumor_count']}")
    print(f"      Ảnh không tumor: {stats['no_tumor_count']}")
    if stats.get('avg_tumor_ratio'):
        print(f"      Avg tumor area:  {stats['avg_tumor_ratio']*100:.1f}%")
    
    # ============================================================
    # 3. CREATE DATA GENERATORS
    # ============================================================
    print(f"\n{'─' * 60}")
    print(f"📦 Bước 3: Tạo Data Generators (batch_size={BATCH_SIZE})")
    print(f"{'─' * 60}")
    
    train_gen = BrainTumorDataGenerator(
        train_pairs, batch_size=BATCH_SIZE, augment=True, shuffle=True
    )
    val_gen = BrainTumorDataGenerator(
        val_pairs, batch_size=BATCH_SIZE, augment=False, shuffle=False
    )
    test_gen = BrainTumorDataGenerator(
        test_pairs, batch_size=BATCH_SIZE, augment=False, shuffle=False
    )
    
    print(f"   Train: {len(train_gen)} batches/epoch (augmentation=ON)")
    print(f"   Val:   {len(val_gen)} batches")
    print(f"   Test:  {len(test_gen)} batches")
    
    # Verify data loading
    print("\n   🔍 Verify data loading...")
    X_sample, y_sample = train_gen[0]
    print(f"      X shape: {X_sample.shape}, dtype: {X_sample.dtype}")
    print(f"      y shape: {y_sample.shape}, dtype: {y_sample.dtype}")
    print(f"      X range: [{X_sample.min():.3f}, {X_sample.max():.3f}]")
    print(f"      y unique values: {np.unique(y_sample)}")
    
    # ============================================================
    # 4. BUILD MODEL
    # ============================================================
    print(f"\n{'─' * 60}")
    print(f"🏗️ Bước 4: Build Attention U-Net")
    print(f"{'─' * 60}")
    
    model = build_attention_unet(
        input_shape=(IMG_SIZE, IMG_SIZE, IMG_CHANNELS),
        num_classes=1
    )
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=bce_dice_loss,
        metrics=[dice_coefficient, iou_metric, 'accuracy']
    )
    
    total_params = model.count_params()
    print(f"   ✅ Model built successfully!")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Input shape:  {model.input_shape}")
    print(f"   Output shape: {model.output_shape}")
    print(f"   Optimizer:    Adam (lr={LEARNING_RATE})")
    print(f"   Loss:         BCE + Dice Loss")
    print(f"   Metrics:      Dice Coefficient, IoU, Accuracy")
    
    # ============================================================
    # 5. CALLBACKS
    # ============================================================
    print(f"\n{'─' * 60}")
    print(f"📋 Bước 5: Configure Callbacks")
    print(f"{'─' * 60}")
    
    best_model_path = os.path.join(MODEL_DIR, f"{MODEL_NAME}_best.h5")
    final_model_path = os.path.join(MODEL_DIR, f"{MODEL_NAME}_final.h5")
    log_dir = os.path.join(LOG_DIR, datetime.now().strftime("%Y%m%d-%H%M%S"))
    
    callbacks = [
        # 1. EarlyStopping: Dừng khi val_dice không cải thiện
        tf.keras.callbacks.EarlyStopping(
            monitor='val_dice_coefficient',
            patience=EARLY_STOPPING_PATIENCE,
            mode='max',
            verbose=1,
            restore_best_weights=True  # Khôi phục weights tốt nhất
        ),
        # 2. ModelCheckpoint: Lưu model tốt nhất
        tf.keras.callbacks.ModelCheckpoint(
            filepath=best_model_path,
            monitor='val_dice_coefficient',
            mode='max',
            save_best_only=True,
            verbose=1
        ),
        # 3. ReduceLROnPlateau: Giảm learning rate khi loss plateau
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=REDUCE_LR_FACTOR,
            patience=REDUCE_LR_PATIENCE,
            min_lr=MIN_LEARNING_RATE,
            verbose=1
        ),
        # 4. TensorBoard: Logging cho visualization
        tf.keras.callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=0
        ),
    ]
    
    print(f"   EarlyStopping:      patience={EARLY_STOPPING_PATIENCE}, monitor=val_dice_coefficient")
    print(f"   ModelCheckpoint:    save best to {best_model_path}")
    print(f"   ReduceLROnPlateau:  patience={REDUCE_LR_PATIENCE}, factor={REDUCE_LR_FACTOR}")
    print(f"   TensorBoard:        {log_dir}")
    
    # ============================================================
    # 6. TRAINING
    # ============================================================
    print(f"\n{'═' * 60}")
    print(f"🚀 Bước 6: BẮT ĐẦU TRAINING")
    print(f"   Epochs: {EPOCHS} (EarlyStopping sẽ dừng sớm nếu cần)")
    print(f"   Batch size: {BATCH_SIZE}")
    print(f"   {len(train_gen)} batches/epoch × {EPOCHS} epochs = max {len(train_gen) * EPOCHS} iterations")
    print(f"{'═' * 60}\n")
    
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )
    
    # Lưu model cuối cùng
    model.save(final_model_path)
    
    training_time = datetime.now() - start_time
    actual_epochs = len(history.history['loss'])
    
    print(f"\n{'═' * 60}")
    print(f"✅ TRAINING HOÀN TẤT!")
    print(f"   Epochs trained: {actual_epochs}")
    print(f"   Training time:  {str(training_time).split('.')[0]}")
    print(f"   Best val_dice:  {max(history.history['val_dice_coefficient']):.4f}")
    print(f"   Best val_loss:  {min(history.history['val_loss']):.4f}")
    print(f"   Model saved:    {best_model_path}")
    print(f"{'═' * 60}")
    
    # ============================================================
    # 7. VISUALIZATIONS
    # ============================================================
    print(f"\n{'─' * 60}")
    print(f"📊 Bước 7: Tạo visualizations")
    print(f"{'─' * 60}")
    
    plot_training_history(history, PLOT_DIR)
    generate_sample_predictions(model, test_gen, PLOT_DIR)
    
    # ============================================================
    # 8. EVALUATE ON TEST SET
    # ============================================================
    print(f"\n{'─' * 60}")
    print(f"📈 Bước 8: Đánh giá trên Test Set")
    print(f"{'─' * 60}")
    
    mean_dice, mean_iou = evaluate_on_test(model, test_gen, PLOT_DIR)
    
    # ============================================================
    # FINAL SUMMARY
    # ============================================================
    total_time = datetime.now() - start_time
    
    print(f"\n{'═' * 60}")
    print(f"🎉 HOÀN TẤT — Tổng kết")
    print(f"{'═' * 60}")
    print(f"   ⏱️  Tổng thời gian:     {str(total_time).split('.')[0]}")
    print(f"   📊 Best val Dice:       {max(history.history['val_dice_coefficient']):.4f}")
    print(f"   📊 Test Dice (mean):    {mean_dice:.4f}")
    print(f"   📊 Test IoU (mean):     {mean_iou:.4f}")
    print(f"   💾 Best model:          {best_model_path}")
    print(f"   💾 Final model:         {final_model_path}")
    print(f"   📁 Plots:               {PLOT_DIR}")
    print(f"   📁 TensorBoard logs:    {log_dir}")
    print(f"\n   💡 Xem TensorBoard: tensorboard --logdir={LOG_DIR}")
    print(f"   💡 Dùng model:      python predict.py <path_to_image>")
    print(f"{'═' * 60}")


if __name__ == '__main__':
    main()
