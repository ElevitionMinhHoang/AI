"""
Brain Tumor Segmentation — Prediction Script
==============================================

Dùng model đã train để dự đoán mask khối u từ ảnh MRI mới.

Usage:
    python predict.py <image_path>
    python predict.py <image_path> --output mask_output.png
    python predict.py <image_path> --threshold 0.3 --no-show

Ví dụ:
    python predict.py kaggle_3m/TCGA_CS_4941_19960909/TCGA_CS_4941_19960909_10.tif
    python predict.py my_mri_image.tif -o result_mask.png

Pipeline:
    1. Load model (model_unet.h5)
    2. Đọc ảnh MRI
    3. Tiền xử lý (resize 256×256, normalize /255) — PHẢI GIỐNG lúc train!
    4. Predict → probability map (0.0 → 1.0) cho mỗi pixel
    5. Threshold 0.5 → binary mask (0 hoặc 1)
    6. Lưu/hiển thị kết quả
"""

import os
import sys
import io

# Fix Windows console encoding (cp1252 không hỗ trợ emoji/unicode)
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import argparse
import numpy as np
import cv2

# Thêm project root vào path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *


def load_trained_model(model_path=None):
    """
    Load model đã train với custom objects (Dice loss, IoU)
    
    Parameters:
        model_path: Đường dẫn tới file .h5 (default: output/models/..._best.h5)
    
    Returns:
        Keras Model
    """
    import tensorflow as tf
    
    if model_path is None:
        model_path = os.path.join(MODEL_DIR, f"{MODEL_NAME}_best.h5")
    
    if not os.path.exists(model_path):
        # Thử tìm model khác
        alt_path = os.path.join(MODEL_DIR, f"{MODEL_NAME}_final.h5")
        if os.path.exists(alt_path):
            model_path = alt_path
        else:
            raise FileNotFoundError(
                f"Không tìm thấy model!\n"
                f"Đã tìm: {model_path}\n"
                f"Và:     {alt_path}\n"
                f"Hãy chạy train_model.py trước."
            )
    
    # Custom objects cần thiết để load model
    def dice_coefficient(y_true, y_pred, smooth=1e-6):
        y_true_f = tf.keras.backend.flatten(y_true)
        y_pred_f = tf.keras.backend.flatten(y_pred)
        intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
        return (2.0 * intersection + smooth) / (
            tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth
        )
    
    def dice_loss(y_true, y_pred):
        return 1.0 - dice_coefficient(y_true, y_pred)
    
    def bce_dice_loss(y_true, y_pred):
        bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
        return bce + dice_loss(y_true, y_pred)
    
    def iou_metric(y_true, y_pred, smooth=1e-6):
        y_pred_binary = tf.cast(y_pred > 0.5, tf.float32)
        intersection = tf.keras.backend.sum(y_true * y_pred_binary)
        union = tf.keras.backend.sum(y_true) + tf.keras.backend.sum(y_pred_binary) - intersection
        return (intersection + smooth) / (union + smooth)
    
    custom_objects = {
        'dice_coefficient': dice_coefficient,
        'dice_loss': dice_loss,
        'bce_dice_loss': bce_dice_loss,
        'iou_metric': iou_metric
    }
    
    model = tf.keras.models.load_model(model_path, custom_objects=custom_objects)
    print(f"✅ Model loaded: {model_path}")
    return model


def predict_single(model, image_path, threshold=THRESHOLD, save_path=None, show=True):
    """
    Predict mask cho 1 ảnh MRI
    
    Pipeline (PHẢI GIỐNG lúc train!):
        1. Load ảnh (BGR 3-channel)
        2. Chuyển BGR → RGB
        3. Resize về 256×256
        4. Normalize /255 → [0.0, 1.0]
        5. Reshape thêm batch dimension: (256,256,3) → (1,256,256,3)
        6. model.predict → probability map (1,256,256,1)
        7. Threshold > 0.5 → binary mask
    
    Parameters:
        model: Loaded Keras model
        image_path: Đường dẫn ảnh MRI (.tif, .png, .jpg)
        threshold: Ngưỡng phân loại (default 0.5)
        save_path: Đường dẫn lưu mask output (optional)
        show: Hiển thị kết quả matplotlib (default True)
    
    Returns:
        binary_mask: Mask nhị phân (H, W) uint8 {0, 1}
        probability_map: Probability map (256, 256) float32 [0, 1]
    """
    # 1. Load ảnh
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Không thể đọc ảnh: {image_path}")
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    original_h, original_w = img_rgb.shape[:2]
    
    # 2. Tiền xử lý (GIỐNG lúc train!)
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    img_normalized = img_resized.astype(np.float32) / 255.0
    img_input = np.expand_dims(img_normalized, axis=0)  # (1, 256, 256, 3)
    
    # 3. Predict
    prediction = model.predict(img_input, verbose=0)  # (1, 256, 256, 1)
    prob_map = prediction[0, :, :, 0]  # (256, 256) ∈ [0, 1]
    
    # 4. Apply threshold
    binary_mask = (prob_map > threshold).astype(np.uint8)
    
    # 5. Resize mask về kích thước gốc (nếu cần)
    if (original_h, original_w) != (IMG_SIZE, IMG_SIZE):
        binary_mask_full = cv2.resize(
            binary_mask, (original_w, original_h), 
            interpolation=cv2.INTER_NEAREST
        )
    else:
        binary_mask_full = binary_mask
    
    # 6. Save
    if save_path:
        cv2.imwrite(save_path, binary_mask_full * 255)
        print(f"✅ Mask saved: {save_path}")
    
    # 7. Display
    if show:
        import matplotlib
        matplotlib.use('TkAgg')
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle('Brain Tumor Segmentation — Prediction Result', 
                     fontsize=13, fontweight='bold')
        
        # Original
        axes[0].imshow(img_resized.astype(np.float32) / 255.0)
        axes[0].set_title('Original MRI')
        axes[0].axis('off')
        
        # Probability map
        im = axes[1].imshow(prob_map, cmap='hot', vmin=0, vmax=1)
        axes[1].set_title('Probability Map')
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
        
        # Binary mask
        axes[2].imshow(binary_mask, cmap='gray')
        tumor_pct = np.sum(binary_mask) / binary_mask.size * 100
        axes[2].set_title(f'Binary Mask (t={threshold}, area={tumor_pct:.1f}%)')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    # Thông tin kết quả
    tumor_pixels = np.sum(binary_mask)
    total_pixels = binary_mask.size
    tumor_detected = tumor_pixels > 0
    
    return binary_mask_full, prob_map


def predict_and_compare(model, image_path, mask_path=None, threshold=THRESHOLD):
    """
    Predict VÀ so sánh với Ground Truth (nếu có mask)
    
    Hiển thị 4 cột: Original | GT | Prediction | Overlay
    """
    import matplotlib
    matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt
    
    # Load và predict
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    img_norm = img_resized.astype(np.float32) / 255.0
    
    pred = model.predict(np.expand_dims(img_norm, 0), verbose=0)
    pred_mask = (pred[0, :, :, 0] > threshold).astype(np.float32)
    
    if mask_path and os.path.exists(mask_path):
        # Có Ground Truth → so sánh
        gt = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        gt = cv2.resize(gt, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        gt = (gt > 127).astype(np.float32)
        
        # Tính Dice
        inter = np.sum(gt * pred_mask)
        s = np.sum(gt) + np.sum(pred_mask)
        dice = (2 * inter + 1e-6) / (s + 1e-6) if s > 0 else 1.0
        iou_val = (inter + 1e-6) / (s - inter + 1e-6) if s > 0 else 1.0
        
        fig, axes = plt.subplots(1, 4, figsize=(18, 5))
        fig.suptitle(f'Dice = {dice:.4f} | IoU = {iou_val:.4f}', 
                     fontsize=13, fontweight='bold')
        
        axes[0].imshow(img_norm)
        axes[0].set_title('Original MRI')
        axes[0].axis('off')
        
        axes[1].imshow(gt, cmap='Reds', vmin=0, vmax=1)
        axes[1].set_title(f'Ground Truth ({int(np.sum(gt))} px)')
        axes[1].axis('off')
        
        axes[2].imshow(pred_mask, cmap='Blues', vmin=0, vmax=1)
        axes[2].set_title(f'Prediction ({int(np.sum(pred_mask))} px)')
        axes[2].axis('off')
        
        overlay = img_norm.copy()
        overlay[:, :, 1] = np.clip(overlay[:, :, 1] + gt * 0.4, 0, 1)
        overlay[:, :, 0] = np.clip(overlay[:, :, 0] + pred_mask * 0.4, 0, 1)
        axes[3].imshow(overlay)
        axes[3].set_title('Overlay (G=GT, R=Pred)')
        axes[3].axis('off')
        
        plt.tight_layout()
        plt.show()
        
        print(f"\n📊 Metrics:")
        print(f"   Dice Coefficient: {dice:.4f}")
        print(f"   IoU:              {iou_val:.4f}")
    else:
        # Không có GT → chỉ hiện prediction
        predict_single(model, image_path, threshold=threshold, show=True)


def main():
    parser = argparse.ArgumentParser(
        description='🧠 Brain Tumor Segmentation — Predict',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
  python predict.py kaggle_3m/TCGA_CS_4941_19960909/TCGA_CS_4941_19960909_10.tif
  python predict.py my_image.tif --output result.png
  python predict.py my_image.tif --threshold 0.3
  python predict.py image.tif --mask mask.tif   (so sánh với GT)
        """
    )
    parser.add_argument('image_path', help='Đường dẫn ảnh MRI (.tif, .png, .jpg)')
    parser.add_argument('--model', '-m', default=None, 
                        help='Đường dẫn model .h5 (default: output/models/...best.h5)')
    parser.add_argument('--output', '-o', default=None, 
                        help='Đường dẫn lưu mask output')
    parser.add_argument('--threshold', '-t', type=float, default=THRESHOLD,
                        help=f'Ngưỡng phân loại (default: {THRESHOLD})')
    parser.add_argument('--mask', default=None,
                        help='Đường dẫn Ground Truth mask (để so sánh)')
    parser.add_argument('--no-show', action='store_true',
                        help='Không hiển thị kết quả (chỉ lưu file)')
    
    args = parser.parse_args()
    
    # Kiểm tra file tồn tại
    if not os.path.exists(args.image_path):
        print(f"❌ Không tìm thấy ảnh: {args.image_path}")
        sys.exit(1)
    
    # Load model
    print(f"\n{'═' * 50}")
    print(f"🧠 Brain Tumor Segmentation — Prediction")
    print(f"{'═' * 50}")
    
    model = load_trained_model(args.model)
    
    # Predict
    if args.mask:
        predict_and_compare(model, args.image_path, args.mask, args.threshold)
    else:
        mask, prob_map = predict_single(
            model, args.image_path,
            threshold=args.threshold,
            save_path=args.output,
            show=not args.no_show
        )
        
        # Print results
        tumor_pixels = np.sum(mask)
        total_pixels = mask.size
        
        print(f"\n{'─' * 50}")
        print(f"📊 Kết quả Prediction:")
        print(f"   Ảnh:            {args.image_path}")
        print(f"   Tumor detected: {'✅ CÓ' if tumor_pixels > 0 else '❌ KHÔNG'}")
        print(f"   Tumor pixels:   {tumor_pixels:,} / {total_pixels:,}")
        print(f"   Tumor area:     {tumor_pixels / total_pixels * 100:.2f}%")
        print(f"   Threshold:      {args.threshold}")
        if args.output:
            print(f"   Output saved:   {args.output}")
        print(f"{'─' * 50}")


if __name__ == '__main__':
    main()
