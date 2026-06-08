import os, sys
_CUDNN = r"C:\Users\ASUS\miniconda3\envs\brain-tumor\Library\bin"
if os.path.isdir(_CUDNN): os.environ["PATH"] = _CUDNN + ";" + os.environ.get("PATH","")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
# utils.py — Hàm dùng chung cho toàn bộ pipeline
import os
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')   # Non-interactive backend cho môi trường headless
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow.keras.backend as K
from config import DATASET_PATH, IMG_SIZE, SEED, TRAIN_RATIO


# =============================================================================
# --- LOAD DATASET — CHIA THEO BENH NHAN (PATIENT-LEVEL SPLIT) ---------------
# =============================================================================
# LGG dataset: moi folder = 1 benh nhan (TCGA_CS_XXXX_YYYYMMDD)
# Chia theo folder de tranh data leakage

def _load_folder(folder_path, rgb=False):
    """Load tat ca cap (anh, mask) trong 1 folder benh nhan."""
    pairs_img, pairs_mask = [], []
    for fname in sorted(os.listdir(folder_path)):
        if '_mask' in fname or not fname.endswith('.tif'):
            continue
        img_path  = os.path.join(folder_path, fname)
        mask_path = os.path.join(folder_path, fname.replace('.tif', '_mask.tif'))
        if not os.path.exists(mask_path):
            continue
        if rgb:
            img = cv2.imread(img_path, cv2.IMREAD_COLOR)
            if img is not None: img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        img  = cv2.resize(img,  IMG_SIZE)
        mask = cv2.resize(mask, IMG_SIZE, interpolation=cv2.INTER_NEAREST)
        img  = img.astype(np.float32) / 255.0
        # Z-score normalization per image (sau khi /255)
        # Khong ap dung o day — se ap dung sau augmentation de nhat quan
        mask = (mask > 127).astype(np.float32)
        if mask.sum() == 0:
            continue
        pairs_img.append(img if rgb else img[..., np.newaxis])
        pairs_mask.append(mask[..., np.newaxis])
    return pairs_img, pairs_mask


def _get_patient_dirs(dataset_path=DATASET_PATH):
    return sorted([
        os.path.join(dataset_path, d)
        for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    ])


def split_patients(dataset_path=DATASET_PATH, train_ratio=0.70, val_ratio=0.15):
    """
    Chia danh sach benh nhan (folder) thanh Train/Val/Test TRUOC khi load anh.
    Tranh data leakage: moi benh nhan chi xuat hien trong 1 tap duy nhat.
    110 benh nhan -> ~77 train / 16 val / 17 test
    """
    np.random.seed(SEED)
    folders = _get_patient_dirs(dataset_path)
    perm    = np.random.permutation(len(folders))
    folders = [folders[i] for i in perm]
    n       = len(folders)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)
    train_f = folders[:n_train]
    val_f   = folders[n_train:n_train + n_val]
    test_f  = folders[n_train + n_val:]
    print(f"  Patient split: {len(train_f)} train / {len(val_f)} val / {len(test_f)} test (benh nhan)")
    return train_f, val_f, test_f


def load_dataset(dataset_path=DATASET_PATH):
    """Load GRAYSCALE — giu lai cho tuong thich compare_models.py (split theo anh)."""
    all_imgs, all_masks = [], []
    for pdir in _get_patient_dirs(dataset_path):
        imgs, masks = _load_folder(pdir, rgb=False)
        all_imgs.extend(imgs); all_masks.extend(masks)
    print(f"[OK] Grayscale: {len(all_imgs)} cap tu {len(_get_patient_dirs(dataset_path))} benh nhan")
    return np.array(all_imgs, dtype=np.float32), np.array(all_masks, dtype=np.float32)


def load_dataset_rgb(dataset_path=DATASET_PATH):
    """Load RGB — danh cho VGG16 (tuong thich compare_models.py)."""
    all_imgs, all_masks = [], []
    for pdir in _get_patient_dirs(dataset_path):
        imgs, masks = _load_folder(pdir, rgb=True)
        all_imgs.extend(imgs); all_masks.extend(masks)
    print(f"[OK] RGB: {len(all_imgs)} cap tu {len(_get_patient_dirs(dataset_path))} benh nhan")
    return np.array(all_imgs, dtype=np.float32), np.array(all_masks, dtype=np.float32)


def load_split_dataset(dataset_path=DATASET_PATH, rgb=False):
    """
    Ham chinh: load VA chia theo BENH NHAN (khong data leakage).
    Thay the cho load_dataset() + split_data().
    Returns: X_train, X_val, X_test, y_train, y_val, y_test
    """
    train_f, val_f, test_f = split_patients(dataset_path)

    def load_folders(folders):
        imgs, masks = [], []
        for f in folders:
            i, m = _load_folder(f, rgb=rgb)
            imgs.extend(i); masks.extend(m)
        return (np.array(imgs,  dtype=np.float32) if imgs  else np.zeros((0,*IMG_SIZE,3 if rgb else 1), np.float32),
                np.array(masks, dtype=np.float32) if masks else np.zeros((0,*IMG_SIZE,1), np.float32))

    X_train, y_train = load_folders(train_f)
    X_val,   y_val   = load_folders(val_f)
    X_test,  y_test  = load_folders(test_f)
    mode = "RGB" if rgb else "Gray"
    print(f"  [{mode}] Train:{len(X_train)} | Val:{len(X_val)} | Test:{len(X_test)} anh")
    # Ap dung Z-score cho Val va Test (Train duoc xu ly trong augment_batch)
    X_val  = zscore_batch(X_val)
    X_test = zscore_batch(X_test)
    return X_train, X_val, X_test, y_train, y_val, y_test


def split_data(images, masks):
    """Giu lai de tuong thich nguoc. Khuyen dung load_split_dataset() thay the."""
    from sklearn.model_selection import train_test_split as _tts
    X_train, X_temp, y_train, y_temp = _tts(
        images, masks, test_size=(1 - TRAIN_RATIO), random_state=SEED)
    X_val, X_test, y_val, y_test = _tts(
        X_temp, y_temp, test_size=0.5, random_state=SEED)
    print(f"  Train:{len(X_train)} | Val:{len(X_val)} | Test:{len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# =============================================================================
# --- ALBUMENTATIONS AUGMENTATION — DONG THOI ANH + MASK ---------------------
# =============================================================================


def minmax_image(img: np.ndarray) -> np.ndarray:
    """
    Min-max normalization per image: (x - min) / (max - min).
    An toan hon Z-score: giu gia tri trong [0,1].
    Xu ly tot hon /255 vi moi may MRI co dai do sang khac nhau.
    """
    mn = img.min()
    mx = img.max()
    if mx - mn < 1e-8:
        return np.zeros_like(img, dtype=np.float32)
    return ((img - mn) / (mx - mn)).astype(np.float32)


def minmax_batch(X: np.ndarray) -> np.ndarray:
    """Ap dung min-max cho tung anh trong batch (N, H, W, C)."""
    return np.stack([minmax_image(x) for x in X], axis=0).astype(np.float32)


# Alias de tuong thich nguoc voi code cu
zscore_image = minmax_image
zscore_batch  = minmax_batch


def get_augmentation_pipeline(img_size=256):
    """
    Pipeline augmentation nang cao dung albumentations.
    AP DUNG DONG THOI len ca anh MRI va mask — dam bao alignment.
    Bao gom: Flip, Rotate, Zoom, Elastic Distortion, Brightness/Contrast,
             Gaussian Noise (moi) — tang robustness voi nhieu MRI.
    """
    import albumentations as A
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=15, p=0.5),
        A.RandomScale(scale_limit=0.1, p=0.4),
        A.ElasticTransform(alpha=34, sigma=5, p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
        A.GaussNoise(var_limit=(10, 50), p=0.3),   # MỚI: Gaussian noise tang robustness
        A.PadIfNeeded(min_height=img_size, min_width=img_size,
                      border_mode=0, value=0, mask_value=0, p=1.0),
        A.CenterCrop(height=img_size, width=img_size, p=1.0),
    ])


def augment_batch(X_batch, y_batch, aug_pipeline):
    """Augment 1 batch (X, y) dong thoi, ap dung Z-score sau augmentation."""
    X_out, y_out = [], []
    for i in range(len(X_batch)):
        img  = (X_batch[i] * 255).astype(np.uint8)   # [0,1] -> uint8 cho albumentations
        mask = (y_batch[i].squeeze() * 255).astype(np.uint8)
        img_in = img.squeeze() if img.shape[-1] == 1 else img
        res    = aug_pipeline(image=img_in, mask=mask)
        aug_img  = res['image'].astype(np.float32) / 255.0   # uint8 -> [0,1]
        aug_mask = (res['mask'] > 127).astype(np.float32)
        aug_img  = minmax_image(aug_img)              # Min-max per image sau augmentation
        if aug_img.ndim == 2: aug_img = aug_img[..., np.newaxis]
        X_out.append(aug_img)
        y_out.append(aug_mask[..., np.newaxis])
    return np.array(X_out, np.float32), np.array(y_out, np.float32)


def create_augmented_generator(X_train, y_train, batch_size, aug_pipeline=None, seed=42):
    """Generator yield (X_aug, y_aug) voi augmentation dong thoi. Thay ImageDataGenerator."""
    np.random.seed(seed)
    n = len(X_train)
    while True:
        idx = np.random.permutation(n)
        for start in range(0, n - batch_size + 1, batch_size):
            b   = idx[start:start + batch_size]
            X_b = X_train[b]; y_b = y_train[b]
            if aug_pipeline is not None:
                X_b, y_b = augment_batch(X_b, y_b, aug_pipeline)
            yield X_b, y_b


    """
    Đọc tất cả cặp (ảnh MRI grayscale, mask) từ toàn bộ thư mục con.
    Lọc bỏ mask toàn đen (không có khối u).

    Tham số:
        dataset_path (str): Đường dẫn thư mục gốc chứa dataset.

    Trả về:
        images (np.ndarray): shape (N, 256, 256, 1), giá trị [0, 1].
        masks  (np.ndarray): shape (N, 256, 256, 1), giá trị {0, 1}.
    """
    images, masks = [], []
    skipped = 0

    for root, dirs, files in os.walk(dataset_path):
        for fname in sorted(files):
            if '_mask' in fname or not fname.endswith('.tif'):
                continue
            img_path  = os.path.join(root, fname)
            mask_name = fname.replace('.tif', '_mask.tif')
            mask_path = os.path.join(root, mask_name)
            if not os.path.exists(mask_path):
                continue

            img  = cv2.imread(img_path,  cv2.IMREAD_GRAYSCALE)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if img is None or mask is None:
                continue

            # Resize về IMG_SIZE
            img  = cv2.resize(img,  IMG_SIZE)
            mask = cv2.resize(mask, IMG_SIZE, interpolation=cv2.INTER_NEAREST)

            # Normalize ảnh [0,1] và nhị phân hóa mask
            img  = img.astype(np.float32) / 255.0
            mask = (mask > 127).astype(np.float32)

            # Lọc bỏ mask toàn đen
            if mask.sum() == 0:
                skipped += 1
                continue

            images.append(img[..., np.newaxis])    # (256,256,1)
            masks.append(mask[..., np.newaxis])

    print(f"[OK] Grayscale: Load {len(images)} cap | Bo qua {skipped} mask trong")
    return np.array(images, dtype=np.float32), np.array(masks, dtype=np.float32)


def load_dataset_rgb(dataset_path=DATASET_PATH):
    """
    Phiên bản RGB (3 kênh) dành cho U-Net+VGG16 pretrained (ImageNet cần RGB).

    Tham số:
        dataset_path (str): Đường dẫn thư mục gốc chứa dataset.

    Trả về:
        images (np.ndarray): shape (N, 256, 256, 3), giá trị [0, 1].
        masks  (np.ndarray): shape (N, 256, 256, 1), giá trị {0, 1}.
    """
    images, masks = [], []
    skipped = 0

    for root, dirs, files in os.walk(dataset_path):
        for fname in sorted(files):
            if '_mask' in fname or not fname.endswith('.tif'):
                continue
            img_path  = os.path.join(root, fname)
            mask_name = fname.replace('.tif', '_mask.tif')
            mask_path = os.path.join(root, mask_name)
            if not os.path.exists(mask_path):
                continue

            img  = cv2.imread(img_path,  cv2.IMREAD_COLOR)     # BGR
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if img is None or mask is None:
                continue

            # Chuyển BGR → RGB và resize
            img  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img  = cv2.resize(img,  IMG_SIZE)
            mask = cv2.resize(mask, IMG_SIZE, interpolation=cv2.INTER_NEAREST)

            img  = img.astype(np.float32) / 255.0
            mask = (mask > 127).astype(np.float32)

            if mask.sum() == 0:
                skipped += 1
                continue

            images.append(img)                      # (256,256,3)
            masks.append(mask[..., np.newaxis])

    print(f"[OK] RGB: Load {len(images)} cap | Bo qua {skipped} mask trong")
    return np.array(images, dtype=np.float32), np.array(masks, dtype=np.float32)


def split_data(images, masks):
    """
    Chia dataset thành Train / Validation / Test theo tỉ lệ 70/15/15.

    Tham số:
        images (np.ndarray): Mảng ảnh đầu vào.
        masks  (np.ndarray): Mảng mask tương ứng.

    Trả về:
        X_train, X_val, X_test, y_train, y_val, y_test.
    """
    # Tách 30% ra (val + test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        images, masks, test_size=(1 - TRAIN_RATIO), random_state=SEED
    )
    # Chia đều 50/50 → mỗi phần 15%
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=SEED
    )
    print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# =============================================================================
# --- CUSTOM LOSS & METRICS ---------------------------------------------------
# =============================================================================

def dice_coefficient(y_true, y_pred, smooth=1e-6):
    """
    Dice Coefficient — đo độ tương đồng giữa mask dự đoán và ground truth.

    Công thức: Dice = (2 * |A ∩ B| + smooth) / (|A| + |B| + smooth)

    Tham số:
        y_true (Tensor): Mask thực tế.
        y_pred (Tensor): Mask dự đoán.
        smooth (float): Giá trị nhỏ tránh chia cho 0.

    Trả về:
        Dice Coefficient trong khoảng [0, 1].
    """
    y_true_f = K.flatten(K.cast(y_true, 'float32'))
    y_pred_f = K.flatten(K.cast(y_pred, 'float32'))
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)


def iou_score(y_true, y_pred, smooth=1e-6):
    """
    IoU (Intersection over Union) — tỉ lệ giao trên hợp.

    Công thức: IoU = (|A ∩ B| + smooth) / (|A ∪ B| + smooth)

    Tham số:
        y_true (Tensor): Mask thực tế.
        y_pred (Tensor): Mask dự đoán.
        smooth (float): Giá trị nhỏ tránh chia cho 0.

    Trả về:
        IoU Score trong khoảng [0, 1].
    """
    y_true_f = K.flatten(K.cast(y_true, 'float32'))
    y_pred_f = K.flatten(K.cast(y_pred, 'float32'))
    intersection = K.sum(y_true_f * y_pred_f)
    union = K.sum(y_true_f) + K.sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)


def dice_bce_loss(y_true, y_pred):
    """
    Hàm mất mát kết hợp Dice Loss và Binary Cross-Entropy.

    BCE giúp học pixel-wise, Dice giúp học cấu trúc vùng tổng thể.

    Tham số:
        y_true (Tensor): Mask thực tế.
        y_pred (Tensor): Mask dự đoán.

    Trả về:
        Tổng dice_loss + bce_loss.
    """
    dice = 1 - dice_coefficient(y_true, y_pred)
    bce  = K.mean(K.binary_crossentropy(y_true, y_pred))
    return dice + bce


# Từ điển để truyền vào custom_objects khi load model
CUSTOM_OBJECTS = {
    'dice_bce_loss'   : dice_bce_loss,
    'dice_coefficient': dice_coefficient,
    'iou_score'       : iou_score
}


def export_report(model_name, history, model, X_test, y_test, report_dir,
                  train_params=None):
    """
    Xuat toan bo tai lieu bao cao cho 1 mo hinh sau khi train xong.

    Output:
        loss_curve.png          : Loss, Dice, IoU theo epoch (3 do thi)
        sample_predictions.png  : Luoi 10 anh x 4 cot (MRI / GT / Pred / Overlay)
        metrics_summary.txt     : Toan bo chi so tren tap Test
        epoch_log.csv           : Log tung epoch
        architecture.txt        : Model summary (so tham so, layers)

    Chi so bao gom:
        - Loss, Dice, IoU (metrics chuan)
        - Pixel Accuracy, Precision, Recall, F1, Specificity
        - Inference time (ms/anh)
        - Thoi gian train, so epoch, kich thuoc model
    """
    import time as _time
    import io

    os.makedirs(report_dir, exist_ok=True)
    hist = history.history

    # =========================================================================
    # 1. LEARNING CURVES — 3 do thi: Loss / Dice / IoU + LR
    # =========================================================================
    n_plots = 3 if hist.get('iou_score') else 2
    fig, axes = plt.subplots(1, n_plots, figsize=(7 * n_plots, 5))
    fig.suptitle(f'Training History — {model_name}', fontsize=14, fontweight='bold')

    # Loss
    axes[0].plot(hist['loss'],     label='Train Loss', color='#E74C3C', linewidth=1.5)
    axes[0].plot(hist['val_loss'], label='Val Loss',   color='#E74C3C', linestyle='--', linewidth=1.5)
    axes[0].set_title('Loss (Dice + BCE)', fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Dice
    axes[1].plot(hist['dice_coefficient'],     label='Train Dice', color='#2ECC71', linewidth=1.5)
    axes[1].plot(hist['val_dice_coefficient'], label='Val Dice',   color='#2ECC71', linestyle='--', linewidth=1.5)
    best_epoch = int(np.argmax(hist['val_dice_coefficient'])) + 1
    best_dice  = max(hist['val_dice_coefficient'])
    axes[1].axvline(x=best_epoch - 1, color='gray', linestyle=':', alpha=0.7,
                    label=f'Best epoch={best_epoch} ({best_dice:.3f})')
    axes[1].set_title('Dice Coefficient', fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Dice')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # IoU
    if n_plots == 3:
        axes[2].plot(hist.get('iou_score', []),     label='Train IoU', color='#3498DB', linewidth=1.5)
        axes[2].plot(hist.get('val_iou_score', []), label='Val IoU',   color='#3498DB', linestyle='--', linewidth=1.5)
        axes[2].set_title('IoU Score', fontweight='bold')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('IoU')
        axes[2].legend()
        axes[2].grid(alpha=0.3)

    plt.tight_layout()
    curve_path = os.path.join(report_dir, 'loss_curve.png')
    plt.savefig(curve_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Learning curves saved: {curve_path}")

    # =========================================================================
    # 2. PREDICTION GRID — 10 anh x 4 cot (MRI / GT / Pred / Overlay)
    # =========================================================================
    np.random.seed(SEED)
    n_samples = min(10, len(X_test))
    idxs  = np.random.choice(len(X_test), n_samples, replace=False)
    preds = model.predict(X_test[idxs], batch_size=1, verbose=0)

    fig, axes = plt.subplots(n_samples, 4, figsize=(16, n_samples * 3.5))
    fig.suptitle(f'Sample Predictions — {model_name}\n(MRI | Ground Truth | Prediction | Overlay)',
                 fontsize=13, fontweight='bold')

    col_labels = ['Input MRI', 'Ground Truth', 'Predicted Mask', 'Overlay (GT=green, Pred=red)']
    for col, lbl in enumerate(col_labels):
        if n_samples > 1:
            axes[0][col].set_title(lbl, fontsize=10, fontweight='bold', pad=6)
        else:
            axes[col].set_title(lbl, fontsize=10, fontweight='bold', pad=6)

    for row, idx in enumerate(idxs):
        img  = X_test[idx].squeeze()
        gt   = y_test[idx].squeeze()
        pred = (preds[row].squeeze() > 0.5).astype(np.float32)

        # Dice cho tung anh
        dice_val = (2 * (gt * pred).sum() + 1e-6) / (gt.sum() + pred.sum() + 1e-6)

        # Overlay: nen gray, GT=xanh la, Pred=do
        if img.ndim == 2:
            overlay = np.stack([img, img, img], axis=-1)
        else:
            overlay = img.copy()
        overlay_show = overlay.copy()
        overlay_show[gt   > 0.5, 1] = np.clip(overlay_show[gt   > 0.5, 1] + 0.5, 0, 1)  # GT: green channel
        overlay_show[pred > 0.5, 0] = np.clip(overlay_show[pred > 0.5, 0] + 0.5, 0, 1)  # Pred: red channel

        ax_row = axes[row] if n_samples > 1 else axes

        ax_row[0].imshow(img,          cmap='gray');  ax_row[0].axis('off')
        ax_row[0].set_ylabel(f'Dice={dice_val:.3f}', fontsize=9, rotation=0, labelpad=45)
        ax_row[1].imshow(gt,           cmap='gray');  ax_row[1].axis('off')
        ax_row[2].imshow(pred,         cmap='gray');  ax_row[2].axis('off')
        ax_row[3].imshow(overlay_show);               ax_row[3].axis('off')

    plt.tight_layout()
    pred_path = os.path.join(report_dir, 'sample_predictions.png')
    plt.savefig(pred_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Prediction grid (10 anh x 4 cot) saved: {pred_path}")

    # =========================================================================
    # 3. DO CHI SO DAY DU TREN TEST SET (pixel-level)
    # =========================================================================
    # Inference time
    t_start   = _time.time()
    all_preds = model.predict(X_test, batch_size=1, verbose=0)
    t_end     = _time.time()
    infer_ms  = (t_end - t_start) * 1000.0 / len(X_test)   # ms/anh

    # Nhi phan hoa
    all_preds_bin = (all_preds > 0.5).astype(np.float32)
    y_true_bin    = (y_test    > 0.5).astype(np.float32)

    # Pixel-level TP, TN, FP, FN (tren toan bo test set)
    TP = float(np.sum(y_true_bin * all_preds_bin))
    TN = float(np.sum((1 - y_true_bin) * (1 - all_preds_bin)))
    FP = float(np.sum((1 - y_true_bin) * all_preds_bin))
    FN = float(np.sum(y_true_bin * (1 - all_preds_bin)))

    smooth = 1e-6
    pixel_accuracy  = (TP + TN) / (TP + TN + FP + FN + smooth)
    precision       = TP / (TP + FP + smooth)
    recall          = TP / (TP + FN + smooth)   # Sensitivity
    specificity     = TN / (TN + FP + smooth)
    f1_score        = 2 * precision * recall / (precision + recall + smooth)
    dice_score      = (2 * TP + smooth) / (2 * TP + FP + FN + smooth)
    iou_score_val   = (TP + smooth) / (TP + FP + FN + smooth)

    # Cung lay tu model.evaluate de co loss
    test_results  = model.evaluate(X_test, y_test, batch_size=1, verbose=0)
    test_loss     = test_results[0]

    metrics_dict = {
        'Model'             : model_name,
        'Loss'              : round(test_loss,      4),
        'Dice Coefficient'  : round(dice_score,     4),
        'IoU Score'         : round(iou_score_val,  4),
        'Pixel Accuracy'    : round(pixel_accuracy, 4),
        'Precision'         : round(precision,      4),
        'Recall (Sensitivity)': round(recall,       4),
        'Specificity'       : round(specificity,    4),
        'F1 Score'          : round(f1_score,       4),
        'Inference (ms/img)': round(infer_ms,       2),
        'Params (M)'        : round(model.count_params() / 1e6, 2),
        'Test Samples'      : len(X_test),
        'Best Val Dice Epoch': best_epoch,
        'Total Epochs'      : len(hist['loss']),
        'TP_pixels'         : int(TP),
        'TN_pixels'         : int(TN),
        'FP_pixels'         : int(FP),
        'FN_pixels'         : int(FN),
    }

    # =========================================================================
    # 4. METRICS SUMMARY TXT — day du, dan duoc vao bao cao
    # =========================================================================
    hp = train_params or {}
    metrics_text = f"""
{'='*60}
MO HINH  : {model_name}
{'='*60}

[1] KET QUA TREN TAP TEST ({len(X_test)} mau)
{'-'*60}
  Loss (Dice+BCE)       : {test_loss:.6f}
  Dice Coefficient      : {dice_score:.4f}  ({dice_score*100:.2f}%)
  IoU (Jaccard)         : {iou_score_val:.4f}  ({iou_score_val*100:.2f}%)
  Pixel Accuracy        : {pixel_accuracy:.4f}  ({pixel_accuracy*100:.2f}%)
  Precision             : {precision:.4f}  ({precision*100:.2f}%)
  Recall (Sensitivity)  : {recall:.4f}  ({recall*100:.2f}%)
  Specificity           : {specificity:.4f}  ({specificity*100:.2f}%)
  F1 Score              : {f1_score:.4f}  ({f1_score*100:.2f}%)

[2] PHAN TICH PIXEL (Confusion Matrix)
{'-'*60}
  True  Positive (TP)   : {int(TP):,}   (doan dung khoi u)
  True  Negative (TN)   : {int(TN):,}   (doan dung nen)
  False Positive (FP)   : {int(FP):,}   (bao dong gia)
  False Negative (FN)   : {int(FN):,}   (bo sot khoi u)

[3] HIEU SUAT TINH TOAN
{'-'*60}
  Inference time        : {infer_ms:.2f} ms/anh
  Tong so tham so       : {model.count_params():,} ({model.count_params()/1e6:.2f} M)

[4] QUA TRINH TRAIN
{'-'*60}
  Best epoch (val_dice) : {best_epoch} / {len(hist['loss'])}
  Best val Dice         : {best_dice:.4f}  ({best_dice*100:.2f}%)
  Best val IoU          : {max(hist.get('val_iou_score', [0])):.4f}
{'='*60}
"""
    txt_path = os.path.join(report_dir, 'metrics_summary.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(metrics_text)
    print(metrics_text)
    print(f"  [OK] Metrics summary saved: {txt_path}")

    # =========================================================================
    # 5. EPOCH LOG CSV — dan duoc vao bang Excel / Word
    # =========================================================================
    n_epochs = len(hist['loss'])
    df_log = pd.DataFrame({
        'epoch'     : range(1, n_epochs + 1),
        'train_loss': [round(v, 6) for v in hist['loss']],
        'val_loss'  : [round(v, 6) for v in hist['val_loss']],
        'train_dice': [round(v, 4) for v in hist['dice_coefficient']],
        'val_dice'  : [round(v, 4) for v in hist['val_dice_coefficient']],
        'train_iou' : [round(v, 4) for v in hist.get('iou_score',     [0] * n_epochs)],
        'val_iou'   : [round(v, 4) for v in hist.get('val_iou_score', [0] * n_epochs)],
        'lr'        : [round(v, 8) for v in hist.get('lr', [0] * n_epochs)],
    })
    csv_path = os.path.join(report_dir, 'epoch_log.csv')
    df_log.to_csv(csv_path, index=False)
    print(f"  [OK] Epoch log CSV saved: {csv_path}")

    # =========================================================================
    # 6. ARCHITECTURE TXT — mo ta kien truc model
    # =========================================================================
    arch_buf = io.StringIO()
    model.summary(print_fn=lambda x: arch_buf.write(x + '\n'))
    arch_text = arch_buf.getvalue()
    arch_path = os.path.join(report_dir, 'architecture.txt')
    with open(arch_path, 'w', encoding='utf-8') as f:
        f.write(f"MODEL: {model_name}\n")
        f.write(f"Total parameters: {model.count_params():,}\n")
        f.write(f"Trainable params : {sum(p.numpy().size for p in model.trainable_weights):,}\n\n")
        f.write(arch_text)
    print(f"  [OK] Architecture saved: {arch_path}")

    return metrics_dict

