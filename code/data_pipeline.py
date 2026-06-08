"""
Brain Tumor Segmentation — Data Pipeline
==========================================

Xử lý toàn bộ pipeline dữ liệu:
1. Scan dataset: Tìm tất cả cặp ảnh-mask
2. Split by patient: Chia dữ liệu theo bệnh nhân (tránh data leakage)
3. Data Generator: Load ảnh on-the-fly, tiết kiệm RAM
4. Data Augmentation: Tăng cường dữ liệu (đồng bộ ảnh + mask)

QUAN TRỌNG: Chia dữ liệu theo BỆNH NHÂN, không theo slice.
Nếu chia theo slice, các slice cùng bệnh nhân có thể rơi vào
cả train và test → data leakage → kết quả đẹp nhưng giả tạo!
"""

import os
import sys
import io
import glob

# Fix Windows console encoding (cp1252 không hỗ trợ emoji/unicode)
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from config import *

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf


# ============================================================
# 1. SCAN DATASET
# ============================================================

def scan_dataset(data_dir=DATA_DIR):
    """
    Scan dataset directory và tạo mapping: patient → [(image, mask), ...]
    
    Cấu trúc dataset:
        kaggle_3m/
        ├── TCGA_CS_4941_19960909/
        │   ├── TCGA_CS_4941_19960909_1.tif        (ảnh MRI 3-channel)
        │   ├── TCGA_CS_4941_19960909_1_mask.tif    (mask binary)
        │   ├── TCGA_CS_4941_19960909_2.tif
        │   ├── TCGA_CS_4941_19960909_2_mask.tif
        │   └── ...
        ├── TCGA_CS_4942_19970222/
        │   └── ...
        └── ... (110 patient folders)
    
    Returns:
        dict: {patient_id: [(img_path, mask_path), ...], ...}
    """
    patient_map = {}
    
    # Lấy danh sách thư mục bệnh nhân
    patient_dirs = sorted([
        d for d in os.listdir(data_dir) 
        if os.path.isdir(os.path.join(data_dir, d))
    ])
    
    for patient_dir in patient_dirs:
        patient_path = os.path.join(data_dir, patient_dir)
        
        # Tìm tất cả file mask
        mask_files = sorted(glob.glob(os.path.join(patient_path, "*_mask.tif")))
        
        pairs = []
        for mask_path in mask_files:
            # Suy ra đường dẫn ảnh gốc từ mask
            img_path = mask_path.replace("_mask.tif", ".tif")
            
            if os.path.exists(img_path):
                pairs.append((img_path, mask_path))
        
        if pairs:
            patient_map[patient_dir] = pairs
    
    return patient_map


# ============================================================
# 2. SPLIT BY PATIENT
# ============================================================

def split_by_patient(patient_map, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO, 
                     test_ratio=TEST_RATIO, seed=RANDOM_SEED):
    """
    Chia dữ liệu theo BỆNH NHÂN (không theo slice).
    
    Tại sao chia theo bệnh nhân?
    - Các slice MRI cùng bệnh nhân rất giống nhau
    - Nếu chia theo slice: slice 10 ở train, slice 11 ở test 
      → model "gian lận" → kết quả cao giả tạo (data leakage)
    - Chia theo bệnh nhân → mỗi bệnh nhân chỉ xuất hiện ở 1 tập duy nhất
    
    Parameters:
        patient_map: Output từ scan_dataset()
        train_ratio: Tỉ lệ train (default 0.70)
        val_ratio: Tỉ lệ validation (default 0.15)
        test_ratio: Tỉ lệ test (default 0.15)
        seed: Random seed cho reproducibility
    
    Returns:
        train_pairs, val_pairs, test_pairs: Lists of (img_path, mask_path)
        train_patients, val_patients, test_patients: Lists of patient IDs
    """
    patients = sorted(list(patient_map.keys()))
    
    # Split 1: train+val vs test
    train_val_patients, test_patients = train_test_split(
        patients, test_size=test_ratio, random_state=seed
    )
    
    # Split 2: train vs val
    val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
    train_patients, val_patients = train_test_split(
        train_val_patients, test_size=val_ratio_adjusted, random_state=seed
    )
    
    def collect_pairs(patient_list):
        """Thu thập tất cả cặp ảnh-mask từ danh sách bệnh nhân"""
        pairs = []
        for p in patient_list:
            pairs.extend(patient_map[p])
        return pairs
    
    train_pairs = collect_pairs(train_patients)
    val_pairs = collect_pairs(val_patients)
    test_pairs = collect_pairs(test_patients)
    
    return (train_pairs, val_pairs, test_pairs,
            train_patients, val_patients, test_patients)


# ============================================================
# 3. DATA AUGMENTATION
# ============================================================

def augment_pair(image, mask):
    """
    Data Augmentation — Tăng cường dữ liệu
    
    QUAN TRỌNG: Augment ảnh VÀ mask PHẢI ĐỒNG BỘ!
    Cùng flip, cùng rotate. Nếu không, mask sẽ lệch khỏi ảnh.
    
    Các phương pháp augmentation:
    1. Horizontal Flip: U não có thể ở trái hoặc phải
    2. Vertical Flip: U não có thể ở trên hoặc dưới  
    3. Rotation ±15°: U não có thể nghiêng
    4. Zoom 85-115%: U não có thể to hoặc nhỏ
    5. Brightness ±20%: Ảnh MRI có thể sáng/tối khác nhau (CHỈ ảnh, không mask)
    
    Parameters:
        image: Ảnh MRI (H, W, 3) float32 [0, 1]
        mask: Mask binary (H, W) float32 {0, 1}
    
    Returns:
        augmented_image, augmented_mask
    """
    h, w = image.shape[:2]
    
    # 1. Random Horizontal Flip
    if AUG_HORIZONTAL_FLIP and np.random.random() < AUG_PROBABILITY:
        image = np.fliplr(image).copy()
        mask = np.fliplr(mask).copy()
    
    # 2. Random Vertical Flip
    if AUG_VERTICAL_FLIP and np.random.random() < AUG_PROBABILITY:
        image = np.flipud(image).copy()
        mask = np.flipud(mask).copy()
    
    # 3. Random Rotation
    if AUG_ROTATION_RANGE > 0 and np.random.random() < AUG_PROBABILITY:
        angle = np.random.uniform(-AUG_ROTATION_RANGE, AUG_ROTATION_RANGE)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        
        image = cv2.warpAffine(image, M, (w, h), 
                               borderMode=cv2.BORDER_REFLECT_101)
        mask = cv2.warpAffine(mask, M, (w, h), 
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0,
                              flags=cv2.INTER_NEAREST)
    
    # 4. Random Zoom (Scale)
    if np.random.random() < AUG_PROBABILITY:
        zoom = np.random.uniform(*AUG_ZOOM_RANGE)
        new_h, new_w = int(h * zoom), int(w * zoom)
        
        img_zoomed = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        mask_zoomed = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        
        if zoom > 1.0:
            # Crop center
            start_h = (new_h - h) // 2
            start_w = (new_w - w) // 2
            image = img_zoomed[start_h:start_h + h, start_w:start_w + w]
            mask = mask_zoomed[start_h:start_h + h, start_w:start_w + w]
        else:
            # Pad with reflection (image) and zeros (mask)
            pad_h = (h - new_h) // 2
            pad_w = (w - new_w) // 2
            pad_h2 = h - new_h - pad_h
            pad_w2 = w - new_w - pad_w
            
            image = np.pad(img_zoomed, 
                          ((pad_h, pad_h2), (pad_w, pad_w2), (0, 0)), 
                          mode='reflect')
            mask = np.pad(mask_zoomed, 
                         ((pad_h, pad_h2), (pad_w, pad_w2)), 
                         mode='constant', constant_values=0)
    
    # 5. Random Brightness (CHỈ ảnh, KHÔNG mask)
    if np.random.random() < AUG_PROBABILITY:
        factor = np.random.uniform(*AUG_BRIGHTNESS_RANGE)
        image = np.clip(image * factor, 0.0, 1.0)
    
    # Đảm bảo mask vẫn là binary sau augmentation
    mask = (mask > 0.5).astype(np.float32)
    
    return image, mask


# ============================================================
# 4. DATA GENERATOR (Keras Sequence)
# ============================================================

class BrainTumorDataGenerator(tf.keras.utils.Sequence):
    """
    Data Generator cho Brain Tumor Segmentation
    
    Keras Sequence cho phép:
    - Load ảnh từ disk on-the-fly (tiết kiệm RAM)
    - Multi-worker loading (tăng tốc training)
    - Shuffle giữa các epoch
    - Augmentation chỉ áp dụng cho training set
    
    Parameters:
        pairs: List of (image_path, mask_path) tuples
        batch_size: Số ảnh mỗi batch
        img_size: Kích thước resize (default 256)
        channels: Số channels (default 3)
        augment: Có augmentation không (True cho train, False cho val/test)
        shuffle: Có shuffle không
    """
    
    def __init__(self, pairs, batch_size=BATCH_SIZE, img_size=IMG_SIZE, 
                 channels=IMG_CHANNELS, augment=False, shuffle=True):
        self.pairs = pairs
        self.batch_size = batch_size
        self.img_size = img_size
        self.channels = channels
        self.augment = augment
        self.shuffle = shuffle
        self.indices = np.arange(len(pairs))
        
        if self.shuffle:
            np.random.shuffle(self.indices)
    
    def __len__(self):
        """Số batches mỗi epoch"""
        return len(self.pairs) // self.batch_size
    
    def on_epoch_end(self):
        """Shuffle sau mỗi epoch (nếu shuffle=True)"""
        if self.shuffle:
            np.random.shuffle(self.indices)
    
    def __getitem__(self, idx):
        """
        Load và xử lý 1 batch
        
        Pipeline cho mỗi ảnh:
        1. Đọc ảnh .tif (3-channel BGR)
        2. Chuyển BGR → RGB
        3. Resize về IMG_SIZE × IMG_SIZE
        4. Normalize /255 → [0.0, 1.0]
        5. Augmentation (nếu training)
        """
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        
        X = np.zeros((self.batch_size, self.img_size, self.img_size, self.channels), 
                     dtype=np.float32)
        y = np.zeros((self.batch_size, self.img_size, self.img_size, MASK_CHANNELS), 
                     dtype=np.float32)
        
        for i, index in enumerate(batch_indices):
            img_path, mask_path = self.pairs[index]
            
            # ---- Load Image ----
            img = cv2.imread(img_path, cv2.IMREAD_COLOR)  # BGR 3-channel
            if img is None:
                print(f"⚠️ Cannot read image: {img_path}")
                continue
            
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)    # BGR → RGB
            img = cv2.resize(img, (self.img_size, self.img_size))
            img = img.astype(np.float32) / 255.0          # Normalize [0, 1]
            
            # ---- Load Mask ----
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)  # 1-channel
            if mask is None:
                print(f"⚠️ Cannot read mask: {mask_path}")
                continue
            
            mask = cv2.resize(mask, (self.img_size, self.img_size), 
                            interpolation=cv2.INTER_NEAREST)   # Nearest để giữ binary
            mask = (mask > 127).astype(np.float32)              # Binary threshold
            
            # ---- Augmentation ----
            if self.augment and AUGMENTATION:
                img, mask = augment_pair(img, mask)
            
            X[i] = img
            y[i] = mask[..., np.newaxis]  # Thêm channel dimension (H,W) → (H,W,1)
        
        return X, y
    
    def get_sample(self, idx):
        """Lấy 1 sample (không augment) — dùng cho visualization"""
        img_path, mask_path = self.pairs[idx]
        
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))
        img = img.astype(np.float32) / 255.0
        
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (self.img_size, self.img_size), 
                         interpolation=cv2.INTER_NEAREST)
        mask = (mask > 127).astype(np.float32)
        
        return img, mask


# ============================================================
# 5. DATASET STATISTICS
# ============================================================

def compute_dataset_stats(pairs, sample_size=100):
    """
    Tính thống kê cơ bản về dataset
    
    Returns:
        dict với các thống kê: total, tumor_count, avg_tumor_ratio, etc.
    """
    stats = {
        'total': len(pairs),
        'tumor_count': 0,
        'no_tumor_count': 0,
        'tumor_ratios': [],
    }
    
    # Sample để tính nhanh
    sample_indices = np.random.choice(len(pairs), min(sample_size, len(pairs)), replace=False)
    
    for idx in sample_indices:
        _, mask_path = pairs[idx]
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        if mask is not None:
            has_tumor = np.any(mask > 127)
            if has_tumor:
                stats['tumor_count'] += 1
                tumor_ratio = np.sum(mask > 127) / mask.size
                stats['tumor_ratios'].append(tumor_ratio)
            else:
                stats['no_tumor_count'] += 1
    
    if stats['tumor_ratios']:
        stats['avg_tumor_ratio'] = np.mean(stats['tumor_ratios'])
        stats['max_tumor_ratio'] = np.max(stats['tumor_ratios'])
        stats['min_tumor_ratio'] = np.min(stats['tumor_ratios'])
    
    return stats


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == '__main__':
    print("📂 Scanning dataset...")
    patient_map = scan_dataset()
    total = sum(len(v) for v in patient_map.values())
    print(f"   Found {len(patient_map)} patients, {total} image-mask pairs")
    
    print(f"\n✂️ Splitting data ({TRAIN_RATIO}/{VAL_RATIO}/{TEST_RATIO})...")
    train_pairs, val_pairs, test_pairs, tp, vp, tep = split_by_patient(patient_map)
    print(f"   Train: {len(tp)} patients, {len(train_pairs)} images")
    print(f"   Val:   {len(vp)} patients, {len(val_pairs)} images")
    print(f"   Test:  {len(tep)} patients, {len(test_pairs)} images")
    
    print(f"\n📊 Computing dataset stats...")
    stats = compute_dataset_stats(train_pairs)
    print(f"   Tumor images: {stats['tumor_count']}")
    print(f"   No tumor: {stats['no_tumor_count']}")
    if stats.get('avg_tumor_ratio'):
        print(f"   Avg tumor area: {stats['avg_tumor_ratio']*100:.1f}%")
    
    print(f"\n📦 Testing data generator...")
    gen = BrainTumorDataGenerator(train_pairs[:16], batch_size=4, augment=True)
    X, y = gen[0]
    print(f"   Batch shape: X={X.shape}, y={y.shape}")
    print(f"   X range: [{X.min():.3f}, {X.max():.3f}]")
    print(f"   y unique: {np.unique(y)}")
    print("\n✅ Data pipeline OK!")
