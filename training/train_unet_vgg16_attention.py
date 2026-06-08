import os, sys
_CUDNN = r"C:\Users\ASUS\miniconda3\envs\brain-tumor\Library\bin"
if os.path.isdir(_CUDNN): os.environ["PATH"] = _CUDNN + ";" + os.environ.get("PATH","")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
# train_unet_vgg16_attention.py — U-Net + VGG16 + Attention Gate
"""
Ket hop:
  - VGG16 pretrained (encoder manh, hoc tu 14 trieu anh ImageNet)
  - Attention Gate (decoder thong minh, tap trung vao vung khoi u)

CHAY: python train_unet_vgg16_attention.py
OUTPUT: outputs/models/model_unet_vgg16_attention.h5
        outputs/reports/unet_vgg16_attention/
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (Input, Conv2D, Conv2DTranspose,
    concatenate, BatchNormalization, Activation, Multiply, UpSampling2D)
from tensorflow.keras.applications import VGG16
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from config import SEED, OUTPUT_PATH, LOG_PATH, IMG_SIZE, BATCH_VGG16
from utils import (load_split_dataset, get_augmentation_pipeline,
                   create_augmented_generator, dice_bce_loss,
                   dice_coefficient, iou_score, export_report, CUSTOM_OBJECTS)

np.random.seed(SEED)
tf.random.set_seed(SEED)

# --- Cau hinh ----------------------------------------------------------------
MODEL_NAME    = "U-Net + VGG16 + Attention"
MODEL_SAVE    = os.path.join(OUTPUT_PATH, "models", "model_unet_vgg16_attention.h5")
REPORT_DIR    = os.path.join(OUTPUT_PATH, "reports", "unet_vgg16_attention")
EPOCHS_FROZEN = 20
EPOCHS_FINE   = 60
BATCH         = BATCH_VGG16   # 2 cho 256x256 RTX 3050
LR_FROZEN     = 1e-4
LR_FINETUNE   = 1e-5


# --- Conv block --------------------------------------------------------------

def conv_bn_relu(x, filters, prefix=""):
    """Conv2D -> BatchNormalization -> ReLU."""
    x = Conv2D(filters, 3, padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    return x


# --- Attention Gate -----------------------------------------------------------

def attention_gate(x, g, filters, prefix=""):
    """
    Attention Gate: loc chi giu vung quan trong tu skip connection.

    x: skip connection tu encoder (chi tiet nhung on)
    g: gating signal tu decoder  (biet "u o dau" nhung mo)

    Cong thuc:
        psi = sigmoid( W_x(x) + W_g(g) )
        output = x * psi   # Chi giu phan duoc chu y
    """
    Wx = Conv2D(filters, 1, padding='same', use_bias=False,
                name=f"{prefix}_Wx")(x)
    Wg = Conv2D(filters, 1, padding='same', use_bias=False,
                name=f"{prefix}_Wg")(g)

    # Upsample gating signal len bang kich thuoc x (neu can)
    if x.shape[1] is not None and g.shape[1] is not None:
        scale = x.shape[1] // g.shape[1]
        if scale > 1:
            Wg = UpSampling2D(size=(scale, scale), name=f"{prefix}_up")(Wg)

    psi = Activation('relu', name=f"{prefix}_relu")(Wx + Wg)
    psi = Conv2D(1, 1, padding='same', activation='sigmoid',
                 name=f"{prefix}_psi")(psi)

    attended = Multiply(name=f"{prefix}_attended")([x, psi])
    return attended


def decoder_block_attention(x, skip, filters, prefix=""):
    """Decoder block voi Attention Gate tren skip connection."""
    x = Conv2DTranspose(filters, 2, strides=2, padding='same',
                        name=f"{prefix}_upconv")(x)
    # Attention Gate: loc skip truoc khi concat
    skip_att = attention_gate(skip, x, filters // 2, prefix=f"{prefix}_att")
    x = concatenate([x, skip_att], name=f"{prefix}_concat")
    x = conv_bn_relu(x, filters, prefix=f"{prefix}_c1")
    x = conv_bn_relu(x, filters, prefix=f"{prefix}_c2")
    return x


# --- Kien truc: VGG16 Encoder + Attention Decoder ----------------------------

def build_unet_vgg16_attention(input_shape=(*IMG_SIZE, 3)):
    """
    U-Net voi:
      - Encoder: VGG16 pretrained ImageNet (dong bang -> fine-tune)
      - Decoder: Attention Gate tai moi skip connection

    Skip connections:
        block1_conv2: 256x256x64
        block2_conv2: 128x128x128
        block3_conv3: 64x64x256
        block4_conv3: 32x32x512
        block5_conv3: 16x16x512  <- Bottleneck
    """
    vgg_base = VGG16(weights='imagenet', include_top=False, input_shape=input_shape)
    vgg_base.trainable = False

    skip1 = vgg_base.get_layer("block1_conv2").output   # 256x256x64
    skip2 = vgg_base.get_layer("block2_conv2").output   # 128x128x128
    skip3 = vgg_base.get_layer("block3_conv3").output   # 64x64x256
    skip4 = vgg_base.get_layer("block4_conv3").output   # 32x32x512
    bottleneck = vgg_base.get_layer("block5_conv3").output  # 16x16x512

    # Decoder voi Attention Gates
    d4 = decoder_block_attention(bottleneck, skip4, 512, prefix="dec4")   # 16->32
    d3 = decoder_block_attention(d4,         skip3, 256, prefix="dec3")   # 32->64
    d2 = decoder_block_attention(d3,         skip2, 128, prefix="dec2")   # 64->128
    d1 = decoder_block_attention(d2,         skip1, 64,  prefix="dec1")   # 128->256

    x = Conv2D(32, 3, padding='same')(d1)
    x = conv_bn_relu(x, 32, prefix="dec_final")
    outputs = Conv2D(1, 1, activation='sigmoid', name='output')(x)

    model = Model(inputs=vgg_base.input, outputs=outputs, name='UNet_VGG16_Attention')
    return model, vgg_base


# --- Merged History -----------------------------------------------------------

class MergedHistory:
    """Gop lich su 2 giai doan train thanh 1 object."""
    def __init__(self, h1, h2):
        all_keys = set(list(h1.history.keys()) + list(h2.history.keys()))
        self.history = {}
        for k in all_keys:
            v1 = h1.history.get(k, [])
            v2 = h2.history.get(k, [])
            self.history[k] = v1 + v2


# --- Main --------------------------------------------------------------------

def main():
    print(f"\n{'='*62}")
    print(f"  [TRAIN] {MODEL_NAME}")
    print(f"{'='*62}\n")
    t0 = time.time()

    print("[B1] Load RGB + patient-level split (256x256 + MinMax)...")
    X_train, X_val, X_test, y_train, y_val, y_test = load_split_dataset(rgb=True)

    print("[B2] Cau hinh Augmentation (256x256, Elastic + GaussNoise)...")
    aug = get_augmentation_pipeline(img_size=IMG_SIZE[0])

    print("[B3] Xay dung U-Net + VGG16 + Attention Gate...")
    model, vgg_base = build_unet_vgg16_attention(input_shape=(*IMG_SIZE, 3))
    print(f"  Tong tham so: {model.count_params():,} ({model.count_params()/1e6:.2f}M)")

    os.makedirs(os.path.dirname(MODEL_SAVE), exist_ok=True)
    steps_per_epoch = max(1, len(X_train) // BATCH)

    # --- GIAI DOAN 1: VGG16 dong bang — chi train decoder + attention --------
    print(f"\n{'-'*62}")
    print(f"  GIAI DOAN 1: VGG16 FROZEN — {EPOCHS_FROZEN} epochs, batch={BATCH}")
    print(f"{'-'*62}\n")

    vgg_base.trainable = False
    model.compile(optimizer=Adam(LR_FROZEN), loss=dice_bce_loss,
                  metrics=[dice_coefficient, iou_score])

    cb1 = [
        ModelCheckpoint(MODEL_SAVE,
                        monitor='val_dice_coefficient', mode='max',
                        save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_dice_coefficient', mode='max',
                      patience=8, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=4, min_lr=1e-7, verbose=1),
    ]

    hist1 = model.fit(
        create_augmented_generator(X_train, y_train, BATCH, aug_pipeline=aug, seed=SEED),
        steps_per_epoch=steps_per_epoch,
        validation_data=(X_val, y_val),
        validation_batch_size=BATCH,
        epochs=EPOCHS_FROZEN,
        callbacks=cb1,
        workers=1,
        use_multiprocessing=False,
        verbose=1
    )
    phase1_epochs = len(hist1.history['loss'])
    print(f"\n  [OK] Giai doan 1 xong sau {phase1_epochs} epochs.")

    # --- GIAI DOAN 2: Unfreeze VGG16 — fine-tune toan bo --------------------
    print(f"\n{'-'*62}")
    print(f"  GIAI DOAN 2: UNFREEZE VGG16 — fine-tune {EPOCHS_FINE} epochs")
    print(f"{'-'*62}\n")

    # Chi unfreeze block4 + block5 (tiet kiem VRAM cho RTX 3050)
    vgg_base.trainable = True
    for layer in vgg_base.layers:
        if 'block4' in layer.name or 'block5' in layer.name:
            layer.trainable = True
        else:
            layer.trainable = False

    trainable_count = sum(1 for l in model.layers if l.trainable)
    print(f"  Unfreeze block4+block5: {trainable_count} layers trainable")

    model.compile(
        optimizer=Adam(LR_FINETUNE),
        loss=dice_bce_loss,
        metrics=[dice_coefficient, iou_score]
    )

    cb2 = [
        ModelCheckpoint(MODEL_SAVE,
                        monitor='val_dice_coefficient', mode='max',
                        save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_dice_coefficient', mode='max',
                      patience=12, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=5, min_lr=1e-8, verbose=1),
    ]

    total_epochs = phase1_epochs + EPOCHS_FINE
    hist2 = model.fit(
        create_augmented_generator(X_train, y_train, BATCH, aug_pipeline=aug, seed=SEED),
        steps_per_epoch=steps_per_epoch,
        validation_data=(X_val, y_val),
        validation_batch_size=BATCH,
        epochs=total_epochs,
        initial_epoch=phase1_epochs,
        callbacks=cb2,
        workers=1,
        use_multiprocessing=False,
        verbose=1
    )

    merged = MergedHistory(hist1, hist2)

    print(f"\n[B5] Load best model va xuat bao cao...")
    best_model = load_model(MODEL_SAVE, custom_objects=CUSTOM_OBJECTS)
    metrics = export_report(MODEL_NAME, merged, best_model, X_test, y_test, REPORT_DIR)

    elapsed = (time.time() - t0) / 60.0
    print(f"\n{'='*62}")
    print(f"  [OK] {MODEL_NAME} HOAN THANH!")
    print(f"  Thoi gian: {elapsed:.1f} phut")
    print(f"  Dice     : {metrics['Dice Coefficient']:.4f} ({metrics['Dice Coefficient']*100:.2f}%)")
    print(f"  IoU      : {metrics['IoU Score']:.4f}")
    print(f"  Model    : {MODEL_SAVE}")
    print(f"{'='*62}\n")

    os.makedirs(LOG_PATH, exist_ok=True)
    with open(os.path.join(LOG_PATH, "master.log"), 'a', encoding='utf-8') as f:
        f.write(f"[{MODEL_NAME}] Dice={metrics['Dice Coefficient']:.4f} "
                f"IoU={metrics['IoU Score']:.4f} Time={elapsed:.1f}min\n")


if __name__ == '__main__':
    main()
