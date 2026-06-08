"""Evaluate Colab VGG16+Attention model (downloaded .h5)."""
import os, sys, time
sys.path.insert(0, r'c:\Users\ASUS\Desktop\AI')
os.chdir(r'c:\Users\ASUS\Desktop\AI')

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Conv2D, Conv2DTranspose,
    concatenate, BatchNormalization, Activation, Multiply, UpSampling2D)
from tensorflow.keras.applications import VGG16
from utils import load_split_dataset

# Rebuild model architecture
def conv_bn_relu(x, filters):
    x = Conv2D(filters, 3, padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    return x

def attention_gate(x, g, filters, prefix=""):
    Wx = Conv2D(filters, 1, padding='same', use_bias=False, name=f"{prefix}_Wx")(x)
    Wg = Conv2D(filters, 1, padding='same', use_bias=False, name=f"{prefix}_Wg")(g)
    if x.shape[1] is not None and g.shape[1] is not None:
        scale = x.shape[1] // g.shape[1]
        if scale > 1:
            Wg = UpSampling2D(size=(scale, scale), name=f"{prefix}_up")(Wg)
    psi = Activation('relu', name=f"{prefix}_relu")(Wx + Wg)
    psi = Conv2D(1, 1, padding='same', activation='sigmoid', name=f"{prefix}_psi")(psi)
    return Multiply(name=f"{prefix}_attended")([x, psi])

def decoder_block(x, skip, filters, prefix=""):
    x = Conv2DTranspose(filters, 2, strides=2, padding='same', name=f"{prefix}_upconv")(x)
    skip_att = attention_gate(skip, x, filters // 2, prefix=f"{prefix}_att")
    x = concatenate([x, skip_att], name=f"{prefix}_concat")
    x = conv_bn_relu(x, filters)
    x = conv_bn_relu(x, filters)
    return x

print('[1] Build model architecture...')
vgg = VGG16(weights='imagenet', include_top=False, input_shape=(256, 256, 3))
vgg.trainable = False
s1 = vgg.get_layer("block1_conv2").output
s2 = vgg.get_layer("block2_conv2").output
s3 = vgg.get_layer("block3_conv3").output
s4 = vgg.get_layer("block4_conv3").output
bn = vgg.get_layer("block5_conv3").output
d4 = decoder_block(bn, s4, 512, "dec4")
d3 = decoder_block(d4, s3, 256, "dec3")
d2 = decoder_block(d3, s2, 128, "dec2")
d1 = decoder_block(d2, s1, 64,  "dec1")
x = Conv2D(32, 3, padding='same')(d1)
x = conv_bn_relu(x, 32)
out = Conv2D(1, 1, activation='sigmoid', name='output')(x)
model = Model(inputs=vgg.input, outputs=out, name='UNet_VGG16_Attention')

print('[2] Load weights from Colab model...')
MODEL_PATH = r'c:\Users\ASUS\Desktop\AI\model_unet_vgg16_attention.h5'
model.load_weights(MODEL_PATH)
print(f'  Loaded: {MODEL_PATH}')

print('[3] Load test data (RGB)...')
_, _, X_test, _, _, y_test = load_split_dataset(rgb=True)
print(f'  Test: {len(X_test)} anh')

print('[4] Predict (batch_size=1)...')
t0 = time.time()
preds = model.predict(X_test, batch_size=1, verbose=1)
t1 = time.time()
ms_per_img = (t1 - t0) * 1000.0 / len(X_test)

preds_bin = (preds > 0.5).astype(np.float32)
y_bin = (y_test > 0.5).astype(np.float32)

TP = float(np.sum(y_bin * preds_bin))
TN = float(np.sum((1 - y_bin) * (1 - preds_bin)))
FP = float(np.sum((1 - y_bin) * preds_bin))
FN = float(np.sum(y_bin * (1 - preds_bin)))
smooth = 1e-6

dice = (2*TP + smooth) / (2*TP + FP + FN + smooth)
iou  = (TP + smooth) / (TP + FP + FN + smooth)
acc  = (TP + TN) / (TP + TN + FP + FN)
prec = TP / (TP + FP + smooth)
rec  = TP / (TP + FN + smooth)
spec = TN / (TN + FP + smooth)
f1   = 2 * prec * rec / (prec + rec + smooth)

print(f'\n{"="*60}')
print(f'  VGG16+Attention (Colab T4, best epoch 54)')
print(f'{"="*60}')
print(f'  Dice Coefficient : {dice:.4f} ({dice*100:.2f}%)')
print(f'  IoU Score        : {iou:.4f} ({iou*100:.2f}%)')
print(f'  Pixel Accuracy   : {acc:.4f} ({acc*100:.2f}%)')
print(f'  Precision        : {prec:.4f}')
print(f'  Recall           : {rec:.4f}')
print(f'  F1 Score         : {f1:.4f}')
print(f'  Specificity      : {spec:.4f}')
print(f'  Inference        : {ms_per_img:.2f} ms/anh')
print(f'{"="*60}')

report_dir = 'outputs/reports/unet_vgg16_attention'
os.makedirs(report_dir, exist_ok=True)
with open(os.path.join(report_dir, 'metrics_colab.txt'), 'w', encoding='utf-8') as f:
    f.write(f'MO HINH  : VGG16+Attention (Colab T4, epoch 54)\n')
    f.write(f'Dice     : {dice:.4f}\n')
    f.write(f'IoU      : {iou:.4f}\n')
    f.write(f'Accuracy : {acc:.4f}\n')
    f.write(f'Precision: {prec:.4f}\n')
    f.write(f'Recall   : {rec:.4f}\n')
    f.write(f'F1       : {f1:.4f}\n')
    f.write(f'Spec     : {spec:.4f}\n')
    f.write(f'Infer    : {ms_per_img:.2f} ms/anh\n')
print(f'\n[OK] Saved: {report_dir}/metrics_colab.txt')
