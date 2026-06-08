# Brain Tumor Segmentation
## Phân đoạn khối u não trên ảnh MRI sử dụng Deep Learning

### Mô hình: U-Net + VGG16 (ImageNet) + Attention Gate
- **Dice Score**: 90.28%
- **IoU**: 83.43%
- **Dataset**: LGG MRI Segmentation (Kaggle)
- **Framework**: TensorFlow / Keras

---

## 📁 Cấu trúc thư mục

```
├── preprocessing/          # Tiền xử lý dữ liệu
│   ├── config.py           # Cấu hình hyperparameters
│   └── data_utils.py       # Load data, augmentation, preprocessing
│
├── training/               # Huấn luyện mô hình
│   ├── train_unet_vgg16_attention.py   # Script train chính (local GPU)
│   └── colab_train_vgg16_attention.py  # Script train trên Google Colab
│
├── evaluation/             # Đánh giá mô hình
│   └── eval_colab_model.py # Đánh giá metrics trên tập test
│
├── app/                    # Demo ứng dụng
│   ├── streamlit_app.py    # Streamlit web app
│   └── .streamlit/
│       └── config.toml     # Cấu hình giao diện
│
├── requirements.txt        # Dependencies
└── README.md
```

---

## 🚀 Hướng dẫn sử dụng

### 1. Cài đặt

```bash
pip install -r requirements.txt
```

### 2. Huấn luyện mô hình

```bash
# Train trên máy local (cần GPU)
python training/train_unet_vgg16_attention.py

# Hoặc upload lên Google Colab
# Dùng file: training/colab_train_vgg16_attention.py
```

### 3. Chạy demo Streamlit

```bash
# Đặt file model (.h5) vào thư mục app/
cd app
streamlit run streamlit_app.py
```

### 4. Demo online

👉 [Hugging Face Space](https://huggingface.co/spaces/DTPcode/brain-tumor-segmentation)

---

## 📊 Kiến trúc mô hình

```
Input (256x256x3)
    │
    ▼
VGG16 Encoder (pretrained ImageNet)
    │── Block1 (64 filters)
    │── Block2 (128 filters)
    │── Block3 (256 filters)
    │── Block4 (512 filters)
    └── Block5 (512 filters) ── Bottleneck
                                    │
                                    ▼
                        U-Net Decoder + Attention Gate
                            │── Dec4 (512) + Attention
                            │── Dec3 (256) + Attention
                            │── Dec2 (128) + Attention
                            └── Dec1 (64)  + Attention
                                    │
                                    ▼
                            Output (256x256x1) ── Sigmoid
```

---

## 👥 Thành viên
- Đề tài: Phân đoạn khối u não trên ảnh MRI
- Môn: Trí tuệ nhân tạo
