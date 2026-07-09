# 🚀 LLM Compression Pipeline: ASVD + Knowledge Distillation + AWQ

> **Đồ án tốt nghiệp** — Pipeline End-to-End nén và lượng tử hóa các Mô hình Ngôn ngữ Lớn (LLM) kiến trúc dense, nhằm tối ưu bộ nhớ và tăng tốc độ suy luận mà vẫn giữ được chất lượng mô hình.

Pipeline này kết hợp ba kỹ thuật tiên tiến:
**Activation-aware SVD (ASVD)** → **Knowledge Distillation + LoRA** → **AWQ 4-bit Quantization**

---

## 📋 Mục lục

- [Tổng quan](#-tổng-quan)
- [Kiến trúc Pipeline](#-kiến-trúc-pipeline)
- [Tính năng chính](#-tính-năng-chính)
- [Công nghệ sử dụng](#️-công-nghệ-sử-dụng)
- [Cài đặt](#️-cài-đặt)
- [Hướng dẫn sử dụng](#-hướng-dẫn-sử-dụng)
- [Cấu trúc thư mục](#-cấu-trúc-thư-mục)
- [Kết quả & Đánh giá](#-kết-quả--đánh-giá)

---

## 🔍 Tổng quan

Các Mô hình Ngôn ngữ Lớn (LLM) hiện đại đòi hỏi lượng bộ nhớ và tài nguyên tính toán khổng lồ, gây khó khăn cho việc triển khai trên thiết bị phần cứng hạn chế. Dự án này xây dựng một pipeline nén **End-to-End** theo ba giai đoạn tuần tự:

| Giai đoạn | Kỹ thuật | Mục tiêu |
|-----------|----------|-----------|
| **1** | Activation-aware SVD (ASVD) | Giảm số lượng tham số bằng phân rã ma trận |
| **2** | Knowledge Distillation + LoRA | Khôi phục khả năng mô hình sau nén |
| **3** | AWQ 4-bit Quantization | Nén trọng số xuống INT4 để suy luận siêu nhẹ |

---

## 🏗 Kiến trúc Pipeline

```
Mô hình Gốc (Teacher)
        │
        ▼
┌──────────────────┐
│  Stage 1: ASVD   │  ← Phân rã SVD nhận biết kích hoạt
│  pipe_asvd.ipynb │    (gate_proj, up_proj, down_proj → layer_A × layer_B)
└────────┬─────────┘
         │  Mô hình Student (thô)
         ▼
┌──────────────────┐
│   Stage 2: KD    │  ← Chưng cất tri thức (KL-Divergence) + LoRA
│  pipe_kd.ipynb   │    (Teacher → Student, merge adapter)
└────────┬─────────┘
         │  Mô hình Student (đã tinh chỉnh)
         ▼
┌──────────────────┐
│   Stage 3: AWQ   │  ← Lượng tử hóa 4-bit với custom node routing
│  pipe_awq.ipynb  │    (FP16 → INT4, tương thích ASVD layers)
└────────┬─────────┘
         │
         ▼
  Mô hình Cuối Cùng
  (Nhỏ gọn · Nhanh · Chất lượng cao)
         │
         ▼
┌──────────────────┐
│    Evaluation    │  ← Benchmark NLP tiêu chuẩn (lm_eval)
│  evaluate.ipynb  │
└──────────────────┘
```

---

## 🌟 Tính năng chính

### 🔹 Activation-aware SVD (ASVD)
- Phân rã các lớp Linear lớn (`gate_proj`, `up_proj`, `down_proj`) thành hai lớp nhỏ hơn chạy nối tiếp (`layer_A`, `layer_B`).
- Sử dụng **thang đo kích hoạt thực nghiệm** (activation scales) và **năng lượng singular value** để quyết định rank phân rã tối ưu cho từng lớp.
- Tự động sinh **heatmaps trực quan** để báo cáo tỉ lệ nén theo từng layer và block.

### 🔹 Knowledge Distillation + LoRA
- Chưng cất tri thức từ **Teacher** (mô hình gốc) sang **Student** (mô hình sau ASVD) bằng **hàm mất mát KL-Divergence** tùy chỉnh.
- Áp dụng **LoRA (Low-Rank Adaptation)** chỉ trên các lớp đã phân rã (`layer_A`, `layer_B`) để tinh chỉnh hiệu quả tham số (PEFT).
- Tự động gộp (merge) adapter LoRA vào trọng số gốc trước khi đẩy lên Hugging Face Hub.

### 🔹 AWQ 4-bit Quantization
- Mở rộng thư viện `AutoAWQ` thông qua **cơ chế định tuyến node tùy chỉnh** (custom node routing) để hỗ trợ nguyên bản các lớp ASVD đã phân rã.
- Nén trọng số từ FP16 xuống **INT4**, giảm đáng kể bộ nhớ GPU cần thiết cho suy luận.

### 🔹 Kiến trúc Transformers Tùy chỉnh
- `configuration_qwen3_asvd.py`: Lớp cấu hình Hugging Face mở rộng, lưu trữ rank SVD cho từng lớp.
- `modeling_qwen3_asvd.py`: Lớp modeling Hugging Face tùy chỉnh, xử lý kiến trúc `layer_A`/`layer_B` một cách minh bạch.

---

## 🛠️ Công nghệ sử dụng

| Thành phần | Thư viện / Phiên bản |
|---|---|
| Ngôn ngữ | Python |
| Deep Learning | PyTorch |
| Transformers | `transformers==5.9.0` |
| PEFT / LoRA | `peft==0.19.1` |
| Fine-tuning | `trl==1.4.0` (SFTTrainer) |
| Datasets | `datasets==4.8.5` |
| Quantization | `autoawq==0.2.9` |
| Evaluation | `lm_eval==0.4.12` |
| Visualization | `matplotlib==3.10.0`, `numpy==2.2.6` |
| HF Hub | `huggingface_hub==1.17.0` |

---

## ⚙️ Cài đặt

### 1. Clone repository

```bash
git clone https://github.com/stealavie/Edge-LLM.git
cd Edge-LLM
```

### 2. Thiết lập môi trường ảo (khuyến nghị)

```bash
python -m venv venv

# Trên Windows
.\venv\Scripts\activate

# Trên Linux/macOS
source venv/bin/activate
```

### 3. Cài đặt PyTorch (với CUDA)

> ⚠️ Thay `cu124` bằng phiên bản CUDA phù hợp với hệ thống của bạn (ví dụ: `cu118`, `cu121`).

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### 4. Cài đặt các thư viện còn lại

```bash
pip install -r requirements.txt
```

> 💡 **Hoặc** bạn có thể chạy notebook `setup.ipynb` để thực hiện toàn bộ quá trình cài đặt tự động.

---

## 📖 Hướng dẫn sử dụng

> **⚠️ Quan trọng:** Trước khi chạy bất kỳ notebook nào, hãy thay thế các placeholder sau bằng thông tin thực tế của bạn:
> - `<your_huggingface_token>` — Token truy cập Hugging Face
> - `<Your_Hugging_Face_Username>` — Tên người dùng Hugging Face

### Thứ tự thực thi

Chạy các notebook theo đúng thứ tự sau:

#### Bước 1 — `pipe_asvd.ipynb` · Phân rã Activation-aware SVD
- Tải mô hình gốc (Teacher) và dữ liệu hiệu chuẩn (calibration data).
- Thực hiện ASVD: phân rã từng lớp Linear lớn theo rank được tính từ singular value energy.
- Xuất heatmaps tỉ lệ nén và đẩy mô hình Student (thô) lên Hugging Face Hub.

#### Bước 2 — `pipe_kd.ipynb` · Knowledge Distillation + LoRA Fine-tuning
- Tải mô hình Teacher (gốc) và Student (sau ASVD).
- Huấn luyện Student với hàm mất mát KD tùy chỉnh (KL-Divergence) kết hợp LoRA.
- Gộp adapter LoRA vào mô hình Student và đẩy lên Hub.

#### Bước 3 — `pipe_awq.ipynb` · Lượng tử hóa AWQ 4-bit
- Tải mô hình Student đã tinh chỉnh.
- Đăng ký các lớp ASVD tùy chỉnh vào AWQ thông qua custom node routing.
- Lượng tử hóa toàn bộ mô hình xuống INT4 và đẩy mô hình sản phẩm cuối cùng lên Hub.

#### Bước 4 — `evaluate/evaluate.ipynb` · Đánh giá & Benchmark
- Sử dụng `lm_eval` để chạy các benchmark NLP tiêu chuẩn.
- So sánh hiệu suất giữa mô hình gốc và mô hình đã nén (ASVD / KD / AWQ).

---

## 📂 Cấu trúc thư mục

```
.
├── pipe_asvd.ipynb               # Bước 1: Activation-aware SVD
├── pipe_kd.ipynb                 # Bước 2: Knowledge Distillation & LoRA
├── pipe_awq.ipynb                # Bước 3: Lượng tử hóa AWQ 4-bit
├── setup.ipynb                   # Thiết lập môi trường & Cài đặt tự động
├── requirements.txt              # Danh sách thư viện Python
├── evaluate/
│   └── evaluate.ipynb            # Bước 4: Benchmark & Đánh giá (lm_eval)
└── custom_model_config/          # Kiến trúc Transformers tùy chỉnh
    ├── config.json               # Tham số cấu hình mô hình (bao gồm SVD rank)
    ├── configuration_qwen3_asvd.py  # Lớp Config HF mở rộng cho ASVD Qwen3
    └── modeling_qwen3_asvd.py       # Lớp Modeling HF xử lý layer_A & layer_B
```

---

## 📊 Kết quả & Đánh giá

Sau khi hoàn thành pipeline, mô hình cuối cùng đạt được:

- **Giảm số tham số** nhờ phân rã SVD (tùy chỉnh rank mỗi lớp)
- **Giảm bộ nhớ GPU** đáng kể nhờ lượng tử hóa INT4
- **Khôi phục chất lượng** qua Knowledge Distillation + LoRA
- **Đánh giá khách quan** trên các benchmark NLP tiêu chuẩn bằng `lm_eval`

> Xem chi tiết số liệu trong notebook `evaluate/evaluate.ipynb` sau khi chạy pipeline.

---

## 📄 Giấy phép

Dự án này được phát triển phục vụ mục đích nghiên cứu học thuật (Đồ án Tốt nghiệp).

