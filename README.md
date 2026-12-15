# Nhận diện Mống mắt (Iris Recognition): Phương pháp Truyền thống và Học sâu

## 1. Tổng quan dự án

Dự án nghiên cứu, triển khai và đối chiếu toàn diện giữa **phương pháp truyền thống** và **học sâu (Deep Learning)** cho bài toán nhận diện sinh trắc học mống mắt trên bộ dữ liệu **CASIA-Iris-Thousand**. Hệ thống giải quyết đồng thời hai bài toán chuẩn trong sinh trắc học:
- **Nhận dạng (`1:N` — Closed-set Identification):** Phân loại ảnh mống mắt vào đúng lớp danh tính đã đăng ký (quy mô 200 lớp và toàn bộ 2.000 lớp).
- **Xác thực (`1:1` — Open-set Verification):** Đối chiếu cặp hai ảnh mống mắt để kết luận cùng một mắt (*Genuine*) hay khác mắt (*Impostor*) trên tập đối tượng hoàn toàn mới chưa từng xuất hiện trong quá trình huấn luyện.

---

## 2. Bộ dữ liệu và Giao thức chia tập

### Thông số bộ dữ liệu (CASIA-Iris-Thousand)
- **Quy mô:** 1.000 đối tượng; mỗi đối tượng có mắt trái (`L`) và mắt phải (`R`) được xem là 2 lớp độc lập về mặt sinh học, tạo thành **2.000 lớp mắt** với **20.000 ảnh** (10 ảnh/mắt).
- **Đặc tính ảnh:** Ảnh thang xám chụp dưới ánh sáng hồng ngoại gần (NIR), độ phân giải `640 × 480`, thu thập bằng thiết bị IKEMB-100 dual-eye iris camera.
- **Thách thức nhiễu thực tế:** Đeo kính mắt, đốm phản xạ ánh sáng (specular reflection), che khuất do mí mắt/lông mi và ảnh mất nét.

### Giao thức chia tập (dùng chung cho mọi mô hình)
Dự án sinh một bộ chia cố định kèm kiểm tra tự động chống rò rỉ dữ liệu (`verify_no_leakage`) để đảm bảo so sánh công bằng và tái lập kết quả:
- **Kịch bản Closed-set (`1:N`):** Phân tầng theo từng lớp mắt theo tỷ lệ `6 Train / 2 Val / 2 Test`; đồng thời gắn cờ tập con `in_subset_200_eyes` (100 đối tượng đầu, 200 lớp mắt) để đối chiếu với các mô hình ML truyền thống có chi phí tính toán lớn (như RBF-SVM).
- **Kịch bản Open-set (`1:1`):** Tách biệt hoàn toàn theo đối tượng (`700 Train [1.400 mắt] / 150 Val [300 mắt] / 150 Test [300 mắt]`). Từ `Val` và `Test` sinh cố định `val_pairs.csv` và `test_pairs.csv` (mỗi tập gồm **3.000 cặp *Genuine*** và **3.000 cặp *Impostor***, trong đó **25%** — 750 cặp mạo danh — là **mắt trái và mắt phải của cùng một đối tượng** nhằm kiểm tra khả năng phân biệt cấu trúc mống mắt thực sự).

---

## 3. Phương pháp và Chỉ số đánh giá

- **Tiền xử lý (`src/preprocessing/`):** Định vị đồng tử và vòng mống mắt, tạo mặt nạ nhiễu (`valid_mask`), chuẩn hóa vành khăn theo mô hình **Daugman Rubber Sheet** (`64 × 256`), tăng cường tương phản **CLAHE** và cắt vùng ảnh **ROI** (`224 × 224`). Tỷ lệ phân đoạn đạt chuẩn trên toàn bộ dữ liệu là **19.333 / 20.000 ảnh (96,67%)**; các bộ chia và cặp chuẩn giữ nguyên toàn bộ mẫu kể cả ảnh có tỷ lệ điểm ảnh hợp lệ thấp.
- **Phương pháp truyền thống (`src/traditional/`, Notebook 03):**
  - *Sinh trắc học cổ điển:* Bộ lọc **1D Log-Gabor** tạo mã nhị phân **IrisCode** (kèm *fragile-bit masking*) và đối sánh bằng **Shifted Masked Hamming Distance** dịch vòng.
  - *Đặc trưng thủ công + Học máy:* **Mask-aware Uniform LBP**, **Spatial HOG**, và tổ hợp **LBP+HOG** kết hợp giảm chiều **PCA** (khớp riêng trên tập Train) với các bộ phân loại **k-NN Cosine**, **LinearSVC**, **RBF-SVM** (`1:N`) và **Cosine Similarity** (`1:1`).
- **Deep Learning Classification (`src/deep_learning/`, Notebook 04):**
  - Huấn luyện phân loại (`1:N`) bằng học chuyển giao từ trọng số ImageNet với 3 backbone: **ResNet-18** (`resnet18`), **MobileNetV3-Large** (`mobilenetv3_large_100`) và **EfficientNet-B0** (`efficientnet_b0`).
  - Đầu vào là ảnh ROI `224 × 224` lặp thành 3 kênh chuẩn hóa ImageNet; tối ưu bằng **AdamW** (`lr = 3e-4`, `weight_decay = 0.01`), lịch **Cosine Annealing**, **Dropout 0.2**, **Label Smoothing 0.10**, `batch_size = 64` (25 epoch, `patience = 6` cho 200 lớp; 35 epoch, `patience = 8` cho 2.000 lớp), chọn checkpoint theo Val Rank-1.
- **ArcFace Metric Learning (`src/deep_learning/`, Notebook 05):**
  - Kiến trúc **ArcFace ResNet-18** trích xuất vector biểu diễn chuẩn hóa L2 **256 chiều**, `scale = 30.0`, `margin = 0.50` (`AdamW`, Cosine Annealing, `batch_size = 64`), thử nghiệm song song trên hai biểu diễn đầu vào: **ROI 3 kênh (`224 × 224`)** và **Rubber Sheet + `valid_mask` 2 kênh (`64 × 256`, ghép kênh mặt nạ nhị phân và dịch vòng đồng bộ khi tăng cường dữ liệu)**.
  - Giải quyết đồng thời 3 tác vụ với cơ chế chống rò rỉ dữ liệu nghiêm ngặt:
    1. **`1:1` Open-set:** Huấn luyện trên 1.400 lớp mắt của 700 người Train, chọn checkpoint theo Val EER nhỏ nhất và giữ nguyên ngưỡng Val khi đo FAR/FRR trên tập Test.
    2. **Nhận dạng `heldout_300` (Open-set Identification):** Dùng chính checkpoint Open-set đã đóng băng để nhận dạng 300 mắt của 150 người Open-set Test chưa từng gặp (ảnh Closed-set Train tạo gallery tâm lớp không tăng cường, ảnh Closed-set Val/Test làm probe).
    3. **`1:N` Closed-set độc lập:** Huấn luyện mới từ đầu (từ ImageNet) riêng trên Closed-set Train cho 200 lớp và 2.000 lớp nhằm tránh rò rỉ đối tượng từ nhánh Open-set.
- **Chỉ số đánh giá (`src/evaluation/`):**
  - `1:N`: **Rank-1 Accuracy**, **Rank-5 Accuracy**, **Macro F1-score**, đường cong **CMC**.
  - `1:1`: **EER**, **ROC-AUC**, **TAR @ FAR = 0.1% / 1%**, chỉ số phân tách **$d'$ (Decidability)**, phân tích chi tiết *Same-subject Impostor FAR* (mắt L vs R cùng người) và *Diff-subject Impostor FAR* (khác người).

---

## 4. Kết quả thực nghiệm chính

### Bảng 1: Nhận dạng `1:N` Closed-set (15 mô hình trên 200 và 2.000 lớp mắt)

| Mô hình | Nhánh | Đầu vào | Rank-1 (200) | Rank-5 (200) | Macro-F1 (200) | Rank-1 (2.000) | Rank-5 (2.000) | Macro-F1 (2.000) | Suy luận (ms/ảnh) |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ArcFace ResNet-18 (ROI)** | Deep Learning | ROI (3 kênh) | 95,25% | 98,50% | 0,9488 | **99,40%** | **99,63%** | **0,9935** | 0,89 |
| **EfficientNet-B0** | Deep Learning | ROI (3 kênh) | 97,75% | **99,25%** | 0,9762 | 99,15% | **99,63%** | 0,9907 | 1,10 |
| **MobileNetV3-Large** | Deep Learning | ROI (3 kênh) | 96,00% | 99,00% | 0,9525 | 99,08% | 99,58% | 0,9899 | 0,65 |
| **ResNet-18** | Deep Learning | ROI (3 kênh) | 83,75% | 94,25% | 0,8127 | 98,28% | 99,35% | 0,9810 | 0,86 |
| **LBP+HOG + PCA + LinearSVC** | Truyền thống | Rubber Sheet | 96,00% | 98,50% | 0,9567 | 96,80% | 98,53% | 0,9653 | 1,26 |
| **1D Log-Gabor IrisCode + Shifted HD** | Truyền thống | Rubber Sheet | **99,00%** | 99,00% | **0,9877** | 96,30% | 97,83% | 0,9602 | 7,87 |
| **Uniform LBP + PCA + LinearSVC** | Truyền thống | Rubber Sheet | 93,50% | 97,75% | 0,9287 | 95,53% | 97,93% | 0,9505 | 1,44 |
| **Spatial HOG + PCA + LinearSVC** | Truyền thống | Rubber Sheet | 94,50% | 97,75% | 0,9397 | 95,48% | 97,88% | 0,9503 | 1,62 |
| **ArcFace ResNet-18 (Rubber Sheet)** | Deep Learning | Rubber Sheet (2 kênh) | 77,75% | 89,75% | 0,7566 | 93,65% | 97,08% | 0,9292 | 0,40 |
| **LBP+HOG + PCA + k-NN Cosine** | Truyền thống | Rubber Sheet | 90,00% | 95,25% | 0,8930 | 89,35% | 93,65% | 0,8831 | 0,08 |
| **Spatial HOG + PCA + k-NN Cosine** | Truyền thống | Rubber Sheet | 91,25% | 95,00% | 0,9035 | 89,25% | 93,28% | 0,8832 | 0,08 |
| **Uniform LBP + PCA + k-NN Cosine** | Truyền thống | Rubber Sheet | 85,75% | 93,75% | 0,8440 | 86,13% | 91,75% | 0,8476 | 0,08 |
| **LBP+HOG + PCA + RBF-SVM** | Truyền thống | Rubber Sheet | 91,50% | 96,00% | 0,9126 | — | — | — | 1,80 |
| **Spatial HOG + PCA + RBF-SVM** | Truyền thống | Rubber Sheet | 91,25% | 95,25% | 0,9063 | — | — | — | 1,89 |
| **Uniform LBP + PCA + RBF-SVM** | Truyền thống | Rubber Sheet | 89,00% | 94,75% | 0,8810 | — | — | — | 1,87 |

> **Ghi chú suy luận & Open-set `heldout_300`:** Độ trễ mô hình CNN đo lượt *forward* `float32` theo batch (`batch_size = 64`) trên GPU Tesla T4; mô hình truyền thống đo phần nhận dạng trên CPU (chưa gồm bước trích đặc trưng `1,52–5,55 ms/ảnh`). Đối với kịch bản nhận dạng mắt chưa từng gặp **`heldout_300`** (300 mắt của 150 đối tượng Open-set Test, 600 mẫu Val / 600 mẫu Test), checkpoint Open-set đóng băng của **ArcFace ROI** đạt **99,33%** Val Rank-1 / **98,83%** Test Rank-1 (Rank-5 **99,67%**, Macro-F1 **0,9867**), vượt xa **ArcFace Rubber Sheet** (**95,50%** Val Rank-1 / **94,83%** Test Rank-1, Rank-5 **98,50%**, Macro-F1 **0,9410**).

### Bảng 2: Xác thực `1:1` Open-set (6 mô hình trên 6.000 cặp Test)

| Mô hình | Nhánh | Val EER | Test EER | ROC-AUC | TAR @ 0.1% FAR | TAR @ 1% FAR | $d'$ | Same-subj Imp FAR | Diff-subj Imp FAR |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ArcFace ResNet-18 (ROI)** | Deep Learning | **4,23%** | **4,83%** | **0,9908** | **82,93%** | **90,53%** | **3,81** | 18,93% | **0,13%** |
| **1D Log-Gabor IrisCode + Shifted HD** | Truyền thống | 4,53% | 5,57% | 0,9789 | 80,93% | 88,43% | 2,72 | **11,33%** | 3,64% |
| **ArcFace ResNet-18 (Rubber Sheet)** | Deep Learning | 10,53% | 11,10% | 0,9556 | 39,17% | 60,33% | 2,45 | 36,67% | 2,58% |
| **Spatial HOG + PCA Cosine** | Truyền thống | 13,73% | 13,97% | 0,9324 | 24,00% | 51,40% | 2,17 | 38,67% | 5,73% |
| **LBP+HOG + PCA Cosine** | Truyền thống | 13,90% | 14,33% | 0,9317 | 19,60% | 49,83% | 2,19 | 40,27% | 5,69% |
| **Uniform LBP + PCA Cosine** | Truyền thống | 14,70% | 15,57% | 0,9234 | 10,60% | 43,10% | 2,09 | 44,27% | 6,00% |

*(Ghi chú: Hai cột `Same-subj Imp FAR` và `Diff-subj Imp FAR` tính tại ngưỡng EER trên tập Test. Khi cố định ngưỡng Val EER để đánh giá trên Test, **ArcFace ROI** đạt FAR = 6,03%, FRR = 3,97% [Same-subj = 23,47%, Diff-subj = 0,22%]; **Log-Gabor** đạt FAR = 4,57%, FRR = 6,13% [Same-subj = 10,00%, Diff-subj = 2,76%].)*

### Nhận xét rút gọn
- **ArcFace ROI dẫn đầu toàn diện ở quy mô lớn và bài toán `1:1`:** Đạt Rank-1 cao nhất trên `1:N` 2.000 lớp (**99,40%**), mở rộng hiệu quả sang 300 mắt chưa từng gặp (**98,83%** Rank-1 trên `heldout_300`), đồng thời dẫn đầu `1:1` Open-set với Test EER **4,83%**, ROC-AUC **0,9908**, $d' = 3,81$ và Diff-subject Impostor FAR chỉ **0,13%**.
- **Log-Gabor IrisCode xuất sắc ở 200 lớp và kiểm soát nhiễu cùng đối tượng:** Dẫn đầu quy mô 200 lớp (**99,00%** Rank-1), đứng thứ hai ở `1:1` (**5,57%** Test EER) và đạt *Same-subject Impostor FAR* thấp nhất (**11,33%** so với **18,93%** của ArcFace ROI), cho thấy mã pha IrisCode ít bị nhầm lẫn bởi nét tương đồng vùng quanh mắt giữa hai mắt L/R của cùng một người.
- **Ảnh hưởng của biểu diễn đầu vào trong học sâu:** Trên cùng kiến trúc ArcFace ResNet-18, `ROI 224 × 224` vượt trội rõ rệt so với `Rubber Sheet 64 × 256` ở cả `1:N` 2.000 lớp (**99,40%** vs **93,65%**) lẫn `1:1` (**4,83%** vs **11,10%** Test EER), vì cấu trúc không gian tự nhiên của ROI tương thích tốt hơn với các bộ lọc CNN tiền huấn luyện ImageNet.

---

## 5. Cấu trúc thư mục

```text
.
├── configs/
│   ├── dataset_config.yaml             # Cấu hình tham số chia tập và ngưỡng chất lượng ảnh
│   ├── preprocessing_config.yaml       # Cấu hình phân đoạn, Rubber Sheet và cắt ROI
│   ├── traditional_config.yaml         # Cấu hình Log-Gabor IrisCode, LBP/HOG và PCA+ML
│   └── dl_config.yaml                  # Cấu hình backbone, seed, AMP, CNN và ArcFace
├── data/
│   ├── raw/                            # Lưu trữ dữ liệu ảnh gốc (không theo dõi trên Git)
│   ├── processed/                      # Dữ liệu sau tiền xử lý Rubber Sheet / ROI (không theo dõi trên Git)
│   └── splits/                         # Các tệp CSV phân chia tập và dataset_summary.json dùng chung
├── notebooks/
│   ├── 01_eda_and_splits.ipynb         # Giai đoạn 1: Khảo sát EDA, chất lượng ảnh và sinh bộ chia tập
│   ├── 02_preprocessing.ipynb          # Giai đoạn 2: Định vị, chuẩn hóa Rubber Sheet, cắt ROI và đóng gói
│   ├── 03_traditional_methods.ipynb    # Giai đoạn 3: 1D Log-Gabor IrisCode & LBP/HOG + PCA + ML
│   ├── 04_dl_classification.ipynb      # Giai đoạn 4: Phân loại CNN trên ROI (200 và 2.000 mắt)
│   ├── 05_dl_arcface.ipynb             # Giai đoạn 5: ArcFace (1:1 Open-set, heldout_300 & 1:N Closed-set)
│   └── 06_final_comparison.ipynb       # Giai đoạn 6: Tổng hợp bảng kết quả, ROC/DET/CMC và phân tích lỗi
├── results/                            # Kết quả sinh khi chạy thực nghiệm (không theo dõi trên Git)
│   ├── metrics/                        # Tệp JSON chuẩn hóa (schema v1.0) cho từng thí nghiệm
│   ├── scores/                         # Điểm từng cặp Val và Test của bài toán 1:1
│   ├── checkpoints/                    # Trọng số tốt nhất và lịch sử huấn luyện theo epoch
│   ├── dl_cls/                         # Đồ thị huấn luyện nhánh CNN Classification
│   ├── dl_arcface/                     # Đồ thị huấn luyện ArcFace và bảng heldout_300
│   └── comparison/                     # Bảng CSV và 10 biểu đồ đối chiếu cuối cùng từ giai đoạn 6
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset_utils.py            # Quét dữ liệu, đo chỉ số chất lượng, chia tập & kiểm tra leakage
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── iris_segmenter.py           # Phân đoạn đồng tử và vòng mống mắt kèm noise mask
│   │   ├── normalization.py            # Chuẩn hóa Daugman Rubber Sheet và cắt ROI
│   │   └── pipeline.py                 # Pipeline tiền xử lý hàng loạt và xuất metadata
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py                  # Tính chỉ số sinh trắc học 1:N & 1:1 (EER, TAR, d', CMC)
│   │   ├── io.py                       # Đọc/ghi JSON schema v1.0, scores CSV và bảng đối chiếu
│   │   └── plots.py                    # Vẽ biểu đồ ROC, DET, CMC và phân tích phân bố điểm
│   ├── traditional/
│   │   ├── __init__.py
│   │   ├── log_gabor.py                # 1D Log-Gabor IrisCode và Shifted Masked Hamming Distance
│   │   ├── handcrafted.py              # Mask-aware Uniform LBP và Spatial HOG
│   │   └── classifiers.py              # PCA + k-NN Cosine / LinearSVC / RBF-SVM và đối chiếu 1:1
│   └── deep_learning/
│       ├── __init__.py
│       ├── datasets.py                 # IrisROIDataset, IrisRubberSheetDataset (kèm valid_mask) & tăng cường
│       ├── models.py                   # IrisClassifierNet, ArcFaceHead và IrisArcFaceNet
│       ├── trainer.py                  # Vòng lặp huấn luyện AMP, Cosine Annealing, early stopping & đo độ trễ
│       └── experiments.py              # Chạy trọn bộ giao thức Open-set, heldout_300 và Closed-set
├── tests/
│   ├── test_dataset_utils.py           # Kiểm thử module xử lý dữ liệu và chống rò rỉ
│   ├── test_preprocessing.py           # Kiểm thử phân đoạn, Rubber Sheet và cắt ROI
│   ├── test_evaluation.py              # Kiểm thử chỉ số 1:N/1:1, I/O JSON và đồ thị sinh trắc học
│   ├── test_traditional.py             # Kiểm thử Log-Gabor, LBP/HOG và bộ phân loại ML
│   └── test_deep_learning.py           # Kiểm thử dataset, mask alignment, ArcFace margin & giao thức
├── .gitignore
└── requirements.txt
```

---

## 6. Cài đặt và Thực thi

### Cài đặt phụ thuộc
```bash
pip install -r requirements.txt
```
*(Trên Google Colab sử dụng sẵn PyTorch kèm CUDA; khi chạy cục bộ cài đặt bổ sung `torch`, `torchvision` tương thích phần cứng cùng `timm`.)*

### Quy trình thực thi 6 giai đoạn (01 → 06)
Trên **Google Colab** (khuyến nghị bật GPU cho Giai đoạn 4–5), chuẩn bị `CASIA-Iris-Thousand.zip` tại `MyDrive/prj3/` và chạy tuần tự 6 notebook:

| Giai đoạn | Notebook | Nhiệm vụ & Đầu ra chính |
| :---: | --- | --- |
| **1** | [notebooks/01_eda_and_splits.ipynb](notebooks/01_eda_and_splits.ipynb) | Giải nén dữ liệu gốc, trực quan hóa EDA tại `results/eda/`, sinh bộ chia tập `1:N` / `1:1` tại `data/splits/` kèm kiểm tra `verify_no_leakage`. |
| **2** | [notebooks/02_preprocessing.ipynb](notebooks/02_preprocessing.ipynb) | Định vị đồng tử/mống mắt, chuẩn hóa Rubber Sheet (`64 × 256` + `valid_mask`), cắt ROI (`224 × 224`) và xuất `processed_casia_thousand.zip` lên Drive. |
| **3** | [notebooks/03_traditional_methods.ipynb](notebooks/03_traditional_methods.ipynb) | Đánh giá 1D Log-Gabor IrisCode và LBP/HOG + PCA + k-NN/LinearSVC/RBF-SVM; xuất JSON (`results/metrics/`), scores (`results/scores/`) và đồng bộ Drive. |
| **4** | [notebooks/04_dl_classification.ipynb](notebooks/04_dl_classification.ipynb) | Huấn luyện ResNet-18, MobileNetV3-Large và EfficientNet-B0 trên ROI cho 200 và 2.000 mắt; xuất `dl_cls_*.json` và biểu đồ tại `results/dl_cls/`. |
| **5** | [notebooks/05_dl_arcface.ipynb](notebooks/05_dl_arcface.ipynb) | Huấn luyện ArcFace ResNet-18 cho ROI (3 kênh) và Rubber Sheet (2 kênh) trên `1:1` Open-set, `heldout_300` và `1:N` Closed-set độc lập; xuất `dl_arcface_*.json`, `heldout_300.csv` và điểm cặp Val/Test. |
| **6** | [notebooks/06_final_comparison.ipynb](notebooks/06_final_comparison.ipynb) | Tổng hợp toàn bộ JSON/CSV từ Giai đoạn 3–5; xuất bảng đối chiếu 1:N & 1:1, đường cong ROC/DET/CMC, phân tích lỗi theo loại cặp/chất lượng và độ trễ suy luận tại `results/comparison/`. |

*(Khi chạy cục bộ, đặt dữ liệu đã giải nén tại `data/processed/` và giữ nguyên cấu trúc `data/splits/`, `results/`.)*

### Kiểm thử đơn vị
Chạy toàn bộ 5 tệp kiểm thử đơn vị trong `tests/` (`test_dataset_utils.py`, `test_preprocessing.py`, `test_evaluation.py`, `test_traditional.py`, `test_deep_learning.py`):
```bash
python -m unittest discover -s tests -v
```
*(Các test backbone trong `test_deep_learning.py` dùng `pretrained=False` trên ảnh tổng hợp và tự động bỏ qua nếu thiếu `torchvision` hoặc `timm`.)*
