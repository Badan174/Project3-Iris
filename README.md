# Nhận diện Mống mắt (Iris Recognition): Phương pháp Truyền thống và Học sâu

## 1. Tổng quan dự án

Dự án nghiên cứu, triển khai và so sánh hiệu năng giữa **phương pháp truyền thống** và **học sâu (Deep Learning)** cho bài toán nhận diện sinh trắc học mống mắt trên bộ dữ liệu **CASIA-Iris-Thousand**. Hệ thống giải quyết đồng thời hai bài toán chuẩn trong sinh trắc học:
- **Nhận dạng (`1:N` — Closed-set Identification):** Phân loại ảnh mống mắt vào đúng lớp danh tính đã đăng ký.
- **Xác thực (`1:1` — Open-set Verification):** Đối chiếu cặp hai ảnh mống mắt để kết luận cùng một mắt (*Genuine*) hay khác mắt (*Impostor*) trên tập đối tượng hoàn toàn mới chưa xuất hiện trong quá trình huấn luyện.

---

## 2. Bộ dữ liệu và Thiết kế thực nghiệm

### Thông số bộ dữ liệu (CASIA-Iris-Thousand)
- **Quy mô:** 1.000 đối tượng, mỗi đối tượng có ảnh mắt trái (`L`) và mắt phải (`R`) được xem là 2 lớp độc lập về mặt sinh học, tạo thành **2.000 lớp mắt** với **20.000 ảnh** (10 ảnh/mắt).
- **Đặc tính ảnh:** Ảnh thang xám chụp dưới ánh sáng hồng ngoại gần (NIR), độ phân giải `640 × 480`, thu thập bằng thiết bị IKEMB-100 dual-eye iris camera.
- **Thách thức nhiễu thực tế:** Đeo kính mắt, đốm phản xạ ánh sáng (specular reflection), che khuất do mí mắt/lông mi và ảnh mất nét.

### Giao thức chia tập (dùng chung cho mọi mô hình)
Để đảm bảo đánh giá công bằng và tái lập kết quả, dự án sinh một bộ chia cố định kèm kiểm tra tự động chống rò rỉ dữ liệu (`verify_no_leakage`):
- **Kịch bản Closed-set (`1:N`):** Phân tầng theo từng lớp mắt theo tỷ lệ `6 Train / 2 Val / 2 Test`; đồng thời gắn cờ tập con `in_subset_200_eyes` (100 đối tượng đầu, 200 lớp mắt) phục vụ đối chiếu với các mô hình ML truyền thống có chi phí tính toán cao (như RBF SVM).
- **Kịch bản Open-set (`1:1`):** Tách biệt hoàn toàn theo đối tượng (`700 Train / 150 Val / 150 Test`). Từ các tập `Val` và `Test` sinh cố định tệp cặp đối sánh `val_pairs.csv` và `test_pairs.csv` (mỗi tập gồm 3.000 cặp *Genuine* và 3.000 cặp *Impostor*, trong đó **25%** cặp mạo danh là **mắt trái và mắt phải của cùng một đối tượng** nhằm kiểm tra tính chặt chẽ của mô hình).

---

## 3. Phương pháp và Chỉ số đánh giá

- **Tiền xử lý:** Định vị đồng tử và vòng mống mắt, tạo mặt nạ nhiễu (noise mask), chuẩn hóa vùng vành khăn theo mô hình **Daugman Rubber Sheet** (`64 × 256`), tăng cường tương phản **CLAHE** và trích xuất vùng ảnh ROI (`224 × 224`). Kết quả thực nghiệm đạt **19.333 / 20.000 (96,67%)** phân đoạn đạt chuẩn.
- **Phương pháp truyền thống:**
  - Pipeline sinh trắc học cổ điển: Bộ lọc **1D Log-Gabor** tạo mã nhị phân **IrisCode** (kèm *fragile-bit masking*) và đối sánh bằng **Shifted Masked Hamming Distance** dịch vòng.
  - Đặc trưng thủ công dựa trên mặt nạ (**Mask-aware Uniform LBP**, **Spatial HOG**, **LBP+HOG**) kết hợp giảm chiều **PCA** (khớp riêng trên tập Train) và bộ phân loại học máy (**k-NN Cosine**, **LinearSVC**, **RBF-SVM**).
- **Phương pháp Deep Learning:**
  - Học chuyển giao phân loại (`1:N`) với các mạng gọn nhẹ (**ResNet-18**, **MobileNetV3**, **EfficientNet-B0**).
  - Học biểu diễn sâu (`1:1` Open-set & `1:N`) với **ArcFace Loss** và đối sánh **Cosine Similarity** trên cả ROI và Rubber Sheet.
- **Chỉ số đánh giá (chuẩn hóa trong `src/evaluation/`):**
  - Bài toán `1:N`: Rank-1 Accuracy, Rank-5 Accuracy, Macro F1-score, CMC Curve.
  - Bài toán `1:1`: **EER** (Equal Error Rate), **FAR**, **FRR**, **ROC-AUC**, **TAR @ FAR = 0.01% / 0.1% / 1%**, chỉ số phân tách $d'$ (Decidability), phân tích *Genuine* vs *Impostor* (tách riêng *Same-subject L vs R* và *Diff-subject*).

---

## 4. Cấu trúc thư mục

```text
.
├── configs/
│   ├── dataset_config.yaml         # Cấu hình tham số chia tập và ngưỡng chất lượng ảnh
│   ├── preprocessing_config.yaml   # Cấu hình phân đoạn, Rubber Sheet và cắt ROI
│   └── traditional_config.yaml     # Cấu hình Log-Gabor IrisCode, LBP/HOG và PCA+ML
├── data/
│   ├── raw/                        # Lưu trữ dữ liệu ảnh gốc (không theo dõi trên Git)
│   ├── processed/                  # Dữ liệu sau tiền xử lý Rubber Sheet / ROI (không theo dõi trên Git)
│   └── splits/                     # Các tệp CSV phân chia tập và dataset_summary.json dùng chung
├── notebooks/
│   ├── 01_eda_and_splits.ipynb     # Khảo sát EDA, trực quan hóa chất lượng ảnh và sinh bộ chia tập
│   ├── 02_preprocessing.ipynb      # Định vị, chuẩn hóa Rubber Sheet, cắt ROI và đóng gói dữ liệu
│   └── 03_traditional_methods.ipynb# Thực nghiệm 1D Log-Gabor IrisCode & LBP/HOG + PCA + ML
├── results/                        # Biểu đồ, JSON metrics chuẩn hóa (schema v1.0) và điểm đối sánh
├── src/
│   ├── data/                       # Module quét dữ liệu, đo chỉ số chất lượng, chia tập & kiểm tra leakage
│   ├── preprocessing/              # Phân đoạn mống mắt, chuẩn hóa Rubber Sheet và cắt ROI
│   ├── evaluation/                 # Chỉ số sinh trắc học 1:N & 1:1, I/O chuẩn hóa và vẽ ROC/DET/CMC
│   ├── traditional/                # 1D Log-Gabor IrisCode, Mask-aware LBP/HOG và PCA+ML classifiers
│   └── deep_learning/              # Pipeline PyTorch, CNN Classification và ArcFace Metric Learning
├── tests/
│   ├── test_dataset_utils.py       # Kiểm thử đơn vị cho module xử lý và chia tập dữ liệu
│   ├── test_preprocessing.py       # Kiểm thử đơn vị cho module tiền xử lý mống mắt
│   ├── test_evaluation.py          # Kiểm thử đơn vị cho module đánh giá, I/O và đồ thị sinh trắc học
│   └── test_traditional.py         # Kiểm thử đơn vị cho Log-Gabor, LBP/HOG và bộ phân loại ML
├── .gitignore
└── requirements.txt
```

---

## 5. Cài đặt và Thực thi

### Cài đặt phụ thuộc
```bash
pip install -r requirements.txt
```
*(PyTorch được mặc định sử dụng bản cài đặt sẵn có hỗ trợ CUDA trên Google Colab; khi chạy cục bộ có thể cài bổ sung `torch` và `torchvision` phù hợp với cấu hình phần cứng.)*

### Giai đoạn 1: Chuẩn bị dữ liệu và sinh bộ chia tập
- **Trên Google Colab:** Đặt tệp nén `CASIA-Iris-Thousand.zip` tại `MyDrive/prj3/CASIA-Iris-Thousand.zip` trên Google Drive, sau đó chạy toàn bộ [notebooks/01_eda_and_splits.ipynb](notebooks/01_eda_and_splits.ipynb). Notebook sẽ giải nén vào ổ cục bộ (`/content/data`), tạo biểu đồ EDA tại `results/eda/` và xuất các tệp phân chia tại `data/splits/`.

### Giai đoạn 2: Tiền xử lý và chuẩn hóa ảnh mống mắt
- **Trên Google Colab:** Chạy [notebooks/02_preprocessing.ipynb](notebooks/02_preprocessing.ipynb) để định vị đồng tử/mống mắt, chuẩn hóa Daugman Rubber Sheet (`64 × 256` kèm CLAHE và `valid_mask`), trích xuất ROI (`224 × 224`) và lưu tệp nén `processed_casia_thousand.zip` lên Google Drive.

### Giai đoạn 3: Phương pháp truyền thống (1D Log-Gabor IrisCode & LBP/HOG + ML)
- **Trên Google Colab:** Chạy [notebooks/03_traditional_methods.ipynb](notebooks/03_traditional_methods.ipynb) để giải nén `MyDrive/prj3/processed_casia_thousand.zip`, đánh giá toàn bộ pipeline Log-Gabor IrisCode và LBP/HOG + PCA + kNN/LinearSVC/RBF-SVM trên cả `1:N` và `1:1`, xuất JSON/CSV chuẩn hóa và đồng bộ về `MyDrive/prj3/results/`.

### Kiểm thử đơn vị
```bash
python -m unittest discover -s tests -v
```
