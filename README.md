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
│   ├── traditional_config.yaml     # Cấu hình Log-Gabor IrisCode, LBP/HOG và PCA+ML
│   └── dl_config.yaml              # Backbone, seed, AMP và tham số cho từng giao thức
├── data/
│   ├── raw/                        # Lưu trữ dữ liệu ảnh gốc (không theo dõi trên Git)
│   ├── processed/                  # Dữ liệu sau tiền xử lý Rubber Sheet / ROI (không theo dõi trên Git)
│   └── splits/                     # Các tệp CSV phân chia tập và dataset_summary.json dùng chung
├── notebooks/
│   ├── 01_eda_and_splits.ipynb     # Khảo sát EDA, trực quan hóa chất lượng ảnh và sinh bộ chia tập
│   ├── 02_preprocessing.ipynb      # Định vị, chuẩn hóa Rubber Sheet, cắt ROI và đóng gói dữ liệu
│   ├── 03_traditional_methods.ipynb# Thực nghiệm 1D Log-Gabor IrisCode & LBP/HOG + PCA + ML
│   ├── 04_dl_classification.ipynb  # Phân loại ROI trên 200 và 2.000 mắt
│   ├── 05_dl_arcface.ipynb         # So sánh ROI và Rubber Sheet có mặt nạ
│   └── 06_final_comparison.ipynb   # So sánh các mô hình và phân tích lỗi
├── results/                        # Biểu đồ, JSON metrics chuẩn hóa (schema v1.0) và điểm đối sánh
│   ├── metrics/                    # Một JSON cho mỗi thí nghiệm
│   ├── scores/                     # Điểm từng cặp Val và Test của bài toán 1:1
│   ├── checkpoints/                # Trọng số tốt nhất và lịch sử huấn luyện theo epoch
│   ├── dl_cls/                     # Đồ thị huấn luyện CNN
│   ├── dl_arcface/                 # Đồ thị huấn luyện ArcFace
│   └── comparison/                 # Bảng CSV và biểu đồ của giai đoạn 6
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
│   ├── test_traditional.py         # Kiểm thử đơn vị cho Log-Gabor, LBP/HOG và bộ phân loại ML
│   └── test_deep_learning.py       # Ảnh, nhãn, margin, checkpoint và giao thức đánh giá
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

### Giai đoạn 4–6 trên Colab

Đặt `processed_casia_thousand.zip` từ giai đoạn 2 tại `MyDrive/prj3/`. Chọn GPU cho notebook 04 và 05, cho phép kết nối Drive rồi chạy lần lượt các cell. Cell đầu đồng bộ nhánh `main` và giải nén vào `/content/processed`. Lần đầu khởi tạo backbone cần kết nối mạng để tải trọng số ImageNet. Khi chạy cục bộ, dùng thư mục `data/processed/` đã giải nén hoặc đặt ZIP ở `data/`.

| Notebook | Thực nghiệm | Tệp kết quả |
| --- | --- | --- |
| [04 · Phân loại CNN](notebooks/04_dl_classification.ipynb) | ResNet-18, MobileNetV3-Large và EfficientNet-B0 trên ROI. Mỗi backbone học riêng trên 200 và 2.000 mắt, chọn epoch theo Val Rank-1. | `dl_cls_resnet18.json`, `dl_cls_mobilenetv3.json`, `dl_cls_efficientnet_b0.json` |
| [05 · ArcFace](notebooks/05_dl_arcface.ipynb) | So sánh ROI với Rubber Sheet có kênh mặt nạ trên cùng bộ chia. Open-set Train có 1.400 lớp mắt. Chọn checkpoint theo Val EER và giữ nguyên ngưỡng Val khi tính FAR/FRR trên Test. | `dl_arcface_roi.json`, `dl_arcface_rubber_sheet.json` và hai CSV điểm Val/Test cho mỗi đầu vào |
| [06 · Tổng hợp](notebooks/06_final_comparison.ipynb) | Đọc kết quả từ 03–05. Xuất bảng nhận dạng, xác thực, ROC, DET, CMC, độ trễ và tỷ lệ lỗi theo loại cặp, chất lượng phân đoạn. | `results/comparison/` |

**Chống rò rỉ dữ liệu.** Ở notebook 05, một số ảnh Closed-set Test thuộc Open-set Train. Để báo cáo Rank-1 trên đủ 200 và 2.000 mắt, mỗi đầu vào có hai lần huấn luyện Closed-set mới từ ImageNet. Mỗi mô hình chỉ học trên Train tương ứng. Tâm của mỗi mắt được tính từ embedding Train không tăng cường. Val chọn checkpoint và Test dùng đúng checkpoint đó. Ảnh và mặt nạ dùng chung phép dịch vòng, mọi pipeline đều giữ nguyên chiều trái/phải. Các bộ chia và cặp chuẩn giữ nguyên, kể cả mẫu có tỷ lệ điểm ảnh hợp lệ thấp.

Notebook 05 cũng dùng chính checkpoint Open-set đã đóng băng để nhận dạng 300 mắt của 150 người Open-set Test. Trong nhóm chưa từng tham gia huấn luyện hay chọn checkpoint này, ảnh Closed-set Train tạo gallery, ảnh Closed-set Val/Test làm probe. Bảng riêng trong `results/dl_arcface/` ghi rõ số mắt và số probe, tách khỏi bảng 200/2.000 mắt.

JSON chuẩn nằm trong `results/metrics/`. Với xác thực, `results/scores/<experiment_id>_{val,test}_pairs.csv` chứa đủ `pair_id,label,pair_type,score` theo thứ tự gốc. Notebook đồng bộ các tệp vừa tạo về thư mục tương ứng dưới `MyDrive/prj3/results/`. Thời gian CNN là thời gian forward float32 theo batch trên thiết bị ghi trong JSON. Khi đọc biểu đồ độ trễ, đối chiếu cả công đoạn đo và phần cứng.

### Kiểm thử đơn vị
```bash
python -m unittest discover -s tests -v
```

Các test cần backbone dùng `pretrained=False` và ảnh tổng hợp. Bộ test tự bỏ qua phần cần `torchvision` hoặc `timm` nếu thiếu gói. Để chạy đủ trên CPU, dùng cặp phiên bản `torch` và `torchvision` tương thích cùng `timm`. Với PyTorch 2.2.0, dùng torchvision 0.17.0 và NumPy 1.26 trong môi trường ảo riêng.
