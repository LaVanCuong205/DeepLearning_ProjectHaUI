<div align="center">

**BỘ CÔNG THƯƠNG**  
**TRƯỜNG ĐẠI HỌC CÔNG NGHIỆP HÀ NỘI**  
**KHOA CÔNG NGHỆ THÔNG TIN**

---

# BÁO CÁO ĐỒ ÁN MÔN HỌC DEEP LEARNING

## ĐỀ TÀI:
### XỬ LÝ HÌNH ẢNH ĐỂ ĐIỀU KHIỂN Ô TÔ TỰ HÀNH BẰNG DEEP LEARNING SỬ DỤNG MẠNG CNN KẾT HỢP DNN TRÊN DỮ LIỆU GIAO THÔNG THỰC TẾ ĐA LUỒNG

| Thông tin | Chi tiết |
| :--- | :--- |
| **Học phần** | Deep Learning (Học sâu) |
| **Giảng viên hướng dẫn** | *(Điền tên Giảng viên)* |
| **Sinh viên thực hiện** | *(Điền Họ tên & Mã sinh viên)* |
| **Lớp** | *(Điền tên lớp)* |
| **Năm học** | 2026 – 2027 |

</div>

---

## LỜI MỞ ĐẦU

Trong kỷ nguyên trí tuệ nhân tạo và giao thông thông minh, công nghệ điều khiển ô tô tự hành dựa trên thị giác máy tính (Vision-based Autonomous Driving) đóng vai trò trọng tâm nhờ chi phí cảm biến camera thấp nhưng mang lại lượng thông tin ngữ nghĩa phong phú về làn đường, phương tiện, người đi bộ và hệ thống đèn tín hiệu.

Đồ án này xây dựng một hệ thống hoàn chỉnh giải quyết bài toán **Xử lý hình ảnh để điều khiển ô tô bằng mạng CNN kết hợp DNN**, đặc biệt chú trọng **tính thực tế cao** bằng cách thu thập và hợp nhất trực tiếp **3 luồng dữ liệu giao thông thực tế lớn trên không gian mạng** (**BDD100K — Mỹ**, **KITTI — Đức**, **LISA Traffic Lights — Mỹ**) về chung chuẩn **11 lớp Roboflow (`roboflow-gw7yv/self-driving-car`)**, kết hợp xử lý ảnh OpenCV, Transfer Learning (ResNet-18 + Spatial Attention), Gated Fusion DNN đa nhiệm, giải thích quyết định Grad-CAM và giao diện web demo tương tác.

---

## CHƯƠNG 1. CƠ SỞ LÝ THUYẾT

### 1.1. Tổng quan bài toán điều khiển ô tô tự hành bằng thị giác
Bài toán điều khiển ô tô từ khung hình camera hành trình đòi hỏi mô hình vừa hiểu được **cấu trúc hình học không gian** (làn đường, độ cong, vật cản ở các làn), vừa tuân thủ **ngữ nghĩa luật giao thông** (đèn đỏ dừng, đèn vàng giảm tốc, đèn xanh đi thẳng/rẽ trái). Hướng tiếp cận lai **CNN kết hợp DNN** khai thác tối đa ưu thế của cả hai dòng mạng:
- **CNN (Transfer Learning ResNet-18 + Spatial Attention):** Học biểu diễn thị giác sâu từ ảnh giao thông thực tế đa điều kiện (ngày/đêm, nắng/mưa, bóng đổ).
- **DNN (Context MLP + Gated Fusion Decision Head):** Xử lý vector đặc trưng ngữ cảnh giao thông & hình học làn đường, hợp nhất có trọng số với nhánh CNN để ra quyết định đồng thời cả hành động rời rạc và tín hiệu điều khiển liên tục (góc lái, ga, phanh).

### 1.2. Transfer Learning CNN, Spatial Attention và Grad-CAM
- **ResNet-18 Backbone:** Sử dụng trọng số tiền huấn luyện trên ImageNet, đóng băng các tầng đặc trưng cơ sở (`conv1 → layer2`) và tinh chỉnh (fine-tune) tầng ngữ nghĩa sâu `layer3` (256 kênh) để tránh overfitting trên tập dữ liệu thực tế đa miền và tăng tốc huấn luyện.
- **CBAM Spatial Attention:** Kết hợp bản đồ trung bình và cực đại theo kênh qua tầng tích chập `7×7` + hàm Sigmoid để nhấn mạnh khu vực đèn tín hiệu, phương tiện và vạch kẻ đường.
- **Grad-CAM:** Tính gradient của điểm phân loại hành động theo feature map cuối của nhánh CNN giúp trực quan hóa vùng ảnh quyết định lệnh điều khiển.

### 1.3. Mạng DNN đa phương thức và Cơ chế Gated Fusion
- **Context DNN:** Gồm 2 tầng ẩn (`18 → 64 → 64`) với `BatchNorm1d`, `ReLU`, `Dropout` và `Skip Connection` nhằm mã hóa 18 đặc trưng giao thông thành vector 64 chiều.
- **Gated Fusion + Decision DNN:** Tính cặp trọng số cổng Softmax $(g_{\text{CNN}}, g_{\text{DNN}})$ điều tiết động mức đóng góp giữa đặc trưng thị giác (128 chiều) và đặc trưng ngữ cảnh (64 chiều), sau đó đi qua 3 tầng Dense (`192 → 96 → 48`) xuất đồng thời 5 xác suất hành động và 3 kênh điều khiển liên tục (`Tanh` cho góc lái, `Sigmoid` cho ga và phanh).

---

## CHƯƠNG 2. THU THẬP DỮ LIỆU THỰC TẾ ĐA LUỒNG & XỬ LÝ HÌNH ẢNH

### 2.1. Hợp nhất 3 luồng dữ liệu giao thông thực tế trên không gian mạng
Module `src/data/multistream_ingestor.py` tải song song 12 luồng từ Hugging Face Datasets Server và ánh xạ đồng nhất toàn bộ nhãn về chuẩn **11 lớp Roboflow YOLOv8** (`biker`, `car`, `pedestrian`, `trafficLight`, `trafficLight-Green`, `trafficLight-GreenLeft`, `trafficLight-Red`, `trafficLight-RedLeft`, `trafficLight-Yellow`, `trafficLight-YellowLeft`, `truck`):

| STT | Luồng dữ liệu thực tế | Khu vực / Nguồn | Tập Train | Tập Valid | Tập Test | Tổng số ảnh |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | **BDD100K** (`dronefreak/BDD100K`) | Mỹ (UC Berkeley) — đô thị, cao tốc, đa thời tiết | 360 | 80 | 80 | **520** |
| 2 | **KITTI** (`dronefreak/KITTI`) | Đức (KIT Karlsruhe) — đường phố châu Âu | 360 | 80 | 80 | **520** |
| 3 | **LISA Traffic Lights** (`dronefreak/LISA-Traffic-Lights`) | Mỹ (UC San Diego) — ngã tư ngày/đêm 6 loại đèn | 360 | 80 | 80 | **520** |
| | **Tổng cộng (3 luồng thực tế)** | **Đa châu lục, đa thời tiết, ngày & đêm** | **1,080** | **240** | **240** | **1,560** |

Ngoài ra, hệ thống vẫn hỗ trợ tải trực tiếp hoặc import file ZIP từ bộ dữ liệu [Roboflow Universe (`roboflow-gw7yv/self-driving-car`)](https://universe.roboflow.com/roboflow-gw7yv/self-driving-car) qua `src/data/roboflow_downloader.py`.

### 2.2. Pipeline Xử lý ảnh OpenCV (`src/preprocessing/image_processor.py`)
1. **Cân bằng sáng thích nghi CLAHE (không gian LAB):** Tăng độ tương phản cục bộ cho ảnh ngược sáng, bóng râm và ảnh ban đêm.
2. **Tách vùng quan tâm ROI:** Giữ vùng đèn tín hiệu phía trên và toàn bộ mặt đường phía dưới, loại bỏ phần bầu trời thừa và nắp capo xe.
3. **Làm mịn Gaussian & Phát hiện biên Canny:** Tách biên vạch kẻ đường và vật cản.
4. **Biến đổi Hough xác suất (`HoughLinesP`):** Ước lượng vạch làn trái/phải, tính `lane_offset ∈ [-1, 1]` và `lane_curvature ∈ [-1, 1]`.
5. **Phân tích mật độ biên 3 vùng & Saliency màu đèn HSV:** Phục vụ đồng thời đặc trưng huấn luyện và suy luận trực tiếp trên ảnh mới.
6. **Chuẩn hóa Tensor đầu vào CNN (`128 × 128`, RGB chuẩn hóa `[-1, 1]`):** Phù hợp tối ưu cho Transfer Learning ResNet-18.

![Pipeline xử lý ảnh OpenCV trên ảnh giao thông thực tế](../outputs/figures/image_processing_pipeline.png)

### 2.3. Chuyển đổi sang nhãn Điều khiển & Tăng cường dữ liệu nhất quán vật lý
- **Vector 18 đặc trưng ngữ cảnh (đầu vào nhánh DNN):** Trạng thái 5 loại đèn tín hiệu, độ gần vật cản làn trái/giữa/phải, mức độ nguy hiểm người đi bộ/xe đạp, mật độ xe, độ thông thoáng hai làn bên, `lane_offset`, `lane_curvature` và mật độ biên Canny 3 vùng.
- **Nhãn điều khiển đa nhiệm:** 5 hành động rời rạc (`STOP`, `SLOW_DOWN`, `GO_STRAIGHT`, `STEER_LEFT`, `STEER_RIGHT`) và 3 tín hiệu liên tục (`steering`, `throttle`, `brake`).
- **Tăng cường dữ liệu nhất quán vật lý:** Lật ngang ảnh đồng bộ đảo dấu góc lái và hoán đổi `STEER_LEFT ↔ STEER_RIGHT` + hoán đổi đặc trưng trái/phải; kết hợp nhiễu quang học và Modality Dropout nhẹ (12%) để hai nhánh CNN và DNN cùng học hiệu quả.

---

## CHƯƠNG 3. KIẾN TRÚC MÔ HÌNH LAI CNN KẾT HỢP DNN

### 3.1. Phân bổ tham số mô hình `HybridCNNDNNController`

| Thành phần | Mô tả kiến trúc | Đầu vào → Đầu ra | Tham số huấn luyện |
| :--- | :--- | :--- | ---: |
| **CNNVisualBackbone** | ResNet-18 (`conv1..layer2` đóng băng; fine-tune `layer3`) + `SpatialAttention (7×7)` + Dual Pool (`Avg+Max`) + Projection | `(B, 3, 128, 128)` → `(B, 128)` | 2,165,730 |
| **ContextDNNBranch** | MLP (`18 → 64 → 64 → 64`) + `BatchNorm1d` + `Dropout` + Skip Connection | `(B, 18)` → `(B, 64)` | 11,136 |
| **FusionControlDNN** | Gated Fusion (Softmax Gate) + Decision DNN (`192 → 192 → 96 → 48`) + 3 Output Heads | `(B, 128) + (B, 64)` → `5 logits + 3 controls` | 61,690 |
| **Tổng cộng** | **Mô hình lai CNN + DNN (Transfer Learning)** | **Đa phương thức → Đa nhiệm** | **2,238,556** |

### 3.2. Hàm mất mát đa nhiệm có cân bằng lớp & cân bằng nhánh

$$
\mathcal{L}_{\text{total}} = w_{\text{cls}}\mathcal{L}_{\text{CE}}^{\text{sqrt-w}}(\hat{y}_{\text{act}}, y_{\text{act}}) + w_{\text{steer}}\mathcal{L}_{\text{SmoothL1}}(\hat{s}, s) + w_{\text{thr}}\mathcal{L}_{\text{MSE}}(\hat{t}, t) + w_{\text{brk}}\mathcal{L}_{\text{MSE}}(\hat{b}, b) + \lambda_{\text{gate}}\,\mathbb{E}\left[(g_{\text{CNN}} - 0.5)^2\right]
$$

Với trọng số lớp làm mượt căn bậc hai (`sqrt inverse frequency`) giúp tránh lệch về lớp hiếm, $w_{\text{cls}}=1.0$, $w_{\text{steer}}=2.5$, $w_{\text{thr}}=1.0$, $w_{\text{brk}}=1.2$, và $\lambda_{\text{gate}}=0.40$.

---

## CHƯƠNG 4. THỰC NGHIỆM VÀ ĐÁNH GIÁ KẾT QUẢ

### 4.1. Quá trình huấn luyện trên 1,560 ảnh thực tế
- **Cấu hình:** `AdamW` (`lr = 8e-4`, `weight_decay = 1e-4`), `CosineAnnealingLR`, `batch_size = 16`, Gradient Clipping (`2.0`), 14 epochs (300.9s trên CPU).
- **Mô hình tốt nhất:** Đạt tại **Epoch 12** (`Val Loss = 1.1130`, `Val Acc = 78.75%`, đỉnh `Val Acc = 80.00%` tại Epoch 11, `Train Acc = 90.19%`).

![Biểu đồ quá trình huấn luyện trên dữ liệu thực tế đa luồng](../outputs/figures/training_curves.png)

### 4.2. Kết quả đánh giá trên tập kiểm thử độc lập (240 ảnh thực tế — BDD100K + KITTI + LISA)

#### Bảng 4.1. Hiệu năng phân loại 5 lệnh điều khiển

| Lệnh điều khiển | Precision | Recall | F1-Score | Số mẫu (Support) |
| :--- | :---: | :---: | :---: | :---: |
| `STOP` (Dừng xe an toàn) | **1.0000** | **0.9386** | **0.9683** | 114 |
| `SLOW_DOWN` (Giảm tốc) | 0.5484 | 0.5862 | 0.5667 | 29 |
| `GO_STRAIGHT` (Đi thẳng) | 0.7708 | 0.6727 | 0.7184 | 55 |
| `STEER_LEFT` (Rẽ trái) | 0.6000 | 0.6429 | 0.6207 | 14 |
| `STEER_RIGHT` (Rẽ phải) | 0.6410 | **0.8929** | 0.7463 | 28 |
| **Tổng thể (Accuracy / Macro / Weighted)** | **0.7120 / 0.8277** | **0.7467 / 0.8125** | **0.7241 / 0.8163** | **240 (Acc = 81.25%)** |

> **Nhận xét nổi bật về an toàn:** Trong toàn bộ 114 tình huống nguy cấp phải dừng (`STOP`) trên đường phố thực tế, mô hình dự đoán đúng **107/114** (Precision **100%**), 6 mẫu sai lệch đều được đưa sang mức an toàn liền kề là **`SLOW_DOWN`** (giảm tốc), và **0 mẫu** bị nhầm sang đi thẳng (`GO_STRAIGHT`).

#### Bảng 4.2. Hiệu năng hồi quy tín hiệu điều khiển liên tục & Cân bằng hợp nhất

| Kênh tín hiệu | MAE | RMSE | $R^2$ | Ý nghĩa thực tế |
| :--- | :---: | :---: | :---: | :--- |
| **Góc lái (`Steering`, `[-1, 1]`)** | **0.1080** | 0.1960 | 0.5805 | Sai số trung bình chỉ **~4.8°** trên dải ±45° |
| **Ga (`Throttle`, `[0, 1]`)** | **0.1141** | 0.1597 | — | Sai số 11.4% trên ảnh đa miền ngày/đêm |
| **Phanh (`Brake`, `[0, 1]`)** | **0.1174** | 0.1603 | — | Sai số 11.7% hành trình phanh |
| **Trọng số Gated Fusion** | CNN: **47.85%** | DNN: **52.15%** | — | Hai nhánh CNN và DNN phối hợp cân bằng tối ưu |

![Ma trận nhầm lẫn trên 240 ảnh thực tế](../outputs/figures/confusion_matrix.png)

![Đánh giá hồi quy góc lái, ga và phanh trên dữ liệu thực tế](../outputs/figures/continuous_control_eval.png)

### 4.3. Minh họa HUD điều khiển tự hành và bản đồ nhiệt Grad-CAM trên ảnh đường phố thật

![Minh họa dự đoán HUD và Grad-CAM trên ảnh thực tế](../outputs/figures/sample_hud_predictions.png)

---

## CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

### 5.1. Kết luận
Đồ án đã xây dựng thành công một hệ thống Deep Learning hoàn chỉnh, khoa học và thực tiễn cao:
- Thu thập, chuẩn hóa và hợp nhất thành công **1,560 ảnh camera hành trình thực tế** từ **3 luồng dữ liệu quốc tế (BDD100K, KITTI, LISA Traffic Lights)** về chuẩn 11 lớp Roboflow.
- Thiết kế và huấn luyện hiệu quả mô hình lai **Transfer Learning ResNet-18 CNN + Spatial Attention + Context DNN + Gated Fusion**, đạt **81.25% Test Accuracy** (Weighted F1 **0.8163**, `STOP` F1 **0.9683**, Steering MAE **0.1080** tương đương ~4.8°), cân bằng đóng góp giữa nhánh CNN (**47.85%**) và nhánh DNN (**52.15%**).
- Hoàn thiện giao diện web demo tương tác 1 chạm (`Chay_Giao_Dien_Demo.bat`) kèm bản đồ giải thích Grad-CAM phục vụ trực tiếp cho buổi trình bày/bảo vệ đồ án.

### 5.2. Hướng phát triển
1. Mở rộng quy mô nạp dữ liệu lên 10,000–50,000 ảnh thực tế từ BDD100K + Roboflow Self-Driving Car và huấn luyện trên GPU CUDA.
2. Tích hợp mô hình phát hiện đối tượng nhẹ **YOLOv8n** vào luồng suy luận thời gian thực để cấp trực tiếp hộp giới hạn vật thể cho nhánh Context DNN trên ảnh/video mới.
3. Kết hợp mô hình chuỗi thời gian (**ConvLSTM / Transformer**) xử lý video liên tiếp để dự đoán quỹ đạo và làm mượt góc lái.

---

## TÀI LIỆU THAM KHẢO

1. Bojarski, M. et al. (2016). *End to End Learning for Self-Driving Cars* (NVIDIA PilotNet). arXiv:1604.07316.
2. He, K. et al. (2016). *Deep Residual Learning for Image Recognition* (ResNet). CVPR 2016.
3. Woo, S. et al. (2018). *CBAM: Convolutional Block Attention Module*. ECCV 2018.
4. Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. ICCV 2017.
5. Yu, F. et al. (2020). *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning*. CVPR 2020.
6. Geiger, A. et al. (2013). *Vision meets Robotics: The KITTI Dataset*. IJRR 2013.
7. Jensen, M. B. et al. (2016). *Vision for Looking at Traffic Lights: Issues, Survey, and Perspectives* (LISA Dataset). IEEE T-ITS.
8. Roboflow Universe. *Self-Driving Car Dataset (`roboflow-gw7yv/self-driving-car`)*. https://universe.roboflow.com/roboflow-gw7yv/self-driving-car
