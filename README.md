# 🚗 Xử lý Hình ảnh & Video Điều khiển Ô tô Tự hành bằng Deep Learning (CNN kết hợp DNN v2)

> **Đồ án môn học Deep Learning — Trường Đại học Công nghiệp Hà Nội (HaUI)**  
> **Kiến trúc tối ưu v2:** **Transfer Learning MobileNetV3-Small + Full CBAM (Channel & Spatial Attention)** kết hợp **Context DNN & Action-Guided Gated Fusion Decision DNN** (**1,045,560 tham số**, **44.9 ms/frame**)  
> **Đầu vào đa dạng:** Hỗ trợ đầy đủ **Ảnh (`JPG/PNG`)**, **Thư mục ảnh**, **Video hành trình (`MP4/AVI/MOV`)** kèm bộ lọc làm mượt **Temporal EMA Smoother**, và **Camera/Webcam trực tiếp**  
> **Dữ liệu thực tế đa luồng:** Hợp nhất 3 bộ dữ liệu giao thông thực tế (**BDD100K — Mỹ**, **KITTI — Đức**, **LISA Traffic Lights — Mỹ**) về chuẩn **11 lớp Roboflow** ([`roboflow-gw7yv/self-driving-car`](https://universe.roboflow.com/roboflow-gw7yv/self-driving-car))

---

## 1. Dữ liệu thực tế đa luồng (1,560 ảnh camera hành trình thật)

| Luồng dữ liệu | Quốc gia / Tổ chức | Đặc trưng thực tế | Số ảnh đã nạp |
| :--- | :--- | :--- | :---: |
| **1. BDD100K** (`dronefreak/BDD100K`) | Mỹ (UC Berkeley) | Đô thị, cao tốc, ngày/đêm, nắng/mưa, có nhãn màu đèn giao thông | **520** (360/80/80) |
| **2. KITTI** (`dronefreak/KITTI`) | Đức (KIT Karlsruhe) | Đường phố châu Âu thực tế (ô tô, xe tải, người đi bộ, xe đạp) | **520** (360/80/80) |
| **3. LISA Traffic Lights** (`dronefreak/LISA-Traffic-Lights`) | Mỹ (UC San Diego) | Ngã tư ngày/đêm đủ 6 trạng thái đèn (`go`, `stop`, `warning`, `*Left`) | **520** (360/80/80) |
| **4. Roboflow Universe** (tùy chọn API/ZIP) | `roboflow-gw7yv/self-driving-car` | Chuẩn 11 lớp YOLOv8 chung cho toàn bộ hệ thống | *Tùy chọn mở rộng* |

---

## 2. Sơ đồ kiến trúc tối ưu CNN + DNN v2 (Ảnh, Video & Webcam)

```mermaid
flowchart LR
    A["Đầu vào đa dạng<br/>Ảnh / Video MP4 / Webcam"] --> B["OpenCV Preprocessing<br/>ROI → Resize 128×128 → CLAHE → ImageNet RGB"]
    A --> C["OpenCV Lane & Scene Context<br/>Canny + Hough + 18 Features"]
    B --> D["Nhánh CNN v2<br/>MobileNetV3-Small + Full CBAM<br/>(958K params → Embedding 128-d)"]
    C --> E["Nhánh Context DNN<br/>LayerNorm Residual MLP<br/>(11.2K params → Embedding 64-d)"]
    D --> F["Gated Fusion<br/>(CNN 45.0% + DNN 55.0%)"]
    E --> F
    F --> G["Action-Guided Decision DNN<br/>(76.3K params)"]
    G --> H["5 Lệnh điều khiển + 3 Tín hiệu liên tục<br/>Steering, Throttle, Brake"]
    H --> I["Temporal EMA Smoother (Video)<br/>HUD + Grad-CAM + Telemetry CSV"]
```

---

## 3. So sánh hiệu năng v1 vs v2 (trên cùng 240 ảnh Test thực tế)

| Chỉ số đánh giá | Bản v1 (ResNet-18) | **Bản v2 (MobileNetV3 + Full CBAM + Action-Guided)** | Cải thiện |
| :--- | :---: | :---: | :---: |
| **Tham số huấn luyện** | 2,238,556 | **1,045,560** | **-53.3% gọn nhẹ hơn** |
| **Test Accuracy** | 81.25% | **84.58%** | **+3.33%** |
| **Weighted F1 / Macro F1** | 0.8163 / 0.7241 | **0.8503 / 0.7858** | **+6.17% Macro-F1** |
| **Lớp an toàn `STOP` (Prec / Rec / F1)** | 100% / 93.9% / 0.968 | **100% / 93.0% / 0.964** *(0 mẫu nhầm đi thẳng)* | **An toàn tuyệt đối** |
| **Steering MAE / RMSE** | 0.1080 / 0.1960 | **0.0785 (~3.5°) / 0.1491** | **Giảm 27.3% sai số** |
| **Steering $R^2$** | 0.5805 | **0.7574** | **+17.69%** |
| **Throttle MAE / Brake MAE** | 0.1141 / 0.1174 | **0.0647 / 0.0569** | **Giảm 43% – 52% sai số** |
| **Tốc độ suy luận Video (CPU)** | ~130 ms/frame | **44.9 ms/frame (~22 FPS lõi / 11 FPS full HUD+H.264)** | **Nhanh gấp ~3 lần** |

---

## 4. Hướng dẫn chạy nhanh (Ảnh, Video & Webcam)

### Cách 1: Giao diện Web Demo 1 chạm (Windows — hỗ trợ cả Ảnh & Video MP4)
- **Nháy đúp** vào file **`Chay_Giao_Dien_Demo.bat`** để mở giao diện Streamlit (`http://localhost:8501`):
  - **Tab 1 (`Điều khiển từ Ảnh`):** Thử 8 ảnh thực tế BDD100K/KITTI/LISA hoặc tải ảnh từ máy + Grad-CAM.
  - **Tab 2 (`Điều khiển từ Video`):** Chọn `demo_real_driving.mp4` hoặc tải video hành trình `.mp4/.avi/.mov` từ máy → phát video HUD H.264 trực tiếp, tải xuống `.mp4` + `.csv` và xem **biểu đồ Telemetry góc lái / ga / phanh theo thời gian**.

### Cách 2: Chạy qua dòng lệnh (PowerShell)
```powershell
# 1. Cài đặt thư viện
python -m pip install -r requirements.txt

# 2. Huấn luyện & đánh giá mô hình v2 trên dữ liệu thực tế
python main.py --mode train --epochs 16
python main.py --mode evaluate

# 3. Dự đoán trên Ảnh hoặc Thư mục
python main.py --mode predict --input data/sample/sample_bdd100k_go_straight.jpg --gradcam

# 4. Dự đoán trên Video hành trình (.mp4 / .avi / .mov) -> xuất Video HUD + Telemetry CSV
python main.py --mode predict --input data/sample/demo_real_driving.mp4

# 5. Chạy Camera / Webcam thời gian thực (nhấn 'q' để thoát)
python main.py --mode predict --input webcam

# 6. Chạy kiểm thử tự động (4/4 unit tests)
python -m pytest
```

---

## 5. Tài liệu báo cáo & Biểu đồ khoa học
- Báo cáo đầy đủ 5 chương chuẩn HaUI: [`docs/BAO_CAO_DO_AN_HAUI.md`](docs/BAO_CAO_DO_AN_HAUI.md)
- Bản tóm tắt định dạng Word (`.docx`): [`docs/TOM_TAT_DO_AN_CNN_DNN_HAUI.docx`](docs/TOM_TAT_DO_AN_CNN_DNN_HAUI.docx)
- Notebook EDA: [`notebooks/01_EDA_and_Pipeline_Demo.ipynb`](notebooks/01_EDA_and_Pipeline_Demo.ipynb)
