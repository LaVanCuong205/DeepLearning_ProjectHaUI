# 🚗 Xử lý Hình ảnh để Điều khiển Ô tô Tự hành bằng Deep Learning (CNN kết hợp DNN)

> **Đồ án môn học Deep Learning — Trường Đại học Công nghiệp Hà Nội (HaUI)**  
> **Kiến trúc:** Mạng lai **Transfer Learning CNN (ResNet-18 + Spatial Attention)** kết hợp **DNN (Context MLP + Gated Fusion Decision Head)**  
> **Dữ liệu thực tế đa luồng:** Hợp nhất 3 bộ dữ liệu giao thông thực tế công khai (**BDD100K — Mỹ**, **KITTI — Đức**, **LISA Traffic Lights — Mỹ**) về chung chuẩn **11 lớp Roboflow** ([`roboflow-gw7yv/self-driving-car`](https://universe.roboflow.com/roboflow-gw7yv/self-driving-car))

---

## 1. Dữ liệu thực tế đa luồng trên không gian mạng (Multi-Stream Real-World Data)

Thay vì chỉ dùng dữ liệu giả lập hay 1 nguồn đơn lẻ, hệ thống xây dựng bộ thu thập đa luồng (`src/data/multistream_ingestor.py`) kết nối trực tiếp tới **3 kho dữ liệu camera hành trình thực tế nổi tiếng thế giới** trên Hugging Face Hub (tổng **1,560 ảnh thực tế** — `1,080 train / 240 valid / 240 test`, đồng thời vẫn hỗ trợ tải trực tiếp từ **Roboflow Universe API/ZIP**):

| Luồng dữ liệu | Quốc gia / Tổ chức | Đặc trưng thực tế | Số ảnh đã nạp |
| :--- | :--- | :--- | :---: |
| **1. BDD100K** (`dronefreak/BDD100K`) | Mỹ (UC Berkeley) | Đô thị, cao tốc, ngày/đêm, nắng/mưa, có nhãn màu đèn giao thông | **520** (360/80/80) |
| **2. KITTI** (`dronefreak/KITTI`) | Đức (KIT Karlsruhe) | Đường phố châu Âu thực tế (ô tô, xe tải, người đi bộ, xe đạp) | **520** (360/80/80) |
| **3. LISA Traffic Lights** (`dronefreak/LISA-Traffic-Lights`) | Mỹ (UC San Diego) | Ngã tư ngày/đêm đủ 6 trạng thái đèn (`go`, `stop`, `warning`, `*Left`) | **520** (360/80/80) |
| **4. Roboflow Universe** (tùy chọn API/ZIP) | `roboflow-gw7yv/self-driving-car` | Chuẩn hóa 11 lớp YOLOv8 chung cho toàn bộ hệ thống | *Tùy chọn mở rộng* |

---

## 2. Kiến trúc mạng lai CNN kết hợp DNN

```mermaid
flowchart LR
    A["3 Luồng Camera Thực Tế<br/>BDD100K + KITTI + LISA<br/>(Chuẩn 11 lớp Roboflow)"] --> B["OpenCV Preprocessing<br/>CLAHE → ROI → RGB 128×128"]
    A --> C["OpenCV Lane & Scene Context<br/>Canny + Hough + 18 Features"]
    B --> D["Nhánh CNN (Transfer Learning)<br/>ResNet-18 + Spatial Attention<br/>Embedding 128-d (2.17M params)"]
    C --> E["Nhánh Context DNN<br/>MLP 18→64→64→64<br/>Embedding 64-d (11.1K params)"]
    D --> F["Gated Fusion<br/>(CNN 47.85% + DNN 52.15%)"]
    E --> F
    F --> G["Decision DNN Head<br/>192 → 96 → 48 (61.7K params)"]
    G --> H["Phân loại 5 lệnh điều khiển<br/>STOP / SLOW / STRAIGHT / LEFT / RIGHT"]
    G --> I["Hồi quy liên tục<br/>Steering, Throttle, Brake"]
```

- **Tổng tham số huấn luyện:** **2,238,556** (CNN ResNet-18 `layer3` + Spatial Attention: `2,165,730` | Context DNN: `11,136` | Fusion Decision DNN: `61,690`).
- **Xử lý ảnh OpenCV (`src/preprocessing/image_processor.py`):** CLAHE cân bằng sáng (LAB) → ROI → Canny Edge → Probabilistic Hough Transform ước lượng `lane_offset`, `lane_curvature`, mật độ biên 3 vùng & màu đèn HSV.
- **Giải thích mô hình:** Tích hợp **Grad-CAM** và giao diện **HUD điều khiển tự hành** trực quan.

---

## 3. Khởi chạy nhanh 1 chạm (Windows)

- **Nháy đúp** vào file **`Chay_Giao_Dien_Demo.bat`** ngay trong thư mục gốc để mở giao diện Web Demo tương tác (Streamlit) tại `http://localhost:8501`.

### Hoặc chạy qua dòng lệnh (PowerShell)
```powershell
# Cài đặt thư viện
python -m pip install -r requirements.txt

# Tải 1,560 ảnh giao thông thực tế đa luồng (BDD100K + KITTI + LISA) và huấn luyện trọn bộ
python main.py --mode all --real-streams --epochs 14

# Hoặc dùng dữ liệu từ Roboflow Universe (API key hoặc file ZIP YOLOv8)
python main.py --mode download --api-key YOUR_ROBOFLOW_API_KEY
# python main.py --mode download --local-zip "path\to\self-driving-car.yolov8.zip"
python main.py --mode prepare
python main.py --mode train --epochs 14
python main.py --mode evaluate
python main.py --mode predict --input data/sample --gradcam

# Chạy kiểm thử đơn vị
python -m pytest

# Mở giao diện Demo
python main.py --mode demo
```

---

## 4. Kết quả thực nghiệm trên dữ liệu thực tế đa luồng (240 ảnh Test độc lập)

Đánh giá trên **240 ảnh đường phố thực tế** (80 BDD100K + 80 KITTI + 80 LISA, mô hình lưu tại `outputs/checkpoints/best_model.pt`):

| Nhóm chỉ số | Chỉ số đánh giá | Kết quả thực tế |
| :--- | :--- | :---: |
| **Phân loại lệnh điều khiển** | **Test Accuracy** | **81.25%** |
| | **Weighted F1-Score** | **0.8163** |
| | **Macro F1-Score / Macro Recall** | **0.7241 / 0.7467** |
| | **Lớp an toàn `STOP` (Precision / Recall / F1)** | **100.0% / 93.86% / 0.9683** *(0 mẫu nhầm sang `GO_STRAIGHT`)* |
| **Hồi quy tín hiệu liên tục** | **Steering MAE** (chuẩn hóa `[-1, 1]`) | **0.1080** *(~4.8° trên dải ±45°)* |
| | **Throttle MAE** (`[0, 1]`) | **0.1141** |
| | **Brake MAE** (`[0, 1]`) | **0.1174** |
| **Cân bằng hợp nhất đa nhánh** | **Gated Weight (CNN / Context DNN)** | **47.85% / 52.15%** |

---

## 5. Cấu trúc thư mục & Báo cáo học thuật

- Báo cáo đồ án đầy đủ 5 chương chuẩn **Trường Đại học Công nghiệp Hà Nội**: [`docs/BAO_CAO_DO_AN_HAUI.md`](docs/BAO_CAO_DO_AN_HAUI.md)
- Notebook phân tích dữ liệu (EDA): [`notebooks/01_EDA_and_Pipeline_Demo.ipynb`](notebooks/01_EDA_and_Pipeline_Demo.ipynb)
- Biểu đồ 300 DPI đã sinh sẵn trong `outputs/figures/`:
  - `image_processing_pipeline.png`
  - `training_curves.png`
  - `confusion_matrix.png`
  - `continuous_control_eval.png`
  - `sample_hud_predictions.png`
