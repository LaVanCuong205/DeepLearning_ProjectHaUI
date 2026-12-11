"""Interactive Streamlit Demo Dashboard - HaUI Deep Learning Project.

Chủ đề: Xử lý hình ảnh để điều khiển ô tô bằng Deep Learning (CNN kết hợp DNN)
Chạy demo: streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.controller import AutonomousCarController
from src.preprocessing.image_processor import CONTEXT_FEATURE_NAMES, RoadImageProcessor
from src.utils import load_config, resolve_path

st.set_page_config(
    page_title="HaUI Deep Learning | Điều khiển ô tô CNN + DNN",
    page_icon="🚗",
    layout="wide",
)


@st.cache_resource
def load_controller(ckpt_path_str: str) -> AutonomousCarController:
    return AutonomousCarController(Path(ckpt_path_str))


def main() -> None:
    config = load_config("configs/config.yaml")
    ckpt_path = resolve_path(config["paths"]["checkpoint_dir"]) / "best_model.pt"
    sample_dir = resolve_path(config["paths"]["sample_data_dir"])
    figure_dir = resolve_path(config["paths"]["figure_dir"])
    log_dir = resolve_path(config["paths"]["log_dir"])

    st.title("🚗 Xử lý hình ảnh để điều khiển ô tô bằng Deep Learning (CNN + DNN)")
    st.caption(
        "Đồ án môn học Deep Learning — Trường Đại học Công nghiệp Hà Nội (HaUI) | "
        "Dữ liệu thực tế đa luồng: BDD100K (Mỹ) + KITTI (Đức) + LISA Traffic Lights (Mỹ) → Chuẩn 11 lớp Roboflow"
    )

    tab_demo, tab_cv, tab_eval = st.tabs(
        [
            "🎯 Dự đoán & Điều khiển thời gian thực",
            "🔬 Pipeline Xử lý ảnh OpenCV",
            "📊 Kết quả Huấn luyện & Đánh giá",
        ]
    )

    if not ckpt_path.exists():
        st.error(
            f"Chưa tìm thấy mô hình đã huấn luyện tại `{ckpt_path}`. "
            "Hãy chạy lệnh `python main.py --mode all --synthetic` trước."
        )
        return

    controller = load_controller(str(ckpt_path))
    processor = RoadImageProcessor(controller.config)

    # Sidebar input selection
    st.sidebar.header("⚙️ Cấu hình đầu vào")
    input_mode = st.sidebar.radio(
        "Chọn nguồn ảnh:", ["Ảnh mẫu có sẵn", "Tải ảnh camera hành trình lên"]
    )
    show_gradcam = st.sidebar.checkbox("Hiển thị bản đồ nhiệt Grad-CAM", value=True)

    bgr_image = None
    if input_mode == "Ảnh mẫu có sẵn":
        sample_files = sorted(
            [p for p in sample_dir.glob("*.jpg")] + [p for p in sample_dir.glob("*.png")]
        )
        if sample_files:
            chosen = st.sidebar.selectbox(
                "Chọn tình huống giao thông:", sample_files, format_func=lambda p: p.name
            )
            bgr_image = cv2.imread(str(chosen))
        else:
            st.sidebar.warning("Chưa có ảnh mẫu trong `data/sample/`.")
    else:
        uploaded = st.sidebar.file_uploader(
            "Chọn ảnh mặt đường (JPG/PNG)", type=["jpg", "jpeg", "png"]
        )
        if uploaded is not None:
            file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
            bgr_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    with tab_demo:
        if bgr_image is None:
            st.info("Vui lòng chọn ảnh mẫu hoặc tải lên một ảnh mặt đường ở thanh bên trái.")
        else:
            pred = controller.predict_frame(bgr_image, compute_gradcam=True)
            hud_bgr = controller.render_hud(bgr_image, pred, blend_gradcam=show_gradcam)

            col_img, col_ctrl = st.columns([1.45, 1.0])
            with col_img:
                st.subheader("Màn hình HUD điều khiển tự hành")
                st.image(
                    cv2.cvtColor(hud_bgr, cv2.COLOR_BGR2RGB),
                    use_container_width=True,
                )

            with col_ctrl:
                st.subheader("Quyết định điều khiển từ mạng CNN + DNN")
                st.success(f"**Lệnh điều khiển:** `{pred['action_label_vi']}`")
                m1, m2, m3 = st.columns(3)
                m1.metric("Góc lái", f"{pred['steering_deg']:+.1f}°", f"{pred['steering']:+.3f}")
                m2.metric("Ga (Throttle)", f"{pred['throttle']*100:.0f}%")
                m3.metric("Phanh (Brake)", f"{pred['brake']*100:.0f}%")

                st.markdown("**Trọng số hợp nhất Gated Fusion (CNN vs Context DNN):**")
                g1, g2 = st.columns(2)
                g1.metric("Nhánh CNN (Thị giác)", f"{pred['cnn_gate_weight']*100:.1f}%")
                g2.metric("Nhánh DNN (Ngữ cảnh)", f"{pred['dnn_gate_weight']*100:.1f}%")

                st.markdown("**Xác suất 5 hành động điều khiển:**")
                prob_df = pd.DataFrame(
                    {
                        "Hành động": list(pred["probabilities"].keys()),
                        "Xác suất": list(pred["probabilities"].values()),
                    }
                ).set_index("Hành động")
                st.bar_chart(prob_df)

            with st.expander("Xem 18 đặc trưng ngữ cảnh trích xuất đầu vào nhánh DNN"):
                feat_df = pd.DataFrame(
                    {
                        "Đặc trưng": CONTEXT_FEATURE_NAMES,
                        "Giá trị": [round(float(v), 4) for v in pred["context_vector"]],
                    }
                )
                st.dataframe(feat_df, use_container_width=True, hide_index=True)

    with tab_cv:
        if bgr_image is None:
            st.info("Vui lòng chọn ảnh để xem từng bước tiền xử lý ảnh OpenCV.")
        else:
            stages = processor.get_debug_stages(bgr_image)
            r1 = st.columns(3)
            r1[0].image(stages["original_rgb"], caption="1. Ảnh gốc BGR -> RGB", use_container_width=True)
            r1[1].image(stages["clahe_rgb"], caption="2. Cân bằng sáng CLAHE (LAB)", use_container_width=True)
            r1[2].image(stages["roi_rgb"], caption="3. Vùng quan tâm ROI", use_container_width=True)

            r2 = st.columns(3)
            r2[0].image(stages["canny_edges"], caption="4. Phát hiện biên Canny", use_container_width=True)
            r2[1].image(stages["lane_overlay_rgb"], caption="5. Làn đường Hough Transform", use_container_width=True)
            r2[2].image(
                stages["yuv_cnn_input"],
                caption=f"6. Tensor đầu vào CNN (128x128 {controller.config['preprocessing'].get('color_space', 'RGB')})",
                use_container_width=True,
            )

    with tab_eval:
        eval_json = log_dir / "evaluation_report.json"
        if eval_json.exists():
            with eval_json.open("r", encoding="utf-8") as f:
                report = json.load(f)
            cls = report["classification"]
            reg = report["regression"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Test Accuracy", f"{cls['accuracy']*100:.2f}%")
            c2.metric("Macro F1-Score", f"{cls['macro_f1']:.4f}")
            c3.metric("Steering MAE", f"{reg['steering_mae']:.4f}")
            c4.metric("Steering R²", f"{reg['steering_r2']:.4f}")
        else:
            st.warning("Chưa có file `outputs/logs/evaluation_report.json`. Hãy chạy `python main.py --mode evaluate`.")

        fig_pairs = [
            ("Biểu đồ huấn luyện (Loss / Accuracy / F1 / MAE)", figure_dir / "training_curves.png"),
            ("Ma trận nhầm lẫn (Confusion Matrix)", figure_dir / "confusion_matrix.png"),
            ("Đánh giá hồi quy góc lái, ga và phanh", figure_dir / "continuous_control_eval.png"),
            ("Minh họa dự đoán HUD + Grad-CAM trên tập Test", figure_dir / "sample_hud_predictions.png"),
        ]
        for title, fpath in fig_pairs:
            if fpath.exists():
                st.subheader(title)
                st.image(str(fpath), use_container_width=True)


if __name__ == "__main__":
    main()
