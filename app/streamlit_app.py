"""Interactive Streamlit Demo Dashboard (v2: Image + Video HUD + Telemetry + OpenCV).

Chủ đề: Xử lý hình ảnh & video để điều khiển ô tô bằng Deep Learning (CNN kết hợp DNN)
Chạy demo: nháy đúp Chay_Giao_Dien_Demo.bat hoặc `streamlit run app/streamlit_app.py`
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.controller import VIDEO_EXTENSIONS, AutonomousCarController
from src.preprocessing.image_processor import CONTEXT_FEATURE_NAMES, RoadImageProcessor
from src.utils import load_config, resolve_path

st.set_page_config(
    page_title="HaUI Deep Learning | Điều khiển ô tô CNN + DNN (Ảnh & Video)",
    page_icon="🚗",
    layout="wide",
)


@st.cache_resource
def load_controller(ckpt_path_str: str, ckpt_mtime: float) -> AutonomousCarController:
    del ckpt_mtime  # bust cache automatically whenever checkpoint is retrained
    return AutonomousCarController(Path(ckpt_path_str))


def main() -> None:
    config = load_config("configs/config.yaml")
    ckpt_path = resolve_path(config["paths"]["checkpoint_dir"]) / "best_model.pt"
    sample_dir = resolve_path(config["paths"]["sample_data_dir"])
    figure_dir = resolve_path(config["paths"]["figure_dir"])
    log_dir = resolve_path(config["paths"]["log_dir"])
    pred_dir = resolve_path(config["paths"]["prediction_dir"])

    st.title("🚗 Xử lý Hình ảnh & Video Điều khiển Ô tô Tự hành (CNN + DNN v2)")
    st.caption(
        "Đồ án Deep Learning — Trường Đại học Công nghiệp Hà Nội (HaUI) | "
        "MobileNetV3-Small + Full CBAM CNN & Action-Guided Context DNN | "
        "Dữ liệu thực tế: BDD100K (Mỹ) + KITTI (Đức) + LISA (Mỹ)"
    )

    if not ckpt_path.exists():
        st.error(
            f"Chưa tìm thấy mô hình đã huấn luyện tại `{ckpt_path}`. "
            "Hãy chạy lệnh `python main.py --mode train` trước."
        )
        return

    controller = load_controller(str(ckpt_path), ckpt_path.stat().st_mtime)
    processor = RoadImageProcessor(controller.config)

    tab_img, tab_vid, tab_cv, tab_eval = st.tabs(
        [
            "🖼️ Điều khiển từ Ảnh",
            "🎬 Điều khiển từ Video (MP4/AVI)",
            "🔬 Pipeline Xử lý ảnh OpenCV",
            "📊 Kết quả Huấn luyện & Đánh giá",
        ]
    )

    # Sidebar input selection for Image & OpenCV tabs
    st.sidebar.header("⚙️ Cấu hình Ảnh & Hiển thị")
    input_mode = st.sidebar.radio(
        "Nguồn ảnh kiểm thử:", ["Ảnh thực tế mẫu có sẵn", "Tải ảnh camera hành trình lên"]
    )
    show_gradcam = st.sidebar.checkbox("Phủ bản đồ nhiệt Grad-CAM", value=True)

    bgr_image = None
    if input_mode == "Ảnh thực tế mẫu có sẵn":
        sample_files = sorted(
            [p for p in sample_dir.glob("*.jpg")] + [p for p in sample_dir.glob("*.png")]
        )
        if sample_files:
            chosen = st.sidebar.selectbox(
                "Chọn tình huống đường phố thật:", sample_files, format_func=lambda p: p.name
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

    st.sidebar.divider()
    st.sidebar.info(
        "**Chế độ Webcam trực tiếp (Desktop):**\n"
        "`python main.py --mode predict --input webcam`"
    )

    # ------------------------------------------------------------------
    # TAB 1: IMAGE INFERENCE
    # ------------------------------------------------------------------
    with tab_img:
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
                st.subheader("Quyết định điều khiển từ mạng CNN + DNN v2")
                st.success(
                    f"**Lệnh điều khiển:** `{pred['action_label_vi']}` "
                    f"({pred['confidence']*100:.1f}% | {pred['inference_ms']:.1f} ms)"
                )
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

    # ------------------------------------------------------------------
    # TAB 2: VIDEO INFERENCE WITH TEMPORAL EMA SMOOTHING
    # ------------------------------------------------------------------
    with tab_vid:
        st.subheader("🎬 Phân tích & Điều khiển trên luồng Video hành trình (MP4 / AVI / MOV)")
        c_left, c_right = st.columns([1.2, 1.0])

        with c_left:
            vid_source = st.radio(
                "Chọn nguồn Video:",
                ["Video hành trình mẫu có sẵn", "Tải Video từ máy tính (.mp4 / .avi / .mov)"],
                horizontal=True,
            )
            selected_video_path: Path | None = None
            if vid_source == "Video hành trình mẫu có sẵn":
                sample_vids = sorted(
                    [p for p in sample_dir.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS]
                )
                if sample_vids:
                    selected_video_path = st.selectbox(
                        "Chọn video mẫu:", sample_vids, format_func=lambda p: p.name
                    )
                else:
                    st.warning("Chưa có video mẫu trong `data/sample/`. Hãy tải video từ máy tính.")
            else:
                up_vid = st.file_uploader(
                    "Tải Video camera hành trình", type=["mp4", "avi", "mov", "mkv"]
                )
                if up_vid is not None:
                    tmp_in = Path(tempfile.gettempdir()) / f"haui_in_{up_vid.name}"
                    tmp_in.write_bytes(up_vid.read())
                    selected_video_path = tmp_in

        with c_right:
            use_smooth = st.checkbox("Bật lọc làm mượt theo thời gian (Temporal EMA)", value=True)
            ema_alpha = st.slider(
                "Hệ số EMA alpha (nhỏ = mượt hơn)", min_value=0.10, max_value=0.90, value=0.35, step=0.05
            )
            vid_gradcam = st.checkbox("Phủ Grad-CAM trên từng khung hình video (chậm hơn nhẹ)", value=False)
            p1, p2 = st.columns(2)
            max_frames = p1.number_input("Giới hạn số frame tối đa", min_value=10, max_value=1200, value=180, step=30)
            frame_stride = p2.number_input("Bước nhảy frame (stride)", min_value=1, max_value=5, value=1, step=1)

        if selected_video_path is not None and st.button("🚀 Chạy phân tích Video HUD", type="primary"):
            out_vid = pred_dir / f"hud_{selected_video_path.stem}.mp4"
            out_csv = pred_dir / f"hud_{selected_video_path.stem}_telemetry.csv"
            prog_bar = st.progress(0, text="Đang khởi tạo bộ suy luận video CNN + DNN...")

            def _on_progress(done: int, total: int) -> None:
                pct = min(100, int(round(100.0 * done / max(1, total))))
                prog_bar.progress(pct, text=f"Đang xử lý khung hình {done}/{total} ({pct}%)...")

            summary = controller.predict_video(
                input_video=selected_video_path,
                output_video=out_vid,
                output_csv=out_csv,
                blend_gradcam=vid_gradcam,
                use_smoothing=use_smooth,
                ema_alpha=ema_alpha,
                max_frames=int(max_frames),
                frame_stride=int(frame_stride),
                progress_callback=_on_progress,
            )
            prog_bar.progress(100, text="Hoàn tất xử lý video!")

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Số khung hình đã xử lý", f"{summary['frames_processed']}")
            s2.metric("Tốc độ xử lý", f"{summary['avg_inference_fps']:.1f} FPS")
            s3.metric("Độ trễ trung bình", f"{summary['avg_inference_ms']:.1f} ms/frame")
            s4.metric("Codec xuất", summary["codec"])

            if out_vid.exists():
                vid_bytes = out_vid.read_bytes()
                st.video(vid_bytes)
                d1, d2 = st.columns(2)
                d1.download_button(
                    "⬇️ Tải Video HUD (.mp4)",
                    data=vid_bytes,
                    file_name=out_vid.name,
                    mime="video/mp4",
                )
                if out_csv.exists():
                    d2.download_button(
                        "⬇️ Tải dữ liệu Telemetry (.csv)",
                        data=out_csv.read_bytes(),
                        file_name=out_csv.name,
                        mime="text/csv",
                    )

            tel_df: pd.DataFrame = summary["telemetry_df"]
            if len(tel_df) > 0:
                st.markdown("### 📈 Biểu đồ Telemetry điều khiển theo thời gian")
                c_g1, c_g2 = st.columns(2)
                with c_g1:
                    st.caption("Góc lái dự đoán theo thời gian (độ)")
                    st.line_chart(tel_df.set_index("time_sec")[["steering_deg"]])
                with c_g2:
                    st.caption("Ga (Throttle) và Phanh (Brake) theo thời gian")
                    st.line_chart(tel_df.set_index("time_sec")[["throttle", "brake"]])

                st.caption("Phân bố lệnh điều khiển trong toàn bộ video")
                act_df = pd.DataFrame(
                    {
                        "Hành động": list(summary["action_distribution"].keys()),
                        "Số khung hình": list(summary["action_distribution"].values()),
                    }
                ).set_index("Hành động")
                st.bar_chart(act_df)

    # ------------------------------------------------------------------
    # TAB 3: OPENCV IMAGE PROCESSING STAGES
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # TAB 4: TRAINING & EVALUATION METRICS
    # ------------------------------------------------------------------
    with tab_eval:
        eval_json = log_dir / "evaluation_report.json"
        if eval_json.exists():
            with eval_json.open("r", encoding="utf-8") as f:
                report = json.load(f)
            cls = report["classification"]
            reg = report["regression"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Test Accuracy", f"{cls['accuracy']*100:.2f}%")
            c2.metric("Weighted / Macro F1", f"{cls['per_class']['weighted avg']['f1-score']:.4f} / {cls['macro_f1']:.4f}")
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
