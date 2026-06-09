from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import gradio as gr

# Xử lý nhập khẩu tương thích cao khi chạy dạng module hoặc chạy script trực tiếp
try:
    from .infer import (
        REPO_ROOT, TASKS, TASK_COLORS, DodnetCase, build_plotly_figure, 
        label_to_two_channels, list_cases, run_case, run_custom_case, hex_to_rgb
    )
except ImportError:
    from infer import (
        REPO_ROOT, TASKS, TASK_COLORS, DodnetCase, build_plotly_figure, 
        label_to_two_channels, list_cases, run_case, run_custom_case, hex_to_rgb
    )

TASK_LABELS: Dict[str, int] = {
    "liver": 0, "kidney": 1, "hepaticvessel": 2, "pancreas": 3,
    "colon": 4, "lung": 5, "spleen": 6,
}

# Hàm unpack bẫy lỗi tệp Gradio an toàn khi tải file dạng nifti (.nii.gz)
def get_robust_path(input_file: Any) -> Path | None:
    if input_file is None:
        return None
    if isinstance(input_file, list):
        if len(input_file) == 0:
            return None
        input_file = input_file[0]
    if hasattr(input_file, "name"):
        return Path(input_file.name)
    return Path(str(input_file))

def overlay_mask(ax, mask: Any, color: Tuple[float, float, float], alpha: float = 0.5) -> None:
    if mask is None or mask.sum() == 0:
        return
    import numpy as np
    mask_rgba = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.float32)
    mask_rgba[..., 0] = color[0]
    mask_rgba[..., 1] = color[1]
    mask_rgba[..., 2] = color[2]
    mask_rgba[..., 3] = (mask > 0).astype(np.float32) * alpha
    ax.imshow(mask_rgba, interpolation="nearest")

def case_choices(data_root: Path) -> Tuple[List[DodnetCase], List[str]]:
    cases = list_cases(data_root)
    return cases, [f"{i:04d} | {case.display_name}" for i, case in enumerate(cases)]

def labels_for(cases: List[DodnetCase], task_label: str, query: str = "") -> Tuple[List[str], Dict[str, DodnetCase]]:
    task_id = TASK_LABELS[str(task_label)]
    q = str(query or "").strip().lower()
    filtered: List[DodnetCase] = []
    for case in cases:
        if case.task_id != task_id:
            continue
        text = f"{case.case_id} {case.image_path}".lower()
        if q and q not in text:
            continue
        filtered.append(case)
    labels = [f"{i:04d} | {case.display_name}" for i, case in enumerate(filtered)]
    return labels, dict(zip(labels, filtered))

def prediction_hwd_to_channels(pred_hwd, task_id: int):
    import numpy as np
    pred_dhw = pred_hwd.transpose((2, 0, 1))
    pred_cdhw = np.zeros((2,) + pred_dhw.shape, dtype=np.uint8)
    if task_id == 6:
        pred_cdhw[0] = pred_dhw == 1
    elif task_id in (4, 5):
        pred_cdhw[1] = pred_dhw == 1
    else:
        pred_cdhw[0] = pred_dhw == 1
        pred_cdhw[1] = pred_dhw == 2
    return pred_cdhw

def default_slice_for(pred_cdhw, gt_cdhw, task_id: int) -> int:
    import numpy as np
    if gt_cdhw is not None and gt_cdhw[1].sum() > 0:
        scores = gt_cdhw[1].sum(axis=(1, 2))
    elif pred_cdhw[1].sum() > 0:
        scores = pred_cdhw[1].sum(axis=(1, 2))
    elif gt_cdhw is not None and gt_cdhw[0].sum() > 0:
        scores = gt_cdhw[0].sum(axis=(1, 2))
    elif pred_cdhw[0].sum() > 0:
        scores = pred_cdhw[0].sum(axis=(1, 2))
    else:
        scores = np.zeros(pred_cdhw.shape[1], dtype=np.float32)
    return int(np.argmax(scores))


# ==========================================================
# TAB 1: HIỂN THỊ LÁT CẮT 3 CỘT (CÓ GROUND TRUTH)
# ==========================================================

def render_slice_view(state: Dict[str, Any] | None, z: int, show_organ: bool, show_tumor: bool):
    if not state:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib
    import numpy as np

    task_id = int(state["task_id"])
    image_hwd = np.asanyarray(nib.load(state["image_path"]).dataobj).astype(np.float32)
    pred_hwd = np.asanyarray(nib.load(state["pred_path"]).dataobj).astype(np.uint8)
    image_dhw = image_hwd.transpose((2, 0, 1))
    pred_cdhw = prediction_hwd_to_channels(pred_hwd, task_id)

    gt_cdhw = None
    label_path = state.get("label_path")
    if label_path:
        label_hwd = np.asanyarray(nib.load(label_path).dataobj).astype(np.int16)
        gt_hwd = label_to_two_channels(label_hwd, task_id)
        gt_cdhw = gt_hwd.transpose((0, 3, 1, 2))

    z = int(max(0, min(int(z), image_dhw.shape[0] - 1)))
    img_show = np.clip(image_dhw[z], -200, 250)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax in axes:
        ax.imshow(img_show, cmap="gray")
        ax.axis("off")

    axes[0].set_title(f"Original | {state['display_name']} | z={z}")
    
    colors = TASK_COLORS[task_id]
    
    if show_organ and TASKS[task_id]["organ"] is not None and colors["organ"] is not None:
        rgb = hex_to_rgb(colors["organ"])
        overlay_mask(axes[1], pred_cdhw[0, z], color=rgb, alpha=0.35)
    if show_tumor and TASKS[task_id]["tumor"] is not None and colors["tumor"] is not None:
        rgb = hex_to_rgb(colors["tumor"])
        overlay_mask(axes[1], pred_cdhw[1, z], color=rgb, alpha=0.55)
    axes[1].set_title("Prediction Overlay")

    if gt_cdhw is not None:
        if show_organ and TASKS[task_id]["organ"] is not None and colors["organ"] is not None:
            rgb = hex_to_rgb(colors["organ"])
            overlay_mask(axes[2], gt_cdhw[0, z], color=rgb, alpha=0.35)
        if show_tumor and TASKS[task_id]["tumor"] is not None and colors["tumor"] is not None:
            rgb = hex_to_rgb(colors["tumor"])
            overlay_mask(axes[2], gt_cdhw[1, z], color=rgb, alpha=0.55)
        axes[2].set_title("Ground Truth Overlay")
    else:
        axes[2].set_title("Ground Truth Unavailable")

    fig.tight_layout()
    return fig

def load_prediction_channels(pred_path: str, task_id: int):
    import nibabel as nib
    import numpy as np
    pred_hwd = np.asanyarray(nib.load(str(pred_path)).dataobj).astype(np.uint8)
    return prediction_hwd_to_channels(pred_hwd, task_id)

def selected_prediction_path(state: Dict[str, Any], use_postprocessing: bool) -> str:
    return state["pp_pred_path"] if use_postprocessing else state["raw_pred_path"]

def selected_dice(state: Dict[str, Any], use_postprocessing: bool) -> Dict[str, Any]:
    return state["dice_pp"] if use_postprocessing else state["dice_raw"]

def render_3d_view(state: Dict[str, Any] | None, use_postprocessing: bool, show_organ: bool, show_tumor: bool):
    if not state:
        return None
    task_id = int(state["task_id"])
    pred_cdhw = load_prediction_channels(selected_prediction_path(state, use_postprocessing), task_id)
    return build_plotly_figure(
        state["case"], pred_cdhw, tuple(float(v) for v in state["spacing_xyz"]),
        selected_dice(state, use_postprocessing), show_organ=bool(show_organ), show_tumor=bool(show_tumor),
    )

def render_all_views(state: Dict[str, Any] | None, z: int, use_postprocessing: bool, show_organ: bool, show_tumor: bool):
    if not state:
        return None, None, "", ""
    task_id = int(state["task_id"])
    pred_path = selected_prediction_path(state, use_postprocessing)
    view_state = dict(state)
    view_state["pred_path"] = pred_path
    fig3d = render_3d_view(state, use_postprocessing, show_organ, show_tumor)
    slice_fig = render_slice_view(view_state, z, show_organ, show_tumor)
    dice = selected_dice(state, use_postprocessing)
    dice_text = "\n".join(f"{name}: {'-' if value is None else f'{float(value):.4f}'}" for name, value in dice.items())
    return fig3d, slice_fig, pred_path, dice_text

def render_slice_only_wrapper(state: Dict[str, Any] | None, z: int, use_postprocessing: bool, show_organ: bool, show_tumor: bool):
    if not state:
        return None
    view_state = dict(state)
    view_state["pred_path"] = selected_prediction_path(state, use_postprocessing)
    return render_slice_view(view_state, z, show_organ, show_tumor)


# ==========================================================
# TAB 2: HIỂN THỊ LÁT CẮT 2 CỘT (KHÔNG CÓ GROUND TRUTH)
# ==========================================================

def render_custom_slice_view(custom_state: Dict[str, Any] | None, z: int, show_organ: bool, show_tumor: bool):
    if not custom_state:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib
    import numpy as np

    image_hwd = np.asanyarray(nib.load(custom_state["image_path"]).dataobj).astype(np.float32)
    image_dhw = image_hwd.transpose((2, 0, 1))
    
    z = int(max(0, min(int(z), image_dhw.shape[0] - 1)))
    img_show = np.clip(image_dhw[z], -200, 250)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax in axes:
        ax.imshow(img_show, cmap="gray")
        ax.axis("off")

    axes[0].set_title(f"Original CT Image | z={z}")

    task_predictions = custom_state["task_predictions"]
    for task_name in custom_state["selected_tasks"]:
        task_id = TASK_LABELS[task_name]
        colors = TASK_COLORS[task_id]
        pred_cdhw = task_predictions[task_name]
        
        if show_organ and colors["organ"] is not None:
            rgb = hex_to_rgb(colors["organ"])
            overlay_mask(axes[1], pred_cdhw[0, z], color=rgb, alpha=0.35)
        if show_tumor and colors["tumor"] is not None:
            rgb = hex_to_rgb(colors["tumor"])
            overlay_mask(axes[1], pred_cdhw[1, z], color=rgb, alpha=0.55)
            
    axes[1].set_title("Merged Predictions")
    fig.tight_layout()
    return fig

def render_custom_all_views(custom_state: Dict[str, Any] | None, z: int, show_organ: bool, show_tumor: bool):
    if not custom_state:
        return None, None
    import plotly.graph_objects as go
    
    fig3d = go.Figure()
    spacing_xyz = custom_state["spacing_xyz"]
    task_predictions = custom_state["task_predictions"]
    
    try:
        from .infer import add_mesh
    except ImportError:
        from infer import add_mesh

    for task_name in custom_state["selected_tasks"]:
        task_id = TASK_LABELS[task_name]
        colors = TASK_COLORS[task_id]
        pred_cdhw = task_predictions[task_name]

        if show_organ and colors["organ"] is not None and pred_cdhw[0].sum() > 0:
            add_mesh(fig3d, go, pred_cdhw[0], spacing_xyz, colors["organ"], f"{task_name.capitalize()} Organ")
        if show_tumor and colors["tumor"] is not None and pred_cdhw[1].sum() > 0:
            add_mesh(fig3d, go, pred_cdhw[1], spacing_xyz, colors["tumor"], f"{task_name.capitalize()} Tumor")
        
    fig3d.update_layout(
        title="DoDNet Arbitrary Inference 3D Structural Mesh",
        scene={"aspectmode": "data", "xaxis": {"visible": False}, "yaxis": {"visible": False}, "zaxis": {"visible": False}, "dragmode": "orbit"},
        showlegend=True,
        legend=dict(
            x=1.05, y=1, traceorder="normal",
            font=dict(family="Arial", size=12),
            bgcolor="rgba(255, 255, 255, 0.5)",
            bordercolor="Black", borderwidth=1
        ),
        margin={"l": 0, "r": 0, "t": 42, "b": 0}, paper_bgcolor="#f7f8fa"
    )
    
    slice_fig = render_custom_slice_view(custom_state, z, show_organ, show_tumor)
    return fig3d, slice_fig


def build_app(data_root: Path, checkpoint: Path, output_dir: Path) -> gr.Blocks:
    cases, _ = case_choices(data_root)
    initial_labels, case_by_label = labels_for(cases, "liver")

    def refresh(root_text: str, task_label: str, case_query: str):
        nonlocal cases, case_by_label
        root = Path(root_text)
        cases, _ = case_choices(root)
        new_labels, case_by_label = labels_for(cases, task_label, case_query)
        value = new_labels[0] if new_labels else None
        status = f"Đã nạp {len(cases)} ca mẫu; hiển thị {len(new_labels)} ca."
        return gr.Dropdown(choices=new_labels, value=value), status

    def update_case_list(task_label: str, case_query: str):
        nonlocal case_by_label
        new_labels, case_by_label = labels_for(cases, task_label, case_query)
        value = new_labels[0] if new_labels else None
        return gr.Dropdown(choices=new_labels, value=value), f"Đang hiển thị {len(new_labels)} ca khớp với {task_label}."

    # Hàm bẫy lỗi an toàn cho Tab 1
    def infer(selected: str, device: str, patch_batch_size: int, use_postprocessing: bool, show_organ: bool, show_tumor: bool, progress=gr.Progress()):
        if not selected or selected not in case_by_label:
            gr.Warning("Yêu cầu chọn một ca hợp lệ trong danh sách.")
            return None, None, gr.update(), None, "", "", ""
        
        try:
            case = case_by_label[selected]
            info = TASKS[case.task_id]
            show_organ = bool(show_organ and info["organ"] is not None)
            show_tumor = bool(show_tumor and info["tumor"] is not None)

            def progress_cb(value: int, message: str) -> None:
                progress(value / 100.0, desc=message)

            result = run_case(
                case, checkpoint=checkpoint, output_dir=output_dir, device_name=device,
                patch_batch_size=int(patch_batch_size), use_postprocessing=bool(use_postprocessing),
                show_organ=show_organ, show_tumor=show_tumor, progress_cb=progress_cb,
            )
            
            import json
            import nibabel as nib
            import numpy as np

            meta = json.loads(result.metrics_path.read_text(encoding="utf-8"))
            selected_pred_path = meta["prediction_pp"] if use_postprocessing else meta["prediction_raw"]
            pred_hwd = np.asanyarray(nib.load(selected_pred_path).dataobj).astype(np.uint8)
            pred_cdhw = prediction_hwd_to_channels(pred_hwd, case.task_id)
            fig = build_plotly_figure(
                case, pred_cdhw, tuple(float(v) for v in meta["spacing_xyz"]),
                meta["dice_pp"] if use_postprocessing else meta["dice_raw"],
                show_organ=show_organ, show_tumor=show_tumor,
            )
            gt_cdhw = None
            if case.label_path is not None and case.label_path.is_file():
                label_hwd = np.asanyarray(nib.load(str(case.label_path)).dataobj).astype(np.int16)
                gt_cdhw = label_to_two_channels(label_hwd, case.task_id).transpose((0, 3, 1, 2))
                
            default_z = default_slice_for(pred_cdhw, gt_cdhw, case.task_id)
            
            # CẬP NHẬT: Trỏ đường dẫn image_path về tệp ảnh đã tiền xử lý resampled của mô hình để khớp Shape 100%
            slice_state = {
                "case": case, "task_id": case.task_id, "display_name": case.display_name,
                "image_path": meta["image_path"], 
                "label_path": str(case.label_path) if case.label_path is not None else "",
                "pred_path": selected_pred_path, "raw_pred_path": meta["prediction_raw"], "pp_pred_path": meta["prediction_pp"],
                "spacing_xyz": meta["spacing_xyz"], "dice_raw": meta["dice_raw"], "dice_pp": meta["dice_pp"],
            }
            slice_fig = render_slice_view(slice_state, default_z, show_organ, show_tumor)
            z_update = gr.update(value=default_z, minimum=0, maximum=max(0, pred_cdhw.shape[1] - 1), step=1)
            dice_text = "\n".join(f"{name}: {'-' if value is None else f'{value:.4f}'}" for name, value in result.dice.items())
            return fig, slice_fig, z_update, slice_state, selected_pred_path, str(result.metrics_path), dice_text
        except Exception as e:
            import traceback
            traceback.print_exc()
            gr.Warning(f"Không thể suy luận ca: {str(e)}")
            return None, None, gr.update(), None, "", "", ""

    # Hàm bẫy lỗi an toàn cho Tab 2
    def custom_infer(input_file: Any, selected_tasks: List[str], device: str, bs: int, use_pp: bool, show_org: bool, show_tum: bool, progress=gr.Progress()):
        if not input_file:
            gr.Warning("Vui lòng tải lên tệp ảnh CT giải phẫu (.nii / .nii.gz)")
            return None, None, gr.update(), None, "", ""
        if not selected_tasks or len(selected_tasks) == 0:
            gr.Warning("Hãy chọn ít nhất một cấu trúc giải phẫu để chạy mô hình suy luận.")
            return None, None, gr.update(), None, "", ""
            
        try:
            def progress_cb(value: int, message: str) -> None:
                progress(value / 100.0, desc=message)

            real_path = get_robust_path(input_file)
            if not real_path or not real_path.exists():
                gr.Warning("Không thể định vị được tệp tin ảnh CT trên hệ thống. Vui lòng thử upload lại.")
                return None, None, gr.update(), None, "", ""
                
            res = run_custom_case(
                image_path=real_path, selected_tasks=selected_tasks,
                checkpoint=checkpoint, output_dir=output_dir, device_name=device,
                patch_batch_size=int(bs), use_postprocessing=bool(use_pp), progress_cb=progress_cb
            )
            
            import numpy as np
            scores = res.merged_cdhw.sum(axis=(0, 2, 3))
            default_z = int(np.argmax(scores)) if res.merged_cdhw.sum() > 0 else 0
            
            # CẬP NHẬT: Trỏ đường dẫn image_path về tệp ảnh đã tiền xử lý resampled của mô hình để khớp Shape 100%
            custom_state = {
                "image_path": str(res.image_path), 
                "pred_path": str(res.pred_path), 
                "spacing_xyz": res.spacing_xyz,
                "task_predictions": res.task_predictions,
                "selected_tasks": selected_tasks
            }
            fig3d, slice_fig = render_custom_all_views(custom_state, default_z, show_org, show_tum)
            z_update = gr.update(value=default_z, minimum=0, maximum=max(0, res.merged_cdhw.shape[1] - 1), step=1)
            return fig3d, slice_fig, z_update, custom_state, str(res.pred_path), str(res.metrics_path)
        except Exception as e:
            import traceback
            traceback.print_exc()
            gr.Warning(f"Lỗi phân tích tệp NIfTI: {str(e)}")
            return None, None, gr.update(), None, "", ""

    with gr.Blocks(title="DoDNet Multi-Task Segmentation Evaluation Suite") as demo:
        gr.Markdown("# Hệ thống đánh giá mô hình phân vùng hình ảnh y khoa 3D đa nhiệm (DoDNet)")
        
        with gr.Tabs():
            # ----------------- TAB 1: DATASET CÓ SẴN (Ground Truth -> 3 Cột) -----------------
            with gr.TabItem("Tập dữ liệu thử nghiệm (Có nhãn mẫu)"):
                with gr.Row():
                    data_root_box = gr.Textbox(value=str(data_root), label="Dataset Root")
                    refresh_btn = gr.Button("Nạp lại danh sách")
                status = gr.Textbox(value=f"Đã nạp {len(cases)} ca mẫu.", label="Trạng thái", interactive=False)

                task_radio = gr.Radio(["liver", "kidney", "hepaticvessel", "pancreas", "colon", "lung", "spleen"], value="liver", label="Cơ quan cần hiển thị")
                case_query = gr.Textbox(value="", label="Nhập ký tự để lọc Case", placeholder="Ví dụ: liver_94")
                case_dropdown = gr.Dropdown(choices=initial_labels, value=initial_labels[0] if initial_labels else None, label="Case mục tiêu")

                with gr.Row():
                    device = gr.Radio(["cuda", "cpu"], value="cuda", label="Thiết bị")
                    patch_batch_size = gr.Slider(1, 8, value=2, step=1, label="Patch Batch Size")

                run_btn = gr.Button("Bắt đầu suy luận mẫu", variant="primary")
                viewer = gr.Plot(label="Cấu trúc mô phỏng 3D Prediction")
                
                gr.Markdown("## CT Slice Viewer (2D Tầng Z)")
                slice_state = gr.State(None)
                with gr.Row():
                    use_pp = gr.Checkbox(value=True, label="Kích hoạt Hậu xử lý hình thái (Morphological Post-processing)")
                    show_organ = gr.Checkbox(value=True, label="Hiển thị mặt nạ cơ quan")
                    show_tumor = gr.Checkbox(value=True, label="Hiển thị mặt nạ khối u")
                z_slider = gr.Slider(0, 1, value=0, step=1, label="Lát cắt Z", interactive=True)
                slice_viewer = gr.Plot(label="Original CT Slice | Prediction Mask | Ground Truth Mask")
                with gr.Row():
                    pred_path = gr.Textbox(label="Đường dẫn file NIfTI đầu ra", interactive=False)
                    metrics_path = gr.Textbox(label="Đường dẫn file JSON chỉ số", interactive=False)
                dice_box = gr.Textbox(label="Chỉ số tương đồng Dice", interactive=False)

                refresh_btn.click(refresh, inputs=[data_root_box, task_radio, case_query], outputs=[case_dropdown, status])
                task_radio.change(update_case_list, inputs=[task_radio, case_query], outputs=[case_dropdown, status])
                case_query.change(update_case_list, inputs=[task_radio, case_query], outputs=[case_dropdown, status])
                run_btn.click(infer, inputs=[case_dropdown, device, patch_batch_size, use_pp, show_organ, show_tumor], outputs=[viewer, slice_viewer, z_slider, slice_state, pred_path, metrics_path, dice_box])
                
                # TỐI ƯU: Kéo thanh Z_Slider chỉ cập nhật Slice 2D, giữ nguyên Plotly 3D
                z_slider.change(
                    render_slice_only_wrapper,
                    inputs=[slice_state, z_slider, use_pp, show_organ, show_tumor],
                    outputs=[slice_viewer]
                )

            # ----------------- TAB 2: SUY LUẬN TỰ DO (KHÔNG GROUND TRUTH -> 2 CỘT) -----------------
            with gr.TabItem("Suy luận tự do trên ảnh CT (Không nhãn)"):
                gr.Markdown("### Tải lên tệp ảnh CT 3D bất kỳ và tích chọn một hoặc nhiều cấu trúc để suy luận gộp đồng thời.")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        custom_file_input = gr.File(label="Tải lên tệp CT (.nii / .nii.gz)", file_types=[".nii", ".nii.gz"], type="filepath")
                        
                        custom_task_checkbox = gr.CheckboxGroup(
                            choices=["liver", "kidney", "hepaticvessel", "pancreas", "colon", "lung", "spleen"],
                            value=["liver"],
                            label="Tích chọn (các) cấu trúc cần nhận diện"
                        )
                        
                        with gr.Row():
                            custom_device = gr.Radio(["cuda", "cpu"], value="cuda", label="Thiết bị")
                            custom_bs = gr.Slider(1, 8, value=2, step=1, label="Patch Batch Size")
                        custom_pp = gr.Checkbox(value=True, label="Sử dụng hậu xử lý hình thái học (Post-processing)")
                        custom_run_btn = gr.Button("Suy luận gộp đa nhiệm", variant="primary")
                        
                    with gr.Column(scale=2):
                        custom_3d_viewer = gr.Plot(label="Mô phỏng cấu trúc 3D gộp")
                
                gr.Markdown("---")
                gr.Markdown("### Lát cắt 2D theo trục Axial")
                custom_slice_state = gr.State(None)
                
                with gr.Row():
                    custom_show_org = gr.Checkbox(value=True, label="Hiển thị mặt nạ cơ quan")
                    custom_show_tum = gr.Checkbox(value=True, label="Hiển thị mặt nạ khối u")
                custom_z_slider = gr.Slider(0, 1, value=0, step=1, label="Tầng lát cắt Z", interactive=True)
                
                custom_slice_viewer = gr.Plot(label="Original CT Slice | Merged Prediction Overlay")
                
                with gr.Row():
                    custom_out_pred_path = gr.Textbox(label="Đường dẫn file NIfTI gộp đầu ra", interactive=False)
                    custom_out_meta_path = gr.Textbox(label="Đường dẫn file JSON thông số", interactive=False)

                custom_run_btn.click(
                    custom_infer,
                    inputs=[custom_file_input, 
                            custom_task_checkbox, 
                            custom_device, 
                            custom_bs, 
                            custom_pp, 
                            custom_show_org, 
                            custom_show_tum],
                    outputs=[custom_3d_viewer, custom_slice_viewer, custom_z_slider, custom_slice_state, custom_out_pred_path, custom_out_meta_path]
                )
                
                # TỐI ƯU TAB 2: Di chuyển lát cắt Z CHỈ vẽ lại ảnh 2D, KHÔNG tải lại khung 3D Plotly giúp kéo mượt mà
                custom_z_slider.change(
                    render_custom_slice_view,
                    inputs=[custom_slice_state, custom_z_slider, custom_show_org, custom_show_tum],
                    outputs=[custom_slice_viewer]
                )
                    
    return demo

def main() -> int:
    parser = argparse.ArgumentParser(description="Gradio UI for DoDNet DynConv experiments.")
    parser.add_argument("--data-root", type=Path, default=Path(r"D:\0123456_spacing_same_test"))
    parser.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "weight" / "MOTS_DynConv_weight_tumor_focus_continue_e60_e52.pth")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    demo = build_app(args.data_root, args.checkpoint, args.output_dir)
    server_name = "0.0.0.0" if args.share else args.host
    demo.launch(server_name=server_name, server_port=args.port, share=args.share)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())