from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
import scipy.ndimage as ndimage
from scipy.ndimage import (
    gaussian_filter, binary_opening, binary_closing, 
    binary_fill_holes, generate_binary_structure, binary_dilation, distance_transform_edt
)
from skimage.measure import label as cc_label

REPO_ROOT = Path(__file__).resolve().parents[1]
A_DYNCONV = REPO_ROOT / "a_DynConv"
if str(A_DYNCONV) not in sys.path:
    sys.path.insert(0, str(A_DYNCONV))

ProgressCallback = Callable[[int, str], None]

TASKS: Dict[int, Dict[str, object]] = {
    0: {"key": "0Liver", "name": "Liver", "organ": "liver", "tumor": "liver tumor"},
    1: {"key": "1Kidney", "name": "Kidney", "organ": "kidney", "tumor": "kidney tumor"},
    2: {"key": "2HepaticVessel", "name": "Hepatic vessel", "organ": "hepatic vessel", "tumor": "hepatic vessel tumor"},
    3: {"key": "3Pancreas", "name": "Pancreas", "organ": "pancreas", "tumor": "pancreas tumor"},
    4: {"key": "4Colon", "name": "Colon tumor", "organ": None, "tumor": "colon tumor"},
    5: {"key": "5Lung", "name": "Lung tumor", "organ": None, "tumor": "lung tumor"},
    6: {"key": "6Spleen", "name": "Spleen", "organ": "spleen", "tumor": None},
}

TASK_COLORS = {
    0: {"organ": "#3498db", "tumor": "#e67e22"},  # Gan: Xanh dương, Cam
    1: {"organ": "#9b59b6", "tumor": "#e74c3c"},  # Thận: Tím, Đỏ
    2: {"organ": "#1abc9c", "tumor": "#d35400"},  # Mạch máu gan: Ngọc bích, Cam sậm
    3: {"organ": "#f1c40f", "tumor": "#e67e22"},  # Tuyến tụy: Vàng, Cam
    4: {"organ": None,      "tumor": "#c0392b"},  # Đại tràng: Đỏ sậm
    5: {"organ": None,      "tumor": "#7f8c8d"},  # Phổi: Xám
    6: {"organ": "#e91e63", "tumor": None},       # Lách: Hồng sậm
}

TASK_PATCH_SIZE = {
    0: (48, 192, 192),
    1: (48, 192, 192),
    2: (48, 192, 192),
    3: (48, 192, 192),
    4: (48, 192, 192),
    5: (48, 192, 192),
    6: (48, 192, 192),
}
TASK_THRESHOLDS = {
    0: (0.5, 0.5),
    1: (0.5, 0.7),
    2: (0.5, 0.5),
    3: (0.5, 0.5),
    4: (0.5, 0.5),
    5: (0.5, 0.5),
    6: (0.6, 0.6),
}


@dataclass(frozen=True)
class DodnetCase:
    task_id: int
    task_name: str
    case_id: str
    image_path: Path
    label_path: Optional[Path]

    @property
    def display_name(self) -> str:
        return f"{self.task_id}{self.task_name}/{self.case_id}"


@dataclass
class InferenceResult:
    case: DodnetCase
    pred_path: Path
    label_path: Optional[Path]
    html_path: Path
    metrics_path: Path
    dice: Dict[str, Optional[float]]


@dataclass
class CustomInferenceResult:
    image_path: Path
    pred_path: Path
    html_path: Path
    metrics_path: Path
    merged_cdhw: np.ndarray
    spacing_xyz: Tuple[float, float, float]
    task_predictions: Dict[str, np.ndarray]


def hex_to_rgb(hex_str: str) -> Tuple[float, float, float]:
    hex_str = hex_str.lstrip('#')
    return tuple(int(hex_str[i:i+2], 16) / 255.0 for i in (0, 2, 4))


def emit(progress_cb: Optional[ProgressCallback], value: int, message: str) -> None:
    if progress_cb is not None:
        progress_cb(max(0, min(100, int(value))), message)


def find_existing(paths: Iterable[Path]) -> Optional[Path]:
    for path in paths:
        if path.is_file():
            return path
    return None


def list_cases(data_root: Path) -> List[DodnetCase]:
    root = Path(data_root)
    cases: List[DodnetCase] = []
    for task_id, info in TASKS.items():
        task_dir = root / str(info["key"])
        if not task_dir.is_dir():
            continue
        task_name = str(info["name"])

        images_tr = task_dir / "imagesTr"
        labels_tr = task_dir / "labelsTr"
        if images_tr.is_dir():
            for img in sorted(images_tr.glob("*.nii*"), key=lambda p: p.name):
                if img.name.endswith(".nii") or img.name.endswith(".nii.gz"):
                    label = labels_tr / img.name
                    cases.append(
                        DodnetCase(
                            task_id=task_id,
                            task_name=task_name,
                            case_id=img.name.replace(".nii.gz", "").replace(".nii", ""),
                            image_path=img,
                            label_path=label if label.is_file() else None,
                        )
                    )

        origin = task_dir / "origin"
        if origin.is_dir():
            for case_dir in sorted([p for p in origin.iterdir() if p.is_dir()], key=lambda p: p.name):
                img = find_existing([case_dir / "imaging.nii.gz", case_dir / "imaging.nii"])
                if img is None:
                    continue
                label = find_existing([case_dir / "segmentation.nii.gz", case_dir / "segmentation.nii"])
                cases.append(
                    DodnetCase(
                        task_id=task_id,
                        task_name=task_name,
                        case_id=case_dir.name,
                        image_path=img,
                        label_path=label,
                    )
                )
    return cases


def safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in text)


def truncate_hu(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32, copy=True)
    image[image <= -325] = -325
    image[image >= 325] = 325
    return image / 325.0


def label_to_two_channels(label_hwd: np.ndarray, task_id: int) -> np.ndarray:
    if task_id in (0, 1, 3):
        organ = label_hwd >= 1
        tumor = label_hwd == 2
    elif task_id == 2:
        organ = label_hwd == 1
        tumor = label_hwd == 2
    elif task_id in (4, 5):
        organ = None
        tumor = label_hwd == 1
    elif task_id == 6:
        organ = label_hwd == 1
        tumor = None
    else:
        raise ValueError(f"Unsupported task_id={task_id}")

    out = np.zeros((2,) + label_hwd.shape, dtype=np.uint8)
    if organ is not None:
        out[0] = organ.astype(np.uint8)
    if tumor is not None:
        out[1] = tumor.astype(np.uint8)
    return out


def two_channels_to_label(mask_cdhw: np.ndarray, task_id: int) -> np.ndarray:
    mask = np.asarray(mask_cdhw > 0, dtype=np.uint8)
    seg = np.zeros(mask.shape[1:], dtype=np.uint8)
    if task_id == 6:
        seg[mask[0] > 0] = 1
    elif task_id in (4, 5):
        seg[mask[1] > 0] = 1
    else:
        seg[mask[0] > 0] = 1
        seg[mask[1] > 0] = 2
    return seg


def load_model(
    checkpoint: Path,
    device: torch.device,
    weight_std: bool = True,
    use_data_parallel: bool = True,
) -> torch.nn.Module:
    from unet3D_DynConv882 import UNet3D

    model = UNet3D(num_classes=2, weight_std=weight_std)
    state = torch.load(str(checkpoint), map_location="cpu")
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    fixed = {}
    for key, value in state.items():
        name = str(key)
        if name.startswith("module."):
            name = name[len("module.") :]
        fixed[name] = value
    model.load_state_dict(fixed, strict=True)
    model.to(device)
    if use_data_parallel and device.type == "cuda" and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    model.eval()
    return model


# ==========================================================
# CÁC HÀM TRỢ GIÚP HỆ THỐNG TIỀN XỬ LÝ CHUẨN HÓA SPACING
# ==========================================================

def resample_volume(volume: np.ndarray, current_spacing: Tuple[float, float, float], target_spacing=(0.8, 0.8, 1.5), order: int = 1) -> np.ndarray:
    if np.allclose(current_spacing, target_spacing, rtol=1e-2):
        return volume
    zoom_factors = [c / t for c, t in zip(current_spacing, target_spacing)]
    return ndimage.zoom(volume, zoom_factors, order=order)


# ==========================================================
# CÁC HÀM TRỢ GIÚP HẬU XỬ LÝ CHUYÊN SÂU KHỬ NHIỄU
# ==========================================================

def connected_components(mask: np.ndarray) -> np.ndarray:
    return cc_label(mask.astype(np.uint8), connectivity=2)


def keep_largest_components(mask: np.ndarray, keep_num: int = 1, min_size: int = 1) -> np.ndarray:
    lab = connected_components(mask)
    if lab.max() == 0:
        return np.zeros_like(mask, dtype=np.uint8)
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    keep_ids = np.argsort(counts)[::-1][:keep_num]
    keep_ids = [i for i in keep_ids if counts[i] >= min_size]
    if len(keep_ids) == 0:
        return np.zeros_like(mask, dtype=np.uint8)
    return np.isin(lab, keep_ids).astype(np.uint8)


def remove_small_components(mask: np.ndarray, min_size: int = 50) -> np.ndarray:
    lab = connected_components(mask)
    if lab.max() == 0:
        return mask.astype(np.uint8)
    out = mask.astype(np.uint8).copy()
    for cid in range(1, lab.max() + 1):
        if np.sum(lab == cid) <= min_size:
            out[lab == cid] = 0
    return out.astype(np.uint8)


def clean_organ_noise_3d(organ_mask: np.ndarray, keep_num: int = 1, min_size: int = 1000) -> np.ndarray:
    """Bẻ gãy cầu nối mỏng nhiễu 3D bằng phép toán mở trước, sau đó mới lọc LCC."""
    if organ_mask.sum() == 0:
        return organ_mask
    struct = generate_binary_structure(3, 1)
    opened = binary_opening(organ_mask.astype(bool), structure=struct, iterations=1)
    filtered = keep_largest_components(opened, keep_num=keep_num, min_size=min_size)
    return filtered.astype(np.uint8)


def filter_organ_by_2d_slice_continuity(organ_mask: np.ndarray, keep_num: int = 1) -> np.ndarray:
    """
    Theo dõi lát cắt 2D Axial: 
    - Với Liver/Spleen: keep_num=1 (chỉ lấy 1 nhu mô liên thông lớn nhất)
    - Với Kidney: keep_num=2 (để giữ song song cả hai bên thận gần đối xứng)
    """
    if organ_mask.sum() == 0:
        return organ_mask
    
    d, h, w = organ_mask.shape
    filtered = np.zeros_like(organ_mask, dtype=np.uint8)
    
    slice_areas = [organ_mask[z].sum() for z in range(d)]
    anchor_z = int(np.argmax(slice_areas))
    
    if slice_areas[anchor_z] == 0:
        return organ_mask
        
    anchor_lab = cc_label(organ_mask[anchor_z], connectivity=2)
    n_components = anchor_lab.max()
    if n_components > 0:
        counts = np.bincount(anchor_lab.ravel())
        counts[0] = 0
        # Lấy tối đa keep_num cụm lớn nhất có trên lát mốc anchor
        keep_ids = np.argsort(counts)[::-1][:keep_num]
        keep_ids = [i for i in keep_ids if counts[i] > 0]
        filtered[anchor_z] = np.isin(anchor_lab, keep_ids).astype(np.uint8)
    else:
        filtered[anchor_z] = organ_mask[anchor_z]

    # Duyệt tiến lên (Z+)
    for z in range(anchor_z + 1, d):
        prev_mask = filtered[z - 1]
        curr_mask = organ_mask[z]
        if curr_mask.sum() == 0:
            continue
        lab = cc_label(curr_mask, connectivity=2)
        for cid in range(1, lab.max() + 1):
            comp = lab == cid
            if np.logical_and(comp, prev_mask).sum() > 0:
                filtered[z][comp] = 1
                
    # Duyệt lùi xuống (Z-)
    for z in range(anchor_z - 1, -1, -1):
        next_mask = filtered[z + 1]
        curr_mask = organ_mask[z]
        if curr_mask.sum() == 0:
            continue
        lab = cc_label(curr_mask, connectivity=2)
        for cid in range(1, lab.max() + 1):
            comp = lab == cid
            if np.logical_and(comp, next_mask).sum() > 0:
                filtered[z][comp] = 1
                
    return filtered


def clean_tumor_noise_3d(tumor_mask: np.ndarray, min_size: int = 150) -> np.ndarray:
    """Lọc hạt u giả bằng Morphological Opening 3D kết hợp lọc thể tích liên thông."""
    if tumor_mask.sum() == 0:
        return tumor_mask
    struct = generate_binary_structure(3, 1)
    opened = binary_opening(tumor_mask.astype(bool), structure=struct, iterations=1)
    filtered = keep_largest_components(opened, keep_num=15, min_size=min_size)
    return filtered.astype(np.uint8)


def close_fill_2d(mask_dhw: np.ndarray, closing_iterations: int = 2) -> np.ndarray:
    out = np.zeros_like(mask_dhw, dtype=np.uint8)
    structure = generate_binary_structure(rank=2, connectivity=2)
    for z in range(mask_dhw.shape[0]):
        m = mask_dhw[z].astype(bool)
        if m.sum() == 0:
            continue
        m = binary_closing(m, structure=structure, iterations=closing_iterations)
        m = binary_fill_holes(m)
        out[z] = m.astype(np.uint8)
    return out.astype(np.uint8)


def open_2d(mask_dhw: np.ndarray, iterations: int = 1) -> np.ndarray:
    opened = np.zeros_like(mask_dhw, dtype=np.uint8)
    structure = generate_binary_structure(rank=2, connectivity=1)
    for z in range(mask_dhw.shape[0]):
        opened[z] = binary_opening(mask_dhw[z].astype(bool), structure=structure, iterations=iterations).astype(np.uint8)
    return opened.astype(np.uint8)


def keep_largest_2d_component_per_slice(mask_dhw: np.ndarray, min_area: int = 300) -> np.ndarray:
    out = np.zeros_like(mask_dhw, dtype=np.uint8)
    for z in range(mask_dhw.shape[0]):
        lab = cc_label(mask_dhw[z].astype(np.uint8), connectivity=2)
        if lab.max() == 0:
            continue
        counts = np.bincount(lab.ravel())
        counts[0] = 0
        largest_id = int(counts.argmax())
        if counts[largest_id] >= min_area:
            out[z][lab == largest_id] = 1
    return out.astype(np.uint8)


def fill_slice_gaps_3d(mask_dhw: np.ndarray, max_gap_slices: int = 1) -> np.ndarray:
    """Bịt các đứt gãy lát cắt giải phẫu dọc trục Z (chiều sâu)."""
    if mask_dhw.sum() == 0:
        return mask_dhw
    k_size = 2 * max_gap_slices + 1
    structure = np.zeros((k_size, 3, 3), dtype=bool)
    structure[:, 1, 1] = True
    closed = binary_closing(mask_dhw.astype(bool), structure=structure)
    return closed.astype(np.uint8)


def filter_tumor_by_vessel_distance(vessel_mask: np.ndarray, tumor_mask: np.ndarray, max_dist_voxels: float = 12.0) -> np.ndarray:
    """Chỉ giữ u mạch máu gan nằm trong bán kính lân cận mạch máu."""
    if vessel_mask.sum() == 0 or tumor_mask.sum() == 0:
        return np.zeros_like(tumor_mask)
    dist_map = distance_transform_edt(1 - vessel_mask)
    valid_region = dist_map <= max_dist_voxels
    return (tumor_mask * valid_region).astype(np.uint8)


def pp_nearest_anchor_component_2d(mask_dhw: np.ndarray, h_ratio=0.30, w_ratio=0.40, min_area=50, max_area_ratio=0.08, max_dist_ratio=0.35) -> Tuple[np.ndarray, Dict[str, Any]]:
    d, h, w = mask_dhw.shape
    anchor_y, anchor_x = int(h * h_ratio), int(w * w_ratio)
    max_area = int(h * w * max_area_ratio)
    max_dist2 = (h * max_dist_ratio) ** 2
    pred_pp = np.zeros_like(mask_dhw, dtype=np.uint8)
    kept_slices, kept_voxels = 0, 0
    for z in range(d):
        mask_2d = mask_dhw[z].astype(np.uint8)
        if mask_2d.sum() == 0:
            continue
        lab = cc_label(mask_2d, connectivity=2)
        best_id, best_score = None, 1e18
        for cid in range(1, lab.max() + 1):
            coords = np.argwhere(lab == cid)
            area = coords.shape[0]
            if area < min_area or area > max_area:
                continue
            cy, cx = coords.mean(axis=0)
            dist2 = (cy - anchor_y) ** 2 + (cx - anchor_x) ** 2
            if dist2 > max_dist2:
                continue
            score = dist2 - 0.02 * area
            if score < best_score:
                best_score, best_id = score, cid
        if best_id is not None:
            pred_pp[z][lab == best_id] = 1
            kept_slices += 1
            kept_voxels += int((lab == best_id).sum())
    debug = {"anchor_y": anchor_y, "anchor_x": anchor_x, "kept_slices": kept_slices, "kept_voxels": kept_voxels, "max_area": max_area, "max_dist2": max_dist2}
    return pred_pp.astype(np.uint8), debug


def continues_region_extract_organ_author(mask: np.ndarray, keep_region_nums: int) -> np.ndarray:
    mask_bool = np.zeros_like(mask, dtype=bool)
    regions = np.where(mask >= 1, np.ones_like(mask), np.zeros_like(mask))
    lab = connected_components(regions)
    n = int(lab.max())
    if n == 0:
        return np.zeros_like(mask, dtype=np.uint8)
    counts = np.zeros((n + 1, 1), dtype=np.int64)
    for i in range(0, n + 1):
        counts[i] = np.sum(lab == i)
    max_index = np.argsort(-counts, axis=0)
    count = 1
    for i in range(1, n + 1):
        if count <= keep_region_nums:
            component_id = int(max_index[i][0])
            mask_bool = np.where(lab == component_id, mask.astype(bool), mask_bool)
            count += 1
    out = np.where(mask_bool == True, mask, np.zeros_like(mask))
    return out.astype(np.uint8)


def continues_region_extract_tumor_author(mask: np.ndarray) -> np.ndarray:
    regions = np.where(mask >= 1, np.ones_like(mask), np.zeros_like(mask))
    lab = connected_components(regions)
    n = int(lab.max())
    out = mask.astype(np.uint8).copy()
    for i in range(1, n + 1):
        if np.sum(lab == i) <= 50 and n > 1:
            out = np.where(lab == i, np.zeros_like(out), out)
    return out.astype(np.uint8)


def smooth_fill_prediction(pred_dhw: np.ndarray, iterations=1) -> np.ndarray:
    closed = np.zeros_like(pred_dhw, dtype=np.uint8)
    structure = generate_binary_structure(rank=2, connectivity=2)
    for z in range(pred_dhw.shape[0]):
        closed[z] = binary_closing(pred_dhw[z].astype(bool), structure=structure, iterations=iterations).astype(np.uint8)
    filled = np.zeros_like(closed, dtype=np.uint8)
    for z in range(closed.shape[0]):
        filled[z] = binary_fill_holes(closed[z].astype(bool)).astype(np.uint8)
    return filled.astype(np.uint8)


# ==========================================================
# HẬU XỬ LÝ (ĐÃ NÂNG CẤP ĐỒNG BỘ 2 PHÂN HỆ THẬN VÀ LÁCH 2 TRỤC)
# ==========================================================

def postprocess_prediction(pred_raw: np.ndarray, task_id: int) -> np.ndarray:
    organ = pred_raw[0].copy()
    tumor = pred_raw[1].copy()

    if task_id == 0:  # Liver (Nhu mô gan và u gan)
        # 1. Chặt đứt xơ mỏng dính bám trong 3D
        organ = clean_organ_noise_3d(organ, keep_num=1, min_size=1000)
        organ = open_2d(organ, iterations=1)
        # 2. Dọn dẹp lát cắt 2D cục bộ trước để làm sạch sơ bộ
        organ = keep_largest_2d_component_per_slice(organ, min_area=300)
        # 3. Lọc liên thông lát cắt 2D sau cùng để triệt tiêu vĩnh viễn đảo thừa lơ lửng đã bị cô lập
        organ = filter_organ_by_2d_slice_continuity(organ, keep_num=1)
        organ = fill_slice_gaps_3d(organ, max_gap_slices=1)
        organ = close_fill_2d(organ, closing_iterations=2)
        
        tumor = tumor * organ  # U gan chỉ nằm trong gan
        tumor = clean_tumor_noise_3d(tumor, min_size=150)
        return np.stack([organ, tumor], axis=0).astype(np.uint8)
        
    elif task_id == 1:  # Kidney (Thận trái và phải đối xứng)
        # 1. Bẻ gãy liên kết mỏng dính vào mô cơ quan khác trong 3D (giữ 2 quả thận sạch nhất)
        organ_pp = clean_organ_noise_3d(organ, keep_num=2, min_size=800)
        # 2. ĐÃ SỬA ĐỒNG BỘ: Chạy bộ lọc 2D Axial continuity với keep_num=2 để giữ trọn vẹn cả hai quả thận
        organ_pp = filter_organ_by_2d_slice_continuity(organ_pp, keep_num=2)
        organ_pp = fill_slice_gaps_3d(organ_pp, max_gap_slices=1)
        organ_pp = smooth_fill_prediction(organ_pp, iterations=1)
        
        tumor_pp = tumor * organ_pp  # U thận chỉ nằm trong thận
        tumor_pp = clean_tumor_noise_3d(tumor_pp, min_size=150)
        return np.stack([organ_pp, tumor_pp], axis=0).astype(np.uint8)
        
    elif task_id == 2:  # Hepatic Vessel (Mạch máu gan)
        pred_label = np.zeros_like(organ, dtype=np.uint8)
        pred_label[organ == 1] = 1
        pred_label[tumor == 1] = 2
        pred_organ = (pred_label == 1).astype(np.uint8)
        pred_tumor = (pred_label == 2).astype(np.uint8)
        pred_tumor = clean_tumor_noise_3d(pred_tumor, min_size=100)
        # Chỉ giữ u mạch máu lân cận mạch máu (bán kính <= 12 voxel)
        pred_tumor = filter_tumor_by_vessel_distance(pred_organ, pred_tumor, max_dist_voxels=12.0)
        return np.stack([pred_organ, pred_tumor], axis=0).astype(np.uint8)
        
    elif task_id == 3:  # Pancreas (Tụy)
        pred_label = np.zeros_like(organ, dtype=np.uint8)
        pred_label[organ == 1] = 1
        pred_label[tumor == 1] = 2
        pred_organ = (pred_label >= 1).astype(np.uint8)
        pred_tumor = (pred_label == 2).astype(np.uint8)
        pred_organ = continues_region_extract_organ_author(pred_organ, keep_region_nums=1)
        pred_tumor = np.where(pred_organ == True, pred_tumor, np.zeros_like(pred_tumor))
        pred_tumor = clean_tumor_noise_3d(pred_tumor, min_size=100)
        return np.stack([pred_organ, pred_tumor], axis=0).astype(np.uint8)
        
    elif task_id == 4:  # Colon
        pred_label = np.zeros_like(organ, dtype=np.uint8)
        pred_label[organ == 1] = 1
        pred_label[tumor == 1] = 2
        pred_tumor = (pred_label == 2).astype(np.uint8)
        pred_tumor = clean_tumor_noise_3d(pred_tumor, min_size=100)
        return np.stack([np.zeros_like(pred_tumor), pred_tumor], axis=0).astype(np.uint8)
        
    elif task_id == 5:  # Lung
        pred_label = np.zeros_like(organ, dtype=np.uint8)
        pred_label[organ == 1] = 1
        pred_label[tumor == 1] = 2
        pred_tumor = (pred_label == 2).astype(np.uint8)
        pred_tumor = clean_tumor_noise_3d(pred_tumor, min_size=100)
        return np.stack([np.zeros_like(pred_tumor), pred_tumor], axis=0).astype(np.uint8)
        
    elif task_id == 6:  # Spleen (Lách)
        # 1. KHÔI PHỤC ĐỊNH VỊ 2 TRỤC ĐIỂM NEO NẰM Ở GÓC TRÊN CỦA ẢNH ĐỂ KHỬ SẠCH NHẦM LẪN CƠ QUAN
        organ_pp, _ = pp_nearest_anchor_component_2d(organ, h_ratio=0.35, w_ratio=0.75, min_area=50, max_area_ratio=0.08, max_dist_ratio=0.35)
        # 2. Làm mượt màng và bịt đứt gãy lát cắt giải phẫu
        organ_pp = fill_slice_gaps_3d(organ_pp, max_gap_slices=1)
        organ_pp = smooth_fill_prediction(organ_pp, iterations=1)
        # 3. Chạy lọc liên tục lát cắt 2D sau cùng
        organ_pp = filter_organ_by_2d_slice_continuity(organ_pp, keep_num=1)
        return np.stack([organ_pp, np.zeros_like(organ_pp)], axis=0).astype(np.uint8)

    return pred_raw.astype(np.uint8)


def threshold_probs(probs: np.ndarray, task_id: int, threshold: Optional[float] = None) -> np.ndarray:
    if threshold is None:
        organ_th, tumor_th = TASK_THRESHOLDS[task_id]
    else:
        organ_th = tumor_th = float(threshold)
    out = np.zeros_like(probs, dtype=np.uint8)
    out[0] = probs[0] >= organ_th
    out[1] = probs[1] >= tumor_th
    return out


# ==========================================================
# CÁC HÀM BỔ TRỢ CHO QUÁ TRÌNH SUY LUẬN TRƯỢT (SLIDING WINDOW)
# ==========================================================

def pad_to_min_cdhw(
    image_cdhw: np.ndarray, patch_size: Tuple[int, int, int]
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    c, d, h, w = image_cdhw.shape
    pd, ph, pw = patch_size
    pad_d = max(0, pd - d)
    pad_h = max(0, ph - h)
    pad_w = max(0, pw - w)
    
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        image_cdhw = np.pad(
            image_cdhw,
            ((0, 0), (0, pad_d), (0, pad_h), (0, pad_w)),
            mode="constant",
            constant_values=0
        )
    return image_cdhw, (pad_d, pad_h, pad_w)


def crop_back_cdhw(
    probs: np.ndarray, original_shape: Tuple[int, int, int], pad_before: Tuple[int, int, int]
) -> np.ndarray:
    d, h, w = original_shape
    return probs[:, :d, :h, :w]


def steps_for(length: int, patch_len: int, stride: int) -> List[int]:
    if length <= patch_len:
        return [0]
    steps = list(range(0, length - patch_len, stride))
    steps.append(length - patch_len)
    return sorted(list(set(steps)))


def gaussian_importance(patch_size: Tuple[int, int, int], sigma_scale: float = 1.0 / 8.0) -> np.ndarray:
    tmp = np.zeros(patch_size, dtype=np.float32)
    center_coords = [i // 2 for i in patch_size]
    sigmas = [i * sigma_scale for i in patch_size]
    tmp[tuple(center_coords)] = 1.0
    
    gaussian_importance_map = gaussian_filter(tmp, sigmas, 0, mode='constant', cval=0.0)
    gaussian_importance_map = gaussian_importance_map / np.max(gaussian_importance_map)
    
    non_zeros = gaussian_importance_map[gaussian_importance_map != 0]
    min_val = np.min(non_zeros) if non_zeros.size > 0 else 1e-4
    gaussian_importance_map[gaussian_importance_map == 0] = min_val
    
    return gaussian_importance_map.astype(np.float32)


@torch.no_grad()
def predict_sliding(
    model: torch.nn.Module,
    image_cdhw: np.ndarray,
    task_id: int,
    device: torch.device,
    patch_size: Tuple[int, int, int] = (64, 192, 192),
    overlap: float = 0.5,
    batch_size: int = 1,
    progress_cb: Optional[ProgressCallback] = None,
) -> np.ndarray:
    original_shape = tuple(int(v) for v in image_cdhw.shape[1:])
    image_cdhw, pad_before = pad_to_min_cdhw(image_cdhw, patch_size)
    _, d, h, w = image_cdhw.shape
    pd, ph, pw = patch_size
    sd = max(1, int(math.ceil(pd * (1.0 - overlap))))
    sh = max(1, int(math.ceil(ph * (1.0 - overlap))))
    sw = max(1, int(math.ceil(pw * (1.0 - overlap))))
    zs, ys, xs = steps_for(d, pd, sd), steps_for(h, ph, sh), steps_for(w, pw, sw)
    importance = gaussian_importance(patch_size)
    prob_sum = np.zeros((2, d, h, w), dtype=np.float32)
    count = np.zeros((1, d, h, w), dtype=np.float32)
    coords = [(z0, y0, x0) for z0 in zs for y0 in ys for x0 in xs]
    total = max(1, len(coords))
    done = 0

    use_amp = device.type == "cuda"
    batch_size = max(1, int(batch_size))
    for start in range(0, len(coords), batch_size):
        batch_coords = coords[start:start + batch_size]
        patches = [
            image_cdhw[:, z0:z0 + pd, y0:y0 + ph, x0:x0 + pw]
            for z0, y0, x0 in batch_coords
        ]
        tensor = torch.from_numpy(np.stack(patches, axis=0)).float().to(device)
        task_tensor = torch.full((len(batch_coords),), int(task_id), dtype=torch.long, device=device)
        with torch.autocast(device_type=device.type, enabled=use_amp, dtype=torch.float16):
            logits = model(tensor, task_tensor)
            probs_batch = torch.sigmoid(logits).detach().float().cpu().numpy()
        for probs, (z0, y0, x0) in zip(probs_batch, batch_coords):
            prob_sum[:, z0:z0 + pd, y0:y0 + ph, x0:x0 + pw] += probs * importance[None]
            count[:, z0:z0 + pd, y0:y0 + ph, x0:x0 + pw] += importance[None]
        done += len(batch_coords)
        emit(progress_cb, 20 + int(60 * done / total), f"Suy luận patch {done}/{total}")

    probs = prob_sum / np.maximum(count, 1e-6)
    if pad_before != (0, 0, 0):
        probs = crop_back_cdhw(probs, original_shape, pad_before)
    return probs.astype(np.float32)


def dice_score(pred: np.ndarray, target: np.ndarray) -> Optional[float]:
    p = pred.astype(bool)
    t = target.astype(bool)
    denom = int(p.sum()) + int(t.sum())
    if denom == 0:
        return None
    return float(2.0 * np.logical_and(p, t).sum() / denom)


def compute_dice(pred_cdhw: np.ndarray, label_hwd: Optional[np.ndarray], task_id: int) -> Dict[str, Optional[float]]:
    info = TASKS[task_id]
    if label_hwd is None:
        return {"organ": None, "tumor": None}
    gt_hwd = label_to_two_channels(label_hwd, task_id)
    gt_cdhw = gt_hwd.transpose((0, 3, 1, 2))
    return {
        "organ": dice_score(pred_cdhw[0], gt_cdhw[0]) if info["organ"] is not None else None,
        "tumor": dice_score(pred_cdhw[1], gt_cdhw[1]) if info["tumor"] is not None else None,
    }


def mesh_from_mask(mask_dhw: np.ndarray, spacing_xyz: Tuple[float, float, float]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    from skimage.measure import marching_cubes

    if not np.any(mask_dhw):
        return None, None
    spacing_zyx = (float(spacing_xyz[2]), float(spacing_xyz[1]), float(spacing_xyz[0]))
    padded = np.pad(mask_dhw.astype(np.float32), 1, mode="constant")
    
    # SIGMA ĐẶT CHUẨN 1.25 ĐỂ TẠO RA BỀ MẶT 3D MỊN MÀNG CHUYÊN NGHIỆP, KHÔNG RĂNG CƯA
    volume = gaussian_filter(padded, sigma=1.25)
    level = 0.35 if float(volume.max()) > 0.35 else 0.5
    verts_zyx, faces, _, _ = marching_cubes(volume, level=level, spacing=spacing_zyx, allow_degenerate=False)
    verts_zyx -= np.asarray(spacing_zyx, dtype=np.float32)
    verts_xyz = np.stack([verts_zyx[:, 2], verts_zyx[:, 1], verts_zyx[:, 0]], axis=1)
    return verts_xyz.astype(np.float32), faces.astype(np.int32)


def add_mesh(fig, go, mask_dhw: np.ndarray, spacing_xyz: Tuple[float, float, float], color: str, name: str) -> None:
    vertices, faces = mesh_from_mask(mask_dhw, spacing_xyz)
    if vertices is None or faces is None:
        return
    fig.add_trace(
        go.Mesh3d(
            x=vertices[:, 0],
            y=vertices[:, 1],
            z=vertices[:, 2],
            i=faces[:, 0],
            j=faces[:, 1],
            k=faces[:, 2],
            color=color,
            name=name,
            showlegend=True,
            opacity=0.88,
            flatshading=False,
            lighting={"ambient": 0.45, "diffuse": 0.75, "specular": 0.18, "roughness": 0.72},
        )
    )


def build_plotly_figure(
    case: DodnetCase,
    pred_cdhw: np.ndarray,
    spacing_xyz: Tuple[float, float, float],
    dice: Dict[str, Optional[float]],
    show_organ: bool = True,
    show_tumor: bool = True,
):
    import plotly.graph_objects as go

    fig = go.Figure()
    info = TASKS[case.task_id]
    colors = TASK_COLORS[case.task_id]
    
    if show_organ and info["organ"] is not None and colors["organ"] is not None:
        add_mesh(fig, go, pred_cdhw[0], spacing_xyz, colors["organ"], f"Organ: {info['organ']}")
    if show_tumor and info["tumor"] is not None and colors["tumor"] is not None:
        add_mesh(fig, go, pred_cdhw[1], spacing_xyz, colors["tumor"], f"Tumor: {info['tumor']}")
        
    fig.update_layout(
        title=f"DoDNet prediction - {case.display_name}",
        scene={
            "aspectmode": "data",
            "xaxis": {"visible": False},
            "yaxis": {"visible": False},
            "zaxis": {"visible": False},
            "dragmode": "orbit",
        },
        showlegend=True,
        legend=dict(
            x=1.05, y=1, traceorder="normal",
            font=dict(family="Arial", size=12),
            bgcolor="rgba(255, 255, 255, 0.5)",
            bordercolor="Black", borderwidth=1
        ),
        margin={"l": 0, "r": 0, "t": 42, "b": 0},
        paper_bgcolor="#f7f8fa",
        font={"family": "Arial", "size": 13},
    )
    return fig


def write_html(
    case: DodnetCase,
    pred_cdhw: np.ndarray,
    spacing_xyz: Tuple[float, float, float],
    dice: Dict[str, Optional[float]],
    output_dir: Path,
    show_organ: bool = True,
    show_tumor: bool = True,
) -> Path:
    fig = build_plotly_figure(
        case,
        pred_cdhw,
        spacing_xyz,
        dice,
        show_organ=show_organ,
        show_tumor=show_tumor,
    )
    metrics = ", ".join(f"{k}: {'-' if v is None else f'{v:.4f}'}" for k, v in dice.items())
    html = fig.to_html(include_plotlyjs=True, full_html=True, config={"scrollZoom": True, "responsive": True})
    html = html.replace("</body>", f"<div style='padding:8px 12px;font-family:Arial'>Dice {metrics}</div></body>")
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / f"{safe_name(case.display_name)}_pred_3d.html"
    out.write_text(html, encoding="utf-8")
    return out


def run_case(
    case: DodnetCase,
    checkpoint: Path,
    output_dir: Path,
    device_name: str = "cuda",
    patch_size: Optional[Tuple[int, int, int]] = None,
    threshold: Optional[float] = None,
    use_postprocessing: bool = True,
    show_organ: bool = True,
    show_tumor: bool = True,
    patch_batch_size: int = 1,
    progress_cb: Optional[ProgressCallback] = None,
) -> InferenceResult:
    device = torch.device("cuda" if device_name == "cuda" and torch.cuda.is_available() else "cpu")
    gpu_count = torch.cuda.device_count() if device.type == "cuda" else 0
    emit(progress_cb, 3, f"Đang đọc ảnh: {case.image_path}")
    image_nii = nib.load(str(case.image_path))
    
    # 1. TIỀN XỬ LÝ CHUẨN HÓA HƯỚNG ẢNH (RAS)
    if nib.aff2axcodes(image_nii.affine) != ("R", "A", "S"):
        image_nii = nib.as_closest_canonical(image_nii)
        print("Đã tự động chuyển đổi ảnh sang hướng chuẩn RAS.")

    image_hwd_raw = np.asanyarray(image_nii.dataobj).astype(np.float32)
    label_hwd = None
    if case.label_path is not None and case.label_path.is_file():
        label_nii = nib.load(str(case.label_path))
        if nib.aff2axcodes(label_nii.affine) != ("R", "A", "S"):
            label_nii = nib.as_closest_canonical(label_nii)
        label_hwd = np.asanyarray(label_nii.dataobj).astype(np.int16)

    # 2. TIỀN XỬ LÝ CHUẨN HÓA SPACING THÍCH ỨNG (THẬN: 1.5x0.8x0.8 | KHÁC: 0.8x0.8x1.5)
    current_spacing = image_nii.header.get_zooms()[:3]
    if case.task_id == 1:
        target_spacing = (1.5, 0.8, 0.8) # Thiết lập cấu hình khoảng cách riêng biệt cho thận
    else:
        target_spacing = (0.8, 0.8, 1.5) # Gan, tụy, lách và các cấu trúc khác

    if not np.allclose(current_spacing, target_spacing, rtol=1e-2):
        print(f"Đang tự động nội suy Spacing từ {current_spacing} sang {target_spacing}...")
        image_hwd_raw = resample_volume(image_hwd_raw, current_spacing, target_spacing, order=1)
        if label_hwd is not None:
            label_hwd = resample_volume(label_hwd, current_spacing, target_spacing, order=0)
        spacing_xyz = target_spacing
    else:
        spacing_xyz = current_spacing

    spacing_xyz = tuple(float(v) for v in spacing_xyz)
    image_cdhw = truncate_hu(image_hwd_raw)[None].transpose((0, 3, 1, 2)).astype(np.float32)

    emit(progress_cb, 8, f"Đang tải model trên {device.type}; GPUs={gpu_count}; patch_batch_size={patch_batch_size}")
    model = load_model(checkpoint, device=device, use_data_parallel=True)
    if patch_size is None:
        patch_size = TASK_PATCH_SIZE[case.task_id]
    pred_probs = predict_sliding(
        model, image_cdhw, case.task_id, device=device,
        patch_size=patch_size, batch_size=patch_batch_size, progress_cb=progress_cb,
    )
    pred_raw = threshold_probs(pred_probs, case.task_id, threshold=threshold)
    pred_pp = postprocess_prediction(pred_raw, case.task_id) if use_postprocessing else pred_raw
    pred_cdhw = pred_pp if use_postprocessing else pred_raw
    dice_raw = compute_dice(pred_raw, label_hwd, case.task_id)
    dice_pp = compute_dice(pred_pp, label_hwd, case.task_id)
    dice = dice_pp if use_postprocessing else dice_raw
    emit(progress_cb, 84, "Đang lưu NIfTI và tạo HTML 3D")

    case_dir = output_dir / safe_name(case.display_name)
    case_dir.mkdir(parents=True, exist_ok=True)
    pred_header = image_nii.header.copy()
    pred_header.set_data_dtype(np.uint8)

    # LƯU ẢNH CT ĐÃ TIỀN XỬ LÝ ĐỂ CO-REGISTRATION TRÊN SLICE VIEWER GRADIO TRÁNH LỆCH SHAPE
    preprocessed_img_path = case_dir / "preprocessed_image.nii.gz"
    resampled_affine = image_nii.affine.copy()
    for col in range(3):
        resampled_affine[:3, col] *= (target_spacing[col] / current_spacing[col])
    nib.save(nib.Nifti1Image(image_hwd_raw, affine=resampled_affine), str(preprocessed_img_path))

    def save_prediction(mask_cdhw: np.ndarray, name: str) -> Path:
        pred_dhw = two_channels_to_label(mask_cdhw, case.task_id)
        pred_hwd = pred_dhw.transpose((1, 2, 0)).astype(np.uint8)
        path = case_dir / name
        nib.save(nib.Nifti1Image(pred_hwd, affine=resampled_affine, header=pred_header), str(path))
        return path

    raw_pred_path = save_prediction(pred_raw, "prediction_raw.nii.gz")
    pp_pred_path = save_prediction(pred_pp, "prediction_pp.nii.gz")
    pred_path = pp_pred_path if use_postprocessing else raw_pred_path
    html_path = write_html(case, pred_cdhw, spacing_xyz, dice, case_dir, show_organ=show_organ, show_tumor=show_tumor)
    metrics_path = case_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "case": asdict(case),
                "dice": dice,
                "dice_raw": dice_raw,
                "dice_pp": dice_pp,
                "use_postprocessing": bool(use_postprocessing),
                "show_organ": bool(show_organ),
                "show_tumor": bool(show_tumor),
                "spacing_xyz": spacing_xyz,
                "image_path": str(preprocessed_img_path), # Trả về đường dẫn ảnh CT đã resample đồng nhất
                "prediction": str(pred_path),
                "prediction_raw": str(raw_pred_path),
                "prediction_pp": str(pp_pred_path),
            },
            ensure_ascii=False,
            indent=2,
            default=lambda o: float(o) if isinstance(o, (np.float32, np.float64)) else str(o),
        ),
        encoding="utf-8",
    )
    emit(progress_cb, 100, "Hoàn tất")
    return InferenceResult(case, pred_path, case.label_path, html_path, metrics_path, dice)


def run_custom_case(
    image_path: Path,
    selected_tasks: List[str],
    checkpoint: Path,
    output_dir: Path,
    device_name: str = "cuda",
    patch_batch_size: int = 1,
    use_postprocessing: bool = True,
    progress_cb: Optional[ProgressCallback] = None,
) -> CustomInferenceResult:
    TASK_MAP = {
        "liver": 0, "kidney": 1, "hepaticvessel": 2, "pancreas": 3,
        "colon": 4, "lung": 5, "spleen": 6
    }

    device = torch.device("cuda" if device_name == "cuda" and torch.cuda.is_available() else "cpu")
    
    emit(progress_cb, 5, f"Đang nạp ảnh đầu vào: {image_path.name}")
    image_nii = nib.load(str(image_path))

    # 1. TIỀN XỬ LÝ CHUẨN HÓA HƯỚNG ẢNH TỰ DO (RAS)
    if nib.aff2axcodes(image_nii.affine) != ("R", "A", "S"):
        image_nii = nib.as_closest_canonical(image_nii)
        print("Đã tự động chuyển đổi ảnh tự do sang hướng RAS.")

    image_hwd = np.asanyarray(image_nii.dataobj).astype(np.float32)

    # 2. TIỀN XỬ LÝ CHUẨN HÓA SPACING THÍCH ỨNG (THẬN: 1.5x0.8x0.8 | KHÁC: 0.8x0.8x1.5)
    current_spacing = image_nii.header.get_zooms()[:3]
    if "kidney" in selected_tasks:
        target_spacing = (1.5, 0.8, 0.8) # Thận
    else:
        target_spacing = (0.8, 0.8, 1.5) # Cơ quan khác

    if not np.allclose(current_spacing, target_spacing, rtol=1e-2):
        print(f"Đang tự động nội suy Spacing ảnh CT tự do từ {current_spacing} sang {target_spacing}...")
        image_hwd = resample_volume(image_hwd, current_spacing, target_spacing, order=1)
        spacing_xyz = target_spacing
    else:
        spacing_xyz = current_spacing

    spacing_xyz = tuple(float(v) for v in spacing_xyz)
    image_cdhw = truncate_hu(image_hwd)[None].transpose((0, 3, 1, 2)).astype(np.float32)
    shape_dhw = image_cdhw.shape[1:]
    merged_label_dhw = np.zeros(shape_dhw, dtype=np.uint8)
    
    emit(progress_cb, 10, "Đang khởi tạo mô hình DoDNet...")
    model = load_model(checkpoint, device=device, use_data_parallel=True)
    
    total_tasks = len(selected_tasks)
    task_predictions: Dict[str, np.ndarray] = {}
    
    for idx, task_name in enumerate(selected_tasks):
        task_id = TASK_MAP[task_name]
        task_info = TASKS[task_id]
        
        pct_start = 10 + int(80 * (idx / total_tasks))
        pct_end = 10 + int(80 * ((idx + 1) / total_tasks))
        
        def sub_progress(val: int, msg: str):
            sub_val = pct_start + int((pct_end - pct_start) * (val / 100.0))
            emit(progress_cb, sub_val, f"[{task_info['name']}] {msg}")
            
        patch_size = TASK_PATCH_SIZE[task_id]
        
        pred_probs = predict_sliding(
            model, image_cdhw, task_id, device=device,
            patch_size=patch_size, batch_size=patch_batch_size,
            progress_cb=sub_progress
        )
        
        pred_raw = threshold_probs(pred_probs, task_id, threshold=None)
        pred_res = postprocess_prediction(pred_raw, task_id) if use_postprocessing else pred_raw
        task_predictions[task_name] = pred_res

    # === QUY LUẬT GIẢI PHẪU 1 & 2: RÀNG BUỘC KHÔNG GIAN BẢN GỐC CỦA TÁC GIẢ ===
    if use_postprocessing:
        if "liver" in task_predictions and "hepaticvessel" in task_predictions:
            liver_organ = task_predictions["liver"][0] > 0
            struct = generate_binary_structure(3, 1)
            dilated_liver = binary_dilation(liver_organ, structure=struct, iterations=5)
            
            task_predictions["hepaticvessel"][0] = task_predictions["hepaticvessel"][0] * dilated_liver
            task_predictions["hepaticvessel"][1] = task_predictions["hepaticvessel"][1] * dilated_liver

    # Tạo tệp tin nhãn gộp sạch
    for task_name, pred_res in task_predictions.items():
        task_id = TASK_MAP[task_name]
        if task_id == 6:  
            merged_label_dhw[pred_res[0] > 0] = 1
        elif task_id in (4, 5):  
            merged_label_dhw[pred_res[1] > 0] = 2
        else:  
            merged_label_dhw[pred_res[0] > 0] = 1
            merged_label_dhw[pred_res[1] > 0] = 2

    emit(progress_cb, 90, "Đang đóng gói và lưu tệp kết quả phân vùng...")
    
    merged_cdhw = np.zeros((2,) + shape_dhw, dtype=np.uint8)
    merged_cdhw[0] = merged_label_dhw == 1
    merged_cdhw[1] = merged_label_dhw == 2
    
    case_dir = output_dir / f"free_inference_{image_path.stem}"
    case_dir.mkdir(parents=True, exist_ok=True)
    
    # LƯU ẢNH CT ĐÃ TIỀN XỬ LÝ (RESAMPLED) ĐỂ GRADIO SLIDER LOAD MƯỢT MÀ KHÔNG LỆCH SHAPE
    preprocessed_img_path = case_dir / "preprocessed_image.nii.gz"
    resampled_affine = image_nii.affine.copy()
    for col in range(3):
        resampled_affine[:3, col] *= (target_spacing[col] / current_spacing[col])
    nib.save(nib.Nifti1Image(image_hwd, affine=resampled_affine), str(preprocessed_img_path))

    pred_hwd = merged_label_dhw.transpose((1, 2, 0)).astype(np.uint8)
    pred_header = image_nii.header.copy()
    pred_header.set_data_dtype(np.uint8)
    pred_path = case_dir / "merged_prediction.nii.gz"
    nib.save(nib.Nifti1Image(pred_hwd, affine=resampled_affine, header=pred_header), str(pred_path))
    
    import plotly.graph_objects as go
    fig = go.Figure()
    
    for task_name in selected_tasks:
        task_id = TASK_MAP[task_name]
        colors = TASK_COLORS[task_id]
        pred_cdhw = task_predictions[task_name]
        
        if colors["organ"] is not None and pred_cdhw[0].sum() > 0:
            add_mesh(fig, go, pred_cdhw[0], spacing_xyz, colors["organ"], f"{task_name.capitalize()} Organ")
        if colors["tumor"] is not None and pred_cdhw[1].sum() > 0:
            add_mesh(fig, go, pred_cdhw[1], spacing_xyz, colors["tumor"], f"{task_name.capitalize()} Tumor")
        
    fig.update_layout(
        title=f"DoDNet Multi-Task Prediction - {', '.join(selected_tasks)}",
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
    
    html_path = case_dir / "merged_prediction_3d.html"
    fig.write_html(str(html_path), include_plotlyjs=True, full_html=True, config={"scrollZoom": True, "responsive": True})
    
    metrics_path = case_dir / "metrics_custom.json"
    metrics_path.write_text(
        json.dumps({
            "image_path": str(preprocessed_img_path), # Cung cấp ảnh CT resampled đồng nhất cho UI Slider
            "selected_tasks": selected_tasks,
            "spacing_xyz": spacing_xyz,
            "prediction_nifti": str(pred_path),
            "html_3d": str(html_path)
        }, indent=2, default=lambda o: float(o) if isinstance(o, (np.float32, np.float64)) else str(o)), 
        encoding="utf-8"
    )
    
    emit(progress_cb, 100, "Hoàn tất xử lý!")
    return CustomInferenceResult(preprocessed_img_path, pred_path, html_path, metrics_path, merged_cdhw, spacing_xyz, task_predictions)


def parse_patch_size(text: str) -> Tuple[int, int, int]:
    values = tuple(int(v.strip()) for v in text.split(","))
    if len(values) != 3:
        raise argparse.ArgumentTypeError("--patch-size cần dạng D,H,W")
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DoDNet DynConv inference on one case.")
    parser.add_argument("--data-root", type=Path, default=Path(r"D:\0123456_spacing_same_test"))
    parser.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "weight" / "MOTS_DynConv_weight_tumor_focus_continue_e60_e52.pth")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--case-index", type=int, default=0)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--patch-size", type=parse_patch_size, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--no-postprocessing", action="store_true")
    parser.add_argument("--hide-organ", action="store_true")
    parser.add_argument("--hide-tumor", action="store_true")
    parser.add_argument("--patch-batch-size", type=int, default=2)
    args = parser.parse_args()

    cases = list_cases(args.data_root)
    if not cases:
        raise SystemExit(f"Không tìm thấy ca nào trong {args.data_root}")
    if args.case_index < 0 or args.case_index >= len(cases):
        raise SystemExit(f"--case-index phải nằm trong 0..{len(cases) - 1}")

    result = run_case(
        cases[args.case_index],
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        device_name=args.device,
        patch_size=args.patch_size,
        threshold=args.threshold,
        use_postprocessing=not args.no_postprocessing,
        show_organ=not args.hide_organ,
        show_tumor=not args.hide_tumor,
        patch_batch_size=args.patch_batch_size,
        progress_cb=lambda value, message: print(f"[{value:03d}%] {message}", flush=True),
    )
    print("Prediction:", result.pred_path)
    print("HTML:", result.html_path)
    print("Metrics:", result.metrics_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())