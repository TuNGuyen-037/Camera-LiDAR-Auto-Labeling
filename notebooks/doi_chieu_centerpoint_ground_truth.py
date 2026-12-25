# -*- coding: utf-8 -*-
"""
ĐỐI CHIẾU CENTERPOINT VỚI GROUND TRUTH TRÊN nuScenes-mini
--------------------------------------------------------
Chạy trên Kaggle sau khi:
1) Add Input: aadimator/nuscenes-mini
2) Upload/giải nén centerpoint_sam2_results.zip vào /kaggle/working
3) Sửa PREDICTION_JSON nếu file nằm ở vị trí khác.

Script KHÔNG chạy lại CenterPoint/SAM2. Nó đọc boxes_3d_lidar.json,
tái tạo Ground Truth 3D từ sample_annotation.json và so sánh theo frame.

Đầu ra: thư mục /kaggle/working/gt_comparison/
- summary_by_class.csv
- summary_overall.csv
- matched_objects.csv
- false_positives.csv
- false_negatives.csv
- per_frame.csv
"""

from pathlib import Path
from collections import defaultdict
import json
import math
import zipfile
import numpy as np
import pandas as pd

# =========================
# 1. CẤU HÌNH
# =========================
DATA_PATH = Path("/kaggle/input/datasets/aadimator/nuscenes-mini")
RESULT_ZIP = Path("/kaggle/working/centerpoint_sam2_results.zip")
PREDICTION_JSON = Path("/kaggle/working/centerpoint_sam2/export/boxes_3d_lidar.json")
OUTPUT_DIR = Path("/kaggle/working/gt_comparison")

# Có thể thay bằng tên scene khác nếu file dự đoán của bạn thuộc scene khác.
EXPECTED_SCENE = "scene-0103"

# Điều kiện ghép đối tượng chính: cùng class và 3D IoU >= ngưỡng.
IOU3D_THRESHOLDS = (0.25, 0.50)
# Ngưỡng tâm BEV để có thể so sánh gần với cách đánh giá cũ của notebook.
CENTER_DISTANCE_THRESHOLD_M = 2.0

# Giữ giống notebook gốc: chỉ lấy GT có LiDAR hoặc radar points,
# và lọc theo khoảng cách từ xe chủ.
CLASS_RANGE = {
    "car": 50, "truck": 50, "bus": 50, "trailer": 50,
    "construction_vehicle": 50, "pedestrian": 40,
    "motorcycle": 40, "bicycle": 40, "traffic_cone": 30, "barrier": 30
}

CLASS_MAP = {
    "vehicle.car": "car",
    "vehicle.truck": "truck",
    "vehicle.construction": "construction_vehicle",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.trailer": "trailer",
    "vehicle.motorcycle": "motorcycle",
    "vehicle.bicycle": "bicycle",
    "movable_object.barrier": "barrier",
    "movable_object.trafficcone": "traffic_cone",
}

CLASSES = [
    "car", "truck", "construction_vehicle", "bus", "trailer",
    "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# 2. TÌM DATASET VÀ KẾT QUẢ
# =========================
def find_table_dir(data_path: Path) -> Path:
    candidates = list(data_path.rglob("sample_annotation.json"))
    candidates = [p.parent for p in candidates if (p.parent / "sample.json").exists()]
    if not candidates:
        raise FileNotFoundError(
            f"Không tìm thấy sample_annotation.json trong {data_path}. "
            "Hãy kiểm tra Add Input của Kaggle."
        )
    # Ưu tiên đúng thư mục v1.0-mini
    for p in candidates:
        if p.name == "v1.0-mini":
            return p
    return candidates[0]


def locate_prediction_json():
    if PREDICTION_JSON.exists():
        return PREDICTION_JSON

    # Tìm trong thư mục working nếu đã giải nén ZIP
    matches = list(Path("/kaggle/working").rglob("boxes_3d_lidar.json"))
    if matches:
        return matches[0]

    if RESULT_ZIP.exists():
        extract_dir = Path("/kaggle/working/centerpoint_sam2")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(RESULT_ZIP, "r") as zf:
            zf.extractall(extract_dir)
        matches = list(extract_dir.rglob("boxes_3d_lidar.json"))
        if matches:
            return matches[0]

    raise FileNotFoundError(
        "Không tìm thấy boxes_3d_lidar.json. Hãy upload ZIP kết quả "
        "centerpoint_sam2_results.zip vào /kaggle/working."
    )


TABLE_DIR = find_table_dir(DATA_PATH)
PREDICTION_JSON = locate_prediction_json()
print("Thư mục metadata:", TABLE_DIR)
print("File dự đoán:", PREDICTION_JSON)


# =========================
# 3. ĐỌC CÁC BẢNG NUSCENES
# =========================
def load_table(name):
    path = TABLE_DIR / f"{name}.json"
    with open(path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    return {r["token"]: r for r in rows}


scenes = load_table("scene")
samples = load_table("sample")
sample_data = load_table("sample_data")
ego_pose = load_table("ego_pose")
calib = load_table("calibrated_sensor")
sensor = load_table("sensor")
annotations = load_table("sample_annotation")
instances = load_table("instance")
categories = load_table("category")


def quat_to_R(q):
    """Quaternion nuScenes [w, x, y, z] -> ma trận quay 3x3."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]
    ], dtype=np.float64)


def pose_T(rec):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_to_R(rec["rotation"])
    T[:3, 3] = np.asarray(rec["translation"], dtype=np.float64)
    return T


def transform(T, points):
    points = np.asarray(points, dtype=np.float64)
    return points @ T[:3, :3].T + T[:3, 3]


def sensor_to_global(sd):
    return (
        pose_T(ego_pose[sd["ego_pose_token"]])
        @ pose_T(calib[sd["calibrated_sensor_token"]])
    )


def annotation_class(annotation):
    cat_name = categories[
        instances[annotation["instance_token"]]["category_token"]
    ]["name"]

    if cat_name.startswith("human.pedestrian."):
        subtype = cat_name.split(".")[-1]
        if subtype in ("adult", "child", "construction_worker", "police_officer"):
            return "pedestrian"
        return None

    return CLASS_MAP.get(cat_name)


# Keyframe LiDAR record theo sample token
key_lidar = {}
for sd in sample_data.values():
    if not sd["is_key_frame"]:
        continue
    cs = calib[sd["calibrated_sensor_token"]]
    channel = sensor[cs["sensor_token"]]["channel"]
    if channel == "LIDAR_TOP":
        key_lidar[sd["sample_token"]] = sd

annotations_by_sample = defaultdict(list)
for ann in annotations.values():
    annotations_by_sample[ann["sample_token"]].append(ann)


# =========================
# 4. ĐỌC DỰ ĐOÁN VÀ CHỌN FRAME
# =========================
with open(PREDICTION_JSON, "r", encoding="utf-8") as f:
    predictions_raw = json.load(f)

if not isinstance(predictions_raw, dict) or not predictions_raw:
    raise ValueError("boxes_3d_lidar.json không có dữ liệu dạng {sample_token: detections}.")

frame_tokens = list(predictions_raw.keys())

missing = [t for t in frame_tokens if t not in samples]
if missing:
    raise ValueError(
        f"Có {len(missing)} token trong file dự đoán không tồn tại trong sample.json. "
        "Có thể ZIP không thuộc bộ dataset đang chọn."
    )

scene_tokens = {samples[t]["scene_token"] for t in frame_tokens}
scene_names = {scenes[s]["name"] for s in scene_tokens}

if len(scene_names) != 1:
    print("CẢNH BÁO: file dự đoán chứa nhiều scene:", sorted(scene_names))
elif EXPECTED_SCENE and EXPECTED_SCENE not in scene_names:
    print(f"CẢNH BÁO: cấu hình EXPECTED_SCENE={EXPECTED_SCENE}, "
          f"nhưng dữ liệu thuộc {sorted(scene_names)}")

print(f"Số frame dự đoán: {len(frame_tokens)}")
print("Scene:", ", ".join(sorted(scene_names)))


# =========================
# 5. TÁI TẠO GROUND TRUTH 3D
# =========================
def load_ground_truth(sample_token):
    """Tạo box [x,y,z,l,w,h,yaw] trong hệ tọa độ LiDAR keyframe."""
    lidar_sd = key_lidar.get(sample_token)
    if lidar_sd is None:
        raise KeyError(f"Không tìm thấy keyframe LIDAR_TOP cho {sample_token}")

    global_to_lidar = np.linalg.inv(sensor_to_global(lidar_sd))
    lidar_calib_T = pose_T(calib[lidar_sd["calibrated_sensor_token"]])

    output = []
    for ann in annotations_by_sample[sample_token]:
        label = annotation_class(ann)
        if label is None:
            continue

        # Giống notebook gốc: loại annotation không có điểm LiDAR/radar.
        if ann.get("num_lidar_pts", 0) + ann.get("num_radar_pts", 0) == 0:
            continue

        center_global = np.asarray(ann["translation"], dtype=np.float64)[None, :]
        center_lidar = transform(global_to_lidar, center_global)[0]

        R_global_box = quat_to_R(ann["rotation"])
        R_lidar_box = global_to_lidar[:3, :3] @ R_global_box

        # nuScenes size=[width, length, height], model dùng [length,width,height]
        width, length, height = ann["size"]
        yaw = math.atan2(R_lidar_box[1, 0], R_lidar_box[0, 0])

        box = np.array([
            center_lidar[0], center_lidar[1], center_lidar[2],
            length, width, height, yaw
        ], dtype=np.float64)

        # Lọc khoảng cách theo hệ ego, như notebook ban đầu.
        center_ego = transform(lidar_calib_T, center_lidar[None, :])[0]
        if np.linalg.norm(center_ego[:2]) > CLASS_RANGE[label]:
            continue

        output.append({"label": label, "box": box})

    return output


ground_truth = {token: load_ground_truth(token) for token in frame_tokens}


# =========================
# 6. HÌNH HỌC BOX: BEV IoU VÀ 3D IoU
# =========================
def box_bev_corners(box):
    """4 góc đáy theo thứ tự quanh đa giác."""
    x, y, _, length, width, _, yaw = map(float, box[:7])
    local = np.array([
        [-length/2, -width/2],
        [ length/2, -width/2],
        [ length/2,  width/2],
        [-length/2,  width/2]
    ], dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ R.T + np.array([x, y])


def polygon_area(poly):
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def line_intersection(p1, p2, a, b):
    """Giao điểm đường thẳng p1-p2 với đường thẳng a-b."""
    d1 = p2 - p1
    d2 = b - a
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-12:
        return p2
    t = ((a[0] - p1[0]) * d2[1] - (a[1] - p1[1]) * d2[0]) / den
    return p1 + t * d1


def polygon_clip(subject, clipper):
    """Sutherland-Hodgman clipping cho hai đa giác lồi."""
    output = [p.copy() for p in subject]
    clipper = np.asarray(clipper, dtype=np.float64)

    # Đưa clipper về chiều ngược kim đồng hồ
    if polygon_signed_area(clipper) < 0:
        clipper = clipper[::-1]

    for i in range(len(clipper)):
        if not output:
            break
        a = clipper[i]
        b = clipper[(i + 1) % len(clipper)]
        input_list = output
        output = []

        def inside(p):
            return ((b[0] - a[0]) * (p[1] - a[1])
                    - (b[1] - a[1]) * (p[0] - a[0])) >= -1e-9

        prev = input_list[-1]
        prev_inside = inside(prev)
        for curr in input_list:
            curr_inside = inside(curr)
            if curr_inside:
                if not prev_inside:
                    output.append(line_intersection(prev, curr, a, b))
                output.append(curr)
            elif prev_inside:
                output.append(line_intersection(prev, curr, a, b))
            prev, prev_inside = curr, curr_inside

    return np.asarray(output, dtype=np.float64) if output else np.empty((0, 2))


def polygon_signed_area(poly):
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def iou_bev(box_a, box_b):
    ca, cb = box_bev_corners(box_a), box_bev_corners(box_b)
    area_a, area_b = polygon_area(ca), polygon_area(cb)
    inter_poly = polygon_clip(ca, cb)
    inter = polygon_area(inter_poly)
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-12 else 0.0


def iou_3d(box_a, box_b):
    bev_intersection = iou_bev(box_a, box_b)
    # Tính diện tích giao thực từ IoU BEV và hai diện tích đáy
    area_a = float(box_a[3] * box_a[4])
    area_b = float(box_b[3] * box_b[4])
    bev_union = area_a + area_b - bev_intersection * (area_a + area_b) / (1 + bev_intersection)
    # Công thức trên có thể nhạy số; tính lại giao từ IoU:
    inter_area = (bev_intersection * (area_a + area_b)) / (1 + bev_intersection) if bev_intersection > 0 else 0.0

    za0, za1 = box_a[2] - box_a[5]/2, box_a[2] + box_a[5]/2
    zb0, zb1 = box_b[2] - box_b[5]/2, box_b[2] + box_b[5]/2
    inter_h = max(0.0, min(za1, zb1) - max(za0, zb0))
    inter_vol = inter_area * inter_h
    vol_a = max(0.0, area_a * float(box_a[5]))
    vol_b = max(0.0, area_b * float(box_b[5]))
    union = vol_a + vol_b - inter_vol
    return float(inter_vol / union) if union > 1e-12 else 0.0


def angle_error(a, b):
    """Sai số góc đối xứng 2pi, trả về radian."""
    d = float(a - b)
    return abs((d + math.pi) % (2 * math.pi) - math.pi)


# =========================
# 7. MATCHING 1-1 TRONG TỪNG FRAME
# =========================
def normalize_predictions(items):
    out = []
    for d in items:
        label = d.get("label")
        box = np.asarray(d.get("box", []), dtype=np.float64)
        if label not in CLASSES or box.size < 7:
            continue
        out.append({
            "label": label,
            "box": box[:7],
            "score": float(d.get("score", 0.0))
        })
    return out


predictions = {
    token: normalize_predictions(predictions_raw[token])
    for token in frame_tokens
}


def greedy_match_frame(preds, gts, iou_threshold=0.5):
    """
    Ghép theo IoU 3D, cùng class, một prediction chỉ ghép tối đa một GT.
    Ưu tiên prediction có confidence cao.
    """
    pred_order = sorted(range(len(preds)), key=lambda i: -preds[i]["score"])
    used_gt = set()
    matches = []
    unmatched_pred = []

    for pi in pred_order:
        p = preds[pi]
        best_gi, best_iou = None, -1.0

        for gi, g in enumerate(gts):
            if gi in used_gt or g["label"] != p["label"]:
                continue
            value = iou_3d(p["box"], g["box"])
            if value > best_iou:
                best_iou, best_gi = value, gi

        if best_gi is not None and best_iou >= iou_threshold:
            used_gt.add(best_gi)
            matches.append((pi, best_gi, best_iou))
        else:
            unmatched_pred.append(pi)

    unmatched_gt = [gi for gi in range(len(gts)) if gi not in used_gt]
    return matches, unmatched_pred, unmatched_gt


# =========================
# 8. TÍNH CHỈ SỐ VÀ LƯU CHI TIẾT
# =========================
matched_rows = []
fp_rows = []
fn_rows = []
frame_rows = []

for frame_idx, token in enumerate(frame_tokens):
    preds = predictions[token]
    gts = ground_truth[token]

    matches50, fp50, fn50 = greedy_match_frame(preds, gts, 0.50)
    matches25, fp25, fn25 = greedy_match_frame(preds, gts, 0.25)

    # Thống kê theo IoU 0.50
    frame_rows.append({
        "frame_index": frame_idx,
        "sample_token": token,
        "scene": scenes[samples[token]["scene_token"]]["name"],
        "num_gt": len(gts),
        "num_predictions": len(preds),
        "TP_IoU50": len(matches50),
        "FP_IoU50": len(fp50),
        "FN_IoU50": len(fn50),
        "precision_IoU50": len(matches50) / max(len(preds), 1),
        "recall_IoU50": len(matches50) / max(len(gts), 1),
        "F1_IoU50": (
            2 * len(matches50) / max(len(preds) + len(gts), 1)
        ),
        "TP_IoU25": len(matches25),
        "FP_IoU25": len(fp25),
        "FN_IoU25": len(fn25),
    })

    for pi, gi, iou in matches50:
        p, g = preds[pi], gts[gi]
        pb, gb = p["box"], g["box"]
        center_xy = float(np.linalg.norm(pb[:2] - gb[:2]))
        center_xyz = float(np.linalg.norm(pb[:3] - gb[:3]))
        dim_abs = np.abs(pb[3:6] - gb[3:6])

        matched_rows.append({
            "frame_index": frame_idx,
            "sample_token": token,
            "label": p["label"],
            "score": p["score"],
            "IoU_3D": iou,
            "IoU_BEV": iou_bev(pb, gb),
            "center_error_xy_m": center_xy,
            "center_error_xyz_m": center_xyz,
            "error_length_m": float(dim_abs[0]),
            "error_width_m": float(dim_abs[1]),
            "error_height_m": float(dim_abs[2]),
            "yaw_error_deg": math.degrees(angle_error(pb[6], gb[6])),
            "pred_x": pb[0], "pred_y": pb[1], "pred_z": pb[2],
            "gt_x": gb[0], "gt_y": gb[1], "gt_z": gb[2],
            "pred_length": pb[3], "pred_width": pb[4], "pred_height": pb[5],
            "gt_length": gb[3], "gt_width": gb[4], "gt_height": gb[5],
        })

    # FP/FN chi tiết theo ngưỡng IoU 0.50
    for pi in fp50:
        p = preds[pi]
        fp_rows.append({
            "frame_index": frame_idx,
            "sample_token": token,
            "label": p["label"],
            "score": p["score"],
            "pred_x": p["box"][0],
            "pred_y": p["box"][1],
            "pred_z": p["box"][2],
            "reason": "Không có GT cùng lớp đạt IoU_3D >= 0.50"
        })

    for gi in fn50:
        g = gts[gi]
        fn_rows.append({
            "frame_index": frame_idx,
            "sample_token": token,
            "label": g["label"],
            "gt_x": g["box"][0],
            "gt_y": g["box"][1],
            "gt_z": g["box"][2],
            "reason": "GT không được ghép với prediction đạt IoU_3D >= 0.50"
        })


matched_df = pd.DataFrame(matched_rows)
fp_df = pd.DataFrame(fp_rows)
fn_df = pd.DataFrame(fn_rows)
frame_df = pd.DataFrame(frame_rows)


# =========================
# 9. TỔNG HỢP THEO LỚP
# =========================
summary_rows = []

for label in CLASSES:
    n_gt = sum(
        1 for token in frame_tokens for g in ground_truth[token]
        if g["label"] == label
    )
    n_pred = sum(
        1 for token in frame_tokens for p in predictions[token]
        if p["label"] == label
    )

    m = matched_df[matched_df["label"] == label] if len(matched_df) else pd.DataFrame()
    fp = fp_df[fp_df["label"] == label] if len(fp_df) else pd.DataFrame()
    fn = fn_df[fn_df["label"] == label] if len(fn_df) else pd.DataFrame()

    tp = len(m)
    fp_count = len(fp)
    fn_count = len(fn)
    precision = tp / max(tp + fp_count, 1)
    recall = tp / max(tp + fn_count, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    summary_rows.append({
        "class": label,
        "GT": n_gt,
        "Predictions": n_pred,
        "TP_IoU50": tp,
        "FP_IoU50": fp_count,
        "FN_IoU50": fn_count,
        "Precision_IoU50": precision,
        "Recall_IoU50": recall,
        "F1_IoU50": f1,
        "mean_IoU3D_matched": float(m["IoU_3D"].mean()) if tp else np.nan,
        "mean_IoUBEV_matched": float(m["IoU_BEV"].mean()) if tp else np.nan,
        "mean_center_error_xy_m": float(m["center_error_xy_m"].mean()) if tp else np.nan,
        "mean_center_error_xyz_m": float(m["center_error_xyz_m"].mean()) if tp else np.nan,
        "mean_length_error_m": float(m["error_length_m"].mean()) if tp else np.nan,
        "mean_width_error_m": float(m["error_width_m"].mean()) if tp else np.nan,
        "mean_height_error_m": float(m["error_height_m"].mean()) if tp else np.nan,
        "mean_yaw_error_deg": float(m["yaw_error_deg"].mean()) if tp else np.nan,
    })

summary_df = pd.DataFrame(summary_rows)

# Micro tổng thể: cộng TP/FP/FN rồi mới tính P/R/F1
total_tp = int(summary_df["TP_IoU50"].sum())
total_fp = int(summary_df["FP_IoU50"].sum())
total_fn = int(summary_df["FN_IoU50"].sum())
overall_precision = total_tp / max(total_tp + total_fp, 1)
overall_recall = total_tp / max(total_tp + total_fn, 1)
overall_f1 = (
    2 * overall_precision * overall_recall /
    max(overall_precision + overall_recall, 1e-12)
)

overall_df = pd.DataFrame([{
    "frames": len(frame_tokens),
    "GT_total": int(summary_df["GT"].sum()),
    "Predictions_total": int(summary_df["Predictions"].sum()),
    "TP_IoU50": total_tp,
    "FP_IoU50": total_fp,
    "FN_IoU50": total_fn,
    "Precision_IoU50": overall_precision,
    "Recall_IoU50": overall_recall,
    "F1_IoU50": overall_f1,
    "mean_IoU3D_matched": float(matched_df["IoU_3D"].mean()) if len(matched_df) else np.nan,
    "mean_center_error_xy_m": float(matched_df["center_error_xy_m"].mean()) if len(matched_df) else np.nan,
    "mean_center_error_xyz_m": float(matched_df["center_error_xyz_m"].mean()) if len(matched_df) else np.nan,
    "mean_yaw_error_deg": float(matched_df["yaw_error_deg"].mean()) if len(matched_df) else np.nan,
}])


# =========================
# 10. THÊM BẢNG NGƯỠNG IoU 0.25 VÀ DISTANCE 2M
# =========================
# Bổ sung chỉ số IoU 0.25 theo lớp bằng tổng số TP/FP/FN ở từng frame.
rows_iou25 = []
for label in CLASSES:
    tp25 = fp25 = fn25 = 0
    for token in frame_tokens:
        p = [x for x in predictions[token] if x["label"] == label]
        g = [x for x in ground_truth[token] if x["label"] == label]
        mm, ff, nn = greedy_match_frame(p, g, 0.25)
        tp25 += len(mm)
        fp25 += len(ff)
        fn25 += len(nn)
    p25 = tp25 / max(tp25 + fp25, 1)
    r25 = tp25 / max(tp25 + fn25, 1)
    rows_iou25.append({
        "class": label,
        "TP_IoU25": tp25,
        "FP_IoU25": fp25,
        "FN_IoU25": fn25,
        "Precision_IoU25": p25,
        "Recall_IoU25": r25,
        "F1_IoU25": 2*p25*r25/max(p25+r25, 1e-12)
    })
iou25_df = pd.DataFrame(rows_iou25)
summary_df = summary_df.merge(iou25_df, on="class", how="left")

# Chỉ số kiểu notebook cũ: center distance < 2m, cùng class, greedy score.
dist_rows = []
for label in CLASSES:
    tp = fp = fn = 0
    for token in frame_tokens:
        p = sorted(
            [x for x in predictions[token] if x["label"] == label],
            key=lambda x: -x["score"]
        )
        g = [x for x in ground_truth[token] if x["label"] == label]
        used = set()
        for pred in p:
            candidates = [
                (float(np.linalg.norm(pred["box"][:2] - gt["box"][:2])), gi)
                for gi, gt in enumerate(g) if gi not in used
            ]
            if candidates:
                distance, gi = min(candidates)
                if distance < CENTER_DISTANCE_THRESHOLD_M:
                    used.add(gi)
                    tp += 1
                else:
                    fp += 1
            else:
                fp += 1
        fn += len(g) - len(used)

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    dist_rows.append({
        "class": label,
        "TP_center2m": tp,
        "FP_center2m": fp,
        "FN_center2m": fn,
        "Precision_center2m": precision,
        "Recall_center2m": recall,
        "F1_center2m": 2*precision*recall/max(precision+recall, 1e-12)
    })

summary_df = summary_df.merge(pd.DataFrame(dist_rows), on="class", how="left")


# =========================
# 11. XUẤT FILE
# =========================
summary_df.to_csv(OUTPUT_DIR / "summary_by_class.csv", index=False, encoding="utf-8-sig")
overall_df.to_csv(OUTPUT_DIR / "summary_overall.csv", index=False, encoding="utf-8-sig")
matched_df.to_csv(OUTPUT_DIR / "matched_objects.csv", index=False, encoding="utf-8-sig")
fp_df.to_csv(OUTPUT_DIR / "false_positives.csv", index=False, encoding="utf-8-sig")
fn_df.to_csv(OUTPUT_DIR / "false_negatives.csv", index=False, encoding="utf-8-sig")
frame_df.to_csv(OUTPUT_DIR / "per_frame.csv", index=False, encoding="utf-8-sig")

print("\n========== TỔNG QUAN ==========")
print(overall_df.round(4).to_string(index=False))
print("\n========== THEO TỪNG LỚP ==========")
display_cols = [
    "class", "GT", "Predictions", "TP_IoU50", "FP_IoU50", "FN_IoU50",
    "Precision_IoU50", "Recall_IoU50", "F1_IoU50",
    "mean_IoU3D_matched", "mean_center_error_xy_m", "mean_yaw_error_deg"
]
print(summary_df[display_cols].round(4).to_string(index=False))

print("\nĐã lưu các file tại:", OUTPUT_DIR)
print("- summary_by_class.csv: tổng hợp chất lượng theo lớp")
print("- summary_overall.csv: kết quả tổng thể")
print("- matched_objects.csv: từng cặp prediction-GT khớp nhau")
print("- false_positives.csv: dự đoán thừa/sai")
print("- false_negatives.csv: Ground Truth bị bỏ sót")
print("- per_frame.csv: chất lượng theo từng frame")

print(
    "\nLƯU Ý: nuScenes-mini trong pipeline này có GT hộp 3D, "
    "không có mask instance 2D để tính Mask IoU thật cho SAM2. "
    "Các kết quả ở đây đánh giá detection/3D boxes; không kết luận "
    "độ chính xác pixel-level của mask."
)
