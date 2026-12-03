from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


GRID_NAMES = {
    "top_left",
    "top_center",
    "top_right",
    "middle_left",
    "middle_center",
    "middle_right",
    "bottom_left",
    "bottom_center",
    "bottom_right",
}


def natural_key(text: str):
    parts = re.split(r"(\d+)", text)
    return [int(part) if part.isdigit() else part.lower() for part in parts]


def safe_filename(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in str(name).strip())
    cleaned = "_".join(part for part in cleaned.split("_") if part)
    return cleaned or "category"


def image_id_from_record(record: Dict) -> str:
    image_name = record.get("image_name")
    if not image_name:
        image_name = os.path.basename(str(record.get("image", "")))
    return os.path.splitext(str(image_name))[0]


def infer_dataset_category(record: Dict, fallback_path: Optional[Path] = None) -> str:
    image_path = str(record.get("image", ""))
    parts = [part for part in re.split(r"[\\/]+", image_path) if part]

    for marker in ("mvtec-loco-ad-448", "mvtec-loco-ad", "MVTec_LOCO_AD"):
        if marker in parts:
            idx = parts.index(marker)
            if idx + 1 < len(parts):
                return parts[idx + 1]

    for marker in ("train", "test"):
        if marker in parts:
            idx = parts.index(marker)
            if idx > 0:
                return parts[idx - 1]

    if fallback_path is not None:
        parts = fallback_path.parts
        for idx, part in enumerate(parts):
            if part in {"train", "test"} and idx > 0:
                return parts[idx - 1]
        return fallback_path.stem
    return "unknown"


def infer_split_name(record: Dict, fallback_path: Optional[Path] = None) -> str:
    image_path = str(record.get("image", ""))
    parts = [part for part in re.split(r"[\\/]+", image_path) if part]

    for marker in ("train", "test"):
        if marker in parts:
            idx = parts.index(marker)
            if idx + 1 < len(parts):
                return parts[idx + 1]

    if fallback_path is not None:
        path_parts = fallback_path.parts
        for idx, part in enumerate(path_parts):
            if part in {"train", "test"} and idx + 1 < len(path_parts):
                return path_parts[idx + 1]
    return "unknown"


def ground_truth_label_from_split(split_name: str) -> int:
    return 1 if str(split_name).lower() == "good" else 0


def expected_ids(start_id: str, shot: int) -> List[str]:
    if not start_id.isdigit():
        raise ValueError("--start-id must be numeric when --shot is used")
    start = int(start_id)
    width = len(start_id)
    return [f"{start + i:0{width}d}" for i in range(shot)]


def load_jsonl(path: Path) -> List[Dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} is not valid JSONL: {exc}") from exc
    return rows


def select_reference_records(
    records: Sequence[Dict],
    shot: Optional[int],
    start_id: Optional[str],
) -> Tuple[List[Dict], List[str]]:
    sorted_records = sorted(records, key=lambda item: natural_key(image_id_from_record(item)))

    if shot is None:
        return list(sorted_records), []

    if shot <= 0:
        raise ValueError("--shot must be greater than 0")

    if start_id is None:
        return list(sorted_records[:shot]), []

    wanted_ids = expected_ids(start_id, shot)
    by_id = {image_id_from_record(record): record for record in sorted_records}
    selected = [by_id[image_id] for image_id in wanted_ids if image_id in by_id]
    missing_ids = [image_id for image_id in wanted_ids if image_id not in by_id]
    return selected, missing_ids


def normalize_grid_position(value) -> Optional[str]:
    if value is None:
        return None
    value = str(value)
    return value if value in GRID_NAMES else value


def object_count(obj: Dict) -> int:
    if "count" in obj and obj["count"] is not None:
        return int(obj["count"])
    if isinstance(obj.get("instances"), list):
        return len(obj["instances"])
    if isinstance(obj.get("grid_positions"), list):
        return len(obj["grid_positions"])
    return 0


def object_positions(obj: Dict) -> List[str]:
    positions = []
    if isinstance(obj.get("instances"), list):
        for instance in obj["instances"]:
            pos = normalize_grid_position(instance.get("grid_position"))
            if pos is not None:
                positions.append(pos)
    if positions:
        return positions

    raw_positions = obj.get("grid_positions")
    if isinstance(raw_positions, list):
        for pos in raw_positions:
            pos = normalize_grid_position(pos)
            if pos is not None:
                positions.append(pos)
    return positions


def object_area_percent(obj: Dict, image_area: float) -> float:
    if obj.get("area_percent") is not None:
        return float(obj["area_percent"])
    if obj.get("total_mask_area") is not None and image_area > 0:
        return float(obj["total_mask_area"]) / image_area * 100.0
    if isinstance(obj.get("instances"), list):
        return sum(float(instance.get("area_percent") or 0.0) for instance in obj["instances"])
    return 0.0


def object_centers(obj: Dict) -> List[List[float]]:
    centers = []
    if isinstance(obj.get("instances"), list):
        for instance in obj["instances"]:
            center = instance.get("center")
            if (
                isinstance(center, list)
                and len(center) >= 2
                and center[0] is not None
                and center[1] is not None
            ):
                centers.append([float(center[0]), float(center[1])])
    return centers


def instance_bbox(instance: Dict) -> Optional[List[float]]:
    for key in ("bbox", "box", "bounding_box"):
        box = instance.get(key)
        if (
            isinstance(box, list)
            and len(box) >= 4
            and all(value is not None for value in box[:4])
        ):
            return [float(box[0]), float(box[1]), float(box[2]), float(box[3])]

    keys = ("x_min", "y_min", "x_max", "y_max")
    if all(key in instance and instance[key] is not None for key in keys):
        return [float(instance[key]) for key in keys]
    return None


def object_bounds(obj: Dict) -> List[List[float]]:
    bounds = []
    if isinstance(obj.get("instances"), list):
        for instance in obj["instances"]:
            box = instance_bbox(instance)
            if box is not None:
                bounds.append(box)
                continue

            center = instance.get("center")
            if (
                isinstance(center, list)
                and len(center) >= 2
                and center[0] is not None
                and center[1] is not None
            ):
                x = float(center[0])
                y = float(center[1])
                bounds.append([x, y, x, y])
    return bounds


def grid_position_from_center(center_x: float, center_y: float, width: int, height: int) -> str:
    col_names = ["left", "center", "right"]
    row_names = ["top", "middle", "bottom"]
    col = min(int(center_x / max(width / 3.0, 1e-6)), 2)
    row = min(int(center_y / max(height / 3.0, 1e-6)), 2)
    return f"{row_names[row]}_{col_names[col]}"


def sample_signature(record: Dict) -> Dict[str, Dict]:
    signature = {}
    width = int(record.get("width") or 448)
    height = int(record.get("height") or 448)
    image_area = float(width * height)

    for obj in record.get("objects", []) or []:
        category = obj.get("category")
        if not category:
            continue
        category = str(category)
        current = signature.setdefault(
            category, {"count": 0, "positions": [], "bounds": [], "area_percent": 0.0}
        )
        current["count"] += object_count(obj)
        current["positions"].extend(object_positions(obj))
        current["bounds"].extend(object_bounds(obj))
        current["area_percent"] += object_area_percent(obj, image_area)

    for info in signature.values():
        info["position_set"] = sorted(set(info["positions"]))
        info["position_multiset"] = dict(sorted(Counter(info["positions"]).items()))
        if info["bounds"]:
            x_min = min(box[0] for box in info["bounds"])
            y_min = min(box[1] for box in info["bounds"])
            x_max = max(box[2] for box in info["bounds"])
            y_max = max(box[3] for box in info["bounds"])
            center_x = (x_min + x_max) / 2.0
            center_y = (y_min + y_max) / 2.0
            info["aggregate_bbox"] = [
                round(x_min, 3),
                round(y_min, 3),
                round(x_max, 3),
                round(y_max, 3),
            ]
            info["aggregate_center"] = [round(center_x, 3), round(center_y, 3)]
            info["aggregate_grid_position"] = grid_position_from_center(center_x, center_y, width, height)
        elif info["positions"]:
            position_counts = Counter(info["positions"])
            info["aggregate_bbox"] = None
            info["aggregate_center"] = None
            info["aggregate_grid_position"] = sorted(
                position_counts.items(), key=lambda item: (-item[1], item[0])
            )[0][0]
        else:
            info["aggregate_bbox"] = None
            info["aggregate_center"] = None
            info["aggregate_grid_position"] = None
    return signature


def discover_jsonls(result_root: Path, split: str) -> List[Path]:
    return sorted(
        result_root.glob(f"*/{split}/*/text/summary.jsonl"),
        key=lambda path: natural_key(str(path)),
    )


def iter_train_jsonls(args) -> Iterable[Path]:
    if args.train_jsonl:
        for path in args.train_jsonl:
            yield Path(path)
        return
    yield from discover_jsonls(Path(args.result_root), "train")


def iter_test_jsonls(args) -> Iterable[Path]:
    if args.test_jsonl:
        for path in args.test_jsonl:
            yield Path(path)
        return
    yield from discover_jsonls(Path(args.result_root), "test")


def load_records_by_dataset_from_iter(paths: Iterable[Path]) -> Dict[str, List[Dict]]:
    records_by_dataset = {}
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"summary jsonl not found: {path}")
        for record in load_jsonl(path):
            record = dict(record)
            record["_summary_jsonl_path"] = str(path)
            dataset_category = infer_dataset_category(record, path)
            records_by_dataset.setdefault(dataset_category, []).append(record)
    return records_by_dataset


def load_test_records_by_group(paths: Iterable[Path]) -> Dict[Tuple[str, str], List[Dict]]:
    records_by_group = {}
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"summary jsonl not found: {path}")
        for record in load_jsonl(path):
            record = dict(record)
            record["_summary_jsonl_path"] = str(path)
            dataset_category = infer_dataset_category(record, path)
            split_name = infer_split_name(record, path)
            records_by_group.setdefault((dataset_category, split_name), []).append(record)
    return records_by_group


def iter_stats_jsonls(args) -> Iterable[Path]:
    if args.stats_jsonl:
        for path in args.stats_jsonl:
            yield Path(path)
        return
    stats_dir = Path(args.stats_dir)
    yield from sorted(stats_dir.glob("*.jsonl"), key=lambda path: natural_key(path.name))


def load_reference_stats(args) -> Dict[str, Dict[str, Dict]]:
    stats = {}
    for path in iter_stats_jsonls(args):
        if not path.exists():
            raise FileNotFoundError(f"stats jsonl not found: {path}")
        for row in load_jsonl(path):
            dataset_category = str(row.get("dataset_category") or path.stem)
            object_category = row.get("object_category")
            if not object_category:
                continue
            stats.setdefault(dataset_category, {})[str(object_category)] = {
                "count_important": bool(row.get("count_important")),
                "rare_count_values": [int(value) for value in row.get("rare_count_values", [])],
                "rare_count_sample_ids": list(row.get("rare_count_sample_ids", [])),
                "area_percent_min": row.get("area_percent_min"),
                "area_percent_max": row.get("area_percent_max"),
            }
    return stats


def filter_rare_count_references(
    records: Sequence[Dict],
    reference_stats: Dict[str, Dict],
) -> Tuple[List[Dict], List[Dict]]:
    kept_records = []
    filtered_records = []

    for record in records:
        signature = sample_signature(record)
        sample_id = image_id_from_record(record)
        reasons = []

        for category, category_stats in reference_stats.items():
            if not category_stats.get("count_important", True):
                continue
            rare_count_values = set(int(value) for value in category_stats.get("rare_count_values", []))
            if not rare_count_values:
                continue
            count = int(signature.get(category, {"count": 0})["count"])
            if count in rare_count_values:
                reasons.append(
                    {
                        "object_category": category,
                        "count": count,
                        "rare_count_values": sorted(rare_count_values),
                    }
                )

        if reasons:
            filtered_records.append(
                {
                    "image": record.get("image"),
                    "image_name": str(record.get("image_name") or os.path.basename(str(record.get("image", "")))),
                    "sample_id": sample_id,
                    "reasons": reasons,
                }
            )
        else:
            kept_records.append(record)

    return kept_records, filtered_records


def compare_positions(train_info: Dict, test_info: Dict, position_mode: str) -> bool:
    if position_mode == "aggregate":
        return train_info["aggregate_grid_position"] == test_info["aggregate_grid_position"]
    if position_mode == "multiset":
        return train_info["position_multiset"] == test_info["position_multiset"]
    return train_info["position_set"] == test_info["position_set"]


def compare_sample(
    train_record: Dict,
    test_record: Dict,
    reference_stats: Dict[str, Dict],
    position_mode: str,
    use_area_check: bool = False,
    area_check_mode: str = "stats-range",
    area_range_scale_percent: float = 0.0,
    match_mode: str = "full",
) -> Tuple[bool, List[Dict], int]:
    train_sig = sample_signature(train_record)
    test_sig = sample_signature(test_record)
    train_categories = set(train_sig)
    test_categories = set(test_sig)
    reasons = []

    missing_categories = sorted(train_categories - test_categories)
    extra_categories = sorted(test_categories - train_categories)
    if missing_categories:
        reasons.append({"type": "missing_object_category", "categories": missing_categories})
    if extra_categories:
        reasons.append({"type": "extra_object_category", "categories": extra_categories})

    if match_mode == "category-only":
        mismatch_score = sum(len(reason.get("categories", [])) for reason in reasons)
        return len(reasons) == 0, reasons, mismatch_score

    if match_mode == "category-count":
        for category in sorted(train_categories & test_categories):
            train_info = train_sig[category]
            test_info = test_sig[category]
            if train_info["count"] != test_info["count"]:
                reasons.append(
                    {
                        "type": "count_mismatch",
                        "object_category": category,
                        "train_count": train_info["count"],
                        "test_count": test_info["count"],
                    }
                )
        mismatch_score = 0
        for reason in reasons:
            if "categories" in reason:
                mismatch_score += len(reason["categories"])
            else:
                mismatch_score += 1
        return len(reasons) == 0, reasons, mismatch_score

    for category in sorted(train_categories & test_categories):
        train_info = train_sig[category]
        test_info = test_sig[category]
        category_stats = reference_stats.get(category, {})
        count_is_important = category_stats.get("count_important", True)

        if count_is_important and train_info["count"] != test_info["count"]:
            reasons.append(
                {
                    "type": "count_mismatch",
                    "object_category": category,
                    "train_count": train_info["count"],
                    "test_count": test_info["count"],
                }
            )

        if use_area_check and area_check_mode == "per-reference":
            scale = max(float(area_range_scale_percent), 0.0) / 100.0
            train_area = float(train_info["area_percent"])
            test_area = float(test_info["area_percent"])
            lower = max(train_area * (1.0 - scale), 0.0)
            upper = train_area * (1.0 + scale)
            if test_area < lower or test_area > upper:
                reasons.append(
                    {
                        "type": "area_percent_reference_mismatch",
                        "object_category": category,
                        "train_area_percent": round(train_area, 6),
                        "test_area_percent": round(test_area, 6),
                        "scaled_area_percent_min": round(lower, 6),
                        "scaled_area_percent_max": round(upper, 6),
                        "area_range_scale_percent": area_range_scale_percent,
                    }
                )

        if use_area_check and area_check_mode == "stats-range":
            area_min = category_stats.get("area_percent_min")
            area_max = category_stats.get("area_percent_max")
            if area_min is None or area_max is None:
                reasons.append(
                    {
                        "type": "missing_area_reference",
                        "object_category": category,
                    }
                )
            else:
                scale = max(float(area_range_scale_percent), 0.0) / 100.0
                lower = max(float(area_min) * (1.0 - scale), 0.0)
                upper = float(area_max) * (1.0 + scale)
                test_area = float(test_info["area_percent"])
                if test_area < lower or test_area > upper:
                    reasons.append(
                        {
                            "type": "area_percent_out_of_range",
                            "object_category": category,
                            "test_area_percent": round(test_area, 6),
                            "reference_area_percent_min": round(float(area_min), 6),
                            "reference_area_percent_max": round(float(area_max), 6),
                            "scaled_area_percent_min": round(lower, 6),
                            "scaled_area_percent_max": round(upper, 6),
                        }
                    )

        if not compare_positions(train_info, test_info, position_mode):
            reasons.append(
                {
                    "type": "grid_position_mismatch",
                    "object_category": category,
                    "train_position": train_info["aggregate_grid_position"]
                    if position_mode == "aggregate"
                    else train_info["position_set"]
                    if position_mode == "set"
                    else train_info["position_multiset"],
                    "test_position": test_info["aggregate_grid_position"]
                    if position_mode == "aggregate"
                    else test_info["position_set"]
                    if position_mode == "set"
                    else test_info["position_multiset"],
                    "train_center": train_info["aggregate_center"],
                    "test_center": test_info["aggregate_center"],
                    "train_bbox": train_info["aggregate_bbox"],
                    "test_bbox": test_info["aggregate_bbox"],
                }
            )

    mismatch_score = 0
    for reason in reasons:
        if "categories" in reason:
            mismatch_score += len(reason["categories"])
        else:
            mismatch_score += 1
    return len(reasons) == 0, reasons, mismatch_score


def anomaly_object_categories_from_reasons(reasons: Sequence[Dict]) -> List[str]:
    categories = set()
    for reason in reasons or []:
        object_category = reason.get("object_category")
        if object_category:
            categories.add(str(object_category))
        for category in reason.get("categories", []) or []:
            categories.add(str(category))
    return sorted(categories, key=natural_key)


def make_result_row(
    test_record: Dict,
    image_name: str,
    dataset_category: str,
    split_name: str,
    label: int,
    true_label: int,
    matched_train_image,
    matched_train_image_name,
    checked_reference_count: int,
    filtered_reference_count: int,
    anomaly_reasons: Sequence[Dict],
    closest_train_image=None,
    closest_train_image_name=None,
    reference_records: Optional[Sequence[Dict]] = None,
    model_runtime_ms: float = 0.0,
) -> Dict:
    row = {
        "image": test_record.get("image"),
        "image_name": image_name,
        "dataset_category": dataset_category,
        "split": split_name,
        "is_normal": bool(label),
        "label": label,
        "true_label": true_label,
        "correct": label == true_label,
        "matched_train_image": matched_train_image,
        "matched_train_image_name": matched_train_image_name,
        "checked_reference_count": checked_reference_count,
        "filtered_reference_count": filtered_reference_count,
        "anomaly_reasons": list(anomaly_reasons or []),
        "anomaly_object_categories": anomaly_object_categories_from_reasons(anomaly_reasons),
        "model_runtime_ms": round(float(model_runtime_ms), 6),
        "_test_record": test_record,
        "_source_summary_jsonl": test_record.get("_summary_jsonl_path"),
        "_reference_records": list(reference_records or []),
    }
    if closest_train_image is not None or closest_train_image_name is not None:
        row["closest_train_image"] = closest_train_image
        row["closest_train_image_name"] = closest_train_image_name
    return row


def evaluate_tests(args) -> List[Dict]:
    train_by_dataset = load_records_by_dataset_from_iter(iter_train_jsonls(args))
    test_by_group = load_test_records_by_group(iter_test_jsonls(args))
    stats_by_dataset = load_reference_stats(args)

    if not train_by_dataset:
        raise FileNotFoundError("No train summary jsonl found.")
    if not test_by_group:
        raise FileNotFoundError("No test summary jsonl found.")
    if args.match_mode == "full" and not stats_by_dataset:
        raise FileNotFoundError("No count-importance stats jsonl found.")

    results = []
    for dataset_category, split_name in sorted(test_by_group, key=lambda item: (natural_key(item[0]), natural_key(item[1]))):
        test_records = test_by_group[(dataset_category, split_name)]
        train_records = train_by_dataset.get(dataset_category, [])
        selected_train_records, missing_reference_ids = select_reference_records(
            train_records,
            shot=args.shot,
            start_id=args.start_id,
        )
        reference_stats = stats_by_dataset.get(dataset_category)
        valid_train_records = selected_train_records
        filtered_train_references = []
        if reference_stats is not None and args.match_mode == "full":
            valid_train_records, filtered_train_references = filter_rare_count_references(
                selected_train_records,
                reference_stats,
            )

        for test_record in test_records:
            image_name = str(test_record.get("image_name") or os.path.basename(str(test_record.get("image", ""))))
            true_label = ground_truth_label_from_split(split_name)

            if not selected_train_records:
                label = 0
                results.append(
                    make_result_row(
                        test_record=test_record,
                        image_name=image_name,
                        dataset_category=dataset_category,
                        split_name=split_name,
                        label=label,
                        true_label=true_label,
                        matched_train_image=None,
                        matched_train_image_name=None,
                        checked_reference_count=0,
                        filtered_reference_count=0,
                        anomaly_reasons=[
                            {
                                "type": "no_train_reference",
                                "message": "No train reference samples were available for this dataset category.",
                            }
                        ],
                        reference_records=[],
                    )
                )
                continue

            if reference_stats is None and args.match_mode == "full":
                label = 0
                results.append(
                    make_result_row(
                        test_record=test_record,
                        image_name=image_name,
                        dataset_category=dataset_category,
                        split_name=split_name,
                        label=label,
                        true_label=true_label,
                        matched_train_image=None,
                        matched_train_image_name=None,
                        checked_reference_count=len(selected_train_records),
                        filtered_reference_count=0,
                        anomaly_reasons=[
                            {
                                "type": "missing_count_importance_stats",
                                "message": "No stats JSONL was found for this dataset category.",
                            }
                        ],
                        reference_records=selected_train_records,
                    )
                )
                continue

            if not valid_train_records:
                label = 0
                results.append(
                    make_result_row(
                        test_record=test_record,
                        image_name=image_name,
                        dataset_category=dataset_category,
                        split_name=split_name,
                        label=label,
                        true_label=true_label,
                        matched_train_image=None,
                        matched_train_image_name=None,
                        checked_reference_count=0,
                        filtered_reference_count=len(filtered_train_references),
                        anomaly_reasons=[
                            {
                                "type": "no_valid_train_reference_after_rare_count_filter",
                                "message": "All selected train references were filtered by rare count values.",
                                "filtered_reference_count": len(filtered_train_references),
                            }
                        ],
                        reference_records=[],
                    )
                )
                continue

            best_reasons = None
            best_score = math.inf
            best_train_record = None
            matched_train_record = None

            runtime_start = time.perf_counter()
            for train_record in valid_train_records:
                matched, reasons, score = compare_sample(
                    train_record=train_record,
                    test_record=test_record,
                    reference_stats=reference_stats,
                    position_mode=args.position_mode,
                    use_area_check=args.use_area_check,
                    area_check_mode=args.area_check_mode,
                    area_range_scale_percent=args.area_range_scale_percent,
                    match_mode=args.match_mode,
                )
                if matched:
                    matched_train_record = train_record
                    best_reasons = []
                    break
                if score < best_score:
                    best_score = score
                    best_reasons = reasons
                    best_train_record = train_record
            model_runtime_ms = (time.perf_counter() - runtime_start) * 1000.0

            if matched_train_record is not None:
                label = 1
                matched_name = str(
                    matched_train_record.get("image_name")
                    or os.path.basename(str(matched_train_record.get("image", "")))
                )
                results.append(
                    make_result_row(
                        test_record=test_record,
                        image_name=image_name,
                        dataset_category=dataset_category,
                        split_name=split_name,
                        label=label,
                        true_label=true_label,
                        matched_train_image=matched_train_record.get("image"),
                        matched_train_image_name=matched_name,
                        checked_reference_count=len(valid_train_records),
                        filtered_reference_count=len(filtered_train_references),
                        anomaly_reasons=[],
                        reference_records=valid_train_records,
                        model_runtime_ms=model_runtime_ms,
                    )
                )
            else:
                label = 0
                closest_name = None
                closest_image = None
                if best_train_record is not None:
                    closest_name = str(
                        best_train_record.get("image_name")
                        or os.path.basename(str(best_train_record.get("image", "")))
                    )
                    closest_image = best_train_record.get("image")

                results.append(
                    make_result_row(
                        test_record=test_record,
                        image_name=image_name,
                        dataset_category=dataset_category,
                        split_name=split_name,
                        label=label,
                        true_label=true_label,
                        matched_train_image=None,
                        matched_train_image_name=None,
                        checked_reference_count=len(valid_train_records),
                        filtered_reference_count=len(filtered_train_references),
                        anomaly_reasons=best_reasons or [],
                        closest_train_image=closest_image,
                        closest_train_image_name=closest_name,
                        reference_records=valid_train_records,
                        model_runtime_ms=model_runtime_ms,
                    )
                )

        if missing_reference_ids:
            print(
                f"Warning: {dataset_category} is missing requested train reference ids: "
                f"{', '.join(missing_reference_ids)}"
            )

    return sorted(
        results,
        key=lambda row: (
            str(row["dataset_category"]),
            str(row["split"]),
            str(row["image_name"]),
        ),
    )


def clean_row_for_output(row: Dict) -> Dict:
    return {key: value for key, value in row.items() if not str(key).startswith("_")}


def write_jsonl(path: Path, rows: Sequence[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(clean_row_for_output(row), ensure_ascii=False) + "\n")


def write_label_txt(path: Path, rows: Sequence[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(f"{row['label']}\n")


def runtime_stats(rows: Sequence[Dict]) -> Dict:
    values = [float(row.get("model_runtime_ms") or 0.0) for row in rows]
    if not values:
        return {
            "sample_count": 0,
            "total_model_runtime_ms": 0.0,
            "average_model_runtime_ms": None,
            "min_model_runtime_ms": None,
            "max_model_runtime_ms": None,
        }
    return {
        "sample_count": len(values),
        "total_model_runtime_ms": round(sum(values), 6),
        "average_model_runtime_ms": round(sum(values) / len(values), 6),
        "min_model_runtime_ms": round(min(values), 6),
        "max_model_runtime_ms": round(max(values), 6),
    }


def write_model_runtime_summary(output_root: Path, rows: Sequence[Dict]) -> None:
    by_category: Dict[str, List[Dict]] = {}
    by_split: Dict[Tuple[str, str], List[Dict]] = {}
    for row in rows:
        category = str(row["dataset_category"])
        split = str(row["split"])
        by_category.setdefault(category, []).append(row)
        by_split.setdefault((category, split), []).append(row)

    summary = {
        "timed_region": (
            "Per test sample signature construction, reference comparison, and final match decision. "
            "JSONL loading, output writing, pixel map generation, and AUROC are excluded."
        ),
        "overall": runtime_stats(rows),
        "per_category": {
            category: runtime_stats(by_category[category])
            for category in sorted(by_category, key=natural_key)
        },
        "per_category_split": {
            f"{category}/test/{split}": runtime_stats(by_split[(category, split)])
            for category, split in sorted(by_split, key=lambda item: (natural_key(item[0]), natural_key(item[1])))
        },
    }
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "model_runtime_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")


def is_structural_split(split_name: str) -> bool:
    return "struct" in str(split_name).lower()


def summarize_accuracy_rows(rows: Sequence[Dict]) -> Dict:
    category_rows = {}
    split_rows = {}
    for row in rows:
        category_rows.setdefault(str(row["dataset_category"]), []).append(row)
        split_key = (str(row["dataset_category"]), str(row["split"]))
        split_rows.setdefault(split_key, []).append(row)

    categories = []
    for dataset_category in sorted(category_rows, key=natural_key):
        group_rows = category_rows[dataset_category]
        correct = sum(1 for row in group_rows if row["correct"])
        total = len(group_rows)
        normal_pred = sum(1 for row in group_rows if row["label"] == 1)
        anomaly_pred = total - normal_pred
        normal_gt = sum(1 for row in group_rows if row["true_label"] == 1)
        anomaly_gt = total - normal_gt

        splits = []
        for split_name in sorted(
            [key[1] for key in split_rows if key[0] == dataset_category],
            key=natural_key,
        ):
            split_group_rows = split_rows[(dataset_category, split_name)]
            split_correct = sum(1 for row in split_group_rows if row["correct"])
            split_total = len(split_group_rows)
            splits.append(
                {
                    "split": split_name,
                    "accuracy": round(split_correct / split_total, 6) if split_total else 0.0,
                    "correct": split_correct,
                    "total": split_total,
                }
            )

        categories.append(
            {
                "dataset_category": dataset_category,
                "accuracy": round(correct / total, 6) if total else 0.0,
                "correct": correct,
                "total": total,
                "normal_gt": normal_gt,
                "anomaly_gt": anomaly_gt,
                "normal_pred": normal_pred,
                "anomaly_pred": anomaly_pred,
                "splits": splits,
            }
        )

    total = len(rows)
    correct = sum(1 for row in rows if row["correct"])
    mean_category_accuracy = (
        sum(item["accuracy"] for item in categories) / len(categories) if categories else 0.0
    )
    return {
        "categories": categories,
        "mean_category_accuracy": round(mean_category_accuracy, 6),
        "overall_accuracy": round(correct / total, 6) if total else 0.0,
        "overall_correct": correct,
        "overall_total": total,
    }


def make_accuracy_summary(rows: Sequence[Dict]) -> Dict:
    summary = summarize_accuracy_rows(rows)
    rows_without_structural = [
        row for row in rows if not is_structural_split(str(row["split"]))
    ]
    summary["without_structural"] = summarize_accuracy_rows(rows_without_structural)
    summary["without_structural"]["excluded_total"] = len(rows) - len(rows_without_structural)
    summary["without_structural"]["excluded_split_rule"] = "split name contains 'struct'"
    return summary


def write_accuracy_summary(path: Path, rows: Sequence[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(make_accuracy_summary(rows), f, ensure_ascii=False, indent=2)
        f.write("\n")


def artifact_root_from_summary_jsonl(summary_jsonl: Optional[str], dirname: str) -> Optional[Path]:
    if not summary_jsonl:
        return None
    summary_path = Path(summary_jsonl)
    if summary_path.name != "summary.jsonl" or summary_path.parent.name != "text":
        return None
    return summary_path.parent.parent / dirname


def resize_bool_mask(mask: np.ndarray, size: int) -> np.ndarray:
    import numpy as np
    from PIL import Image

    if mask.shape == (size, size):
        return mask
    image = Image.fromarray(mask.astype(np.uint8) * 255)
    resample_nearest = getattr(getattr(Image, "Resampling", Image), "NEAREST")
    image = image.resize((size, size), resample_nearest)
    return np.asarray(image) > 0


def load_instance_mask(mask_path: Path, size: int) -> Optional[np.ndarray]:
    import numpy as np
    from PIL import Image

    if not mask_path.exists():
        return None
    with Image.open(mask_path) as image:
        mask = np.asarray(image.convert("L")) > 0
    return resize_bool_mask(mask, size)


def load_masked_full_region(masked_image_path: Path, size: int) -> Optional[np.ndarray]:
    import numpy as np
    from PIL import Image

    if not masked_image_path.exists():
        return None
    with Image.open(masked_image_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    mask = np.any(rgb > 0, axis=2)
    return resize_bool_mask(mask, size)


def load_object_region_masks(
    masked_full_dir: Optional[Path],
    binary_mask_dir: Optional[Path],
    object_category: str,
    instance_file_names: Sequence[str],
    size: int,
) -> List[np.ndarray]:
    masks = []
    seen_paths = set()

    if masked_full_dir is not None:
        for file_name in instance_file_names:
            path = masked_full_dir / str(file_name)
            seen_paths.add(path)
            mask = load_masked_full_region(path, size)
            if mask is not None:
                masks.append(mask)

        if not masks:
            pattern = f"{safe_filename(object_category)}_*.png"
            for path in sorted(masked_full_dir.glob(pattern), key=lambda item: natural_key(item.name)):
                if path in seen_paths:
                    continue
                mask = load_masked_full_region(path, size)
                if mask is not None:
                    masks.append(mask)
                    seen_paths.add(path)

        if not masks:
            prefix = safe_filename(object_category).lower()
            for path in sorted(masked_full_dir.glob("*.png"), key=lambda item: natural_key(item.name)):
                if path in seen_paths:
                    continue
                if not path.stem.lower().startswith(prefix):
                    continue
                mask = load_masked_full_region(path, size)
                if mask is not None:
                    masks.append(mask)
                    seen_paths.add(path)

    if not masks and binary_mask_dir is not None:
        for file_name in instance_file_names:
            mask = load_instance_mask(binary_mask_dir / str(file_name), size)
            if mask is not None:
                masks.append(mask)

    return masks


def union_bool_masks(masks: Sequence, size: int):
    import numpy as np

    union = np.zeros((size, size), dtype=bool)
    for mask in masks:
        if mask is not None:
            union |= mask.astype(bool)
    return union


def record_object_region_mask(record: Dict, object_category: str, size: int):
    instance_file_names = []
    for obj in record.get("objects", []) or []:
        if str(obj.get("category") or "") != str(object_category):
            continue
        instance_file_names.extend(
            str(instance["file_name"])
            for instance in obj.get("instances", []) or []
            if instance.get("file_name")
        )

    summary_jsonl = record.get("_summary_jsonl_path")
    masked_full_root = artifact_root_from_summary_jsonl(summary_jsonl, "masked_full")
    binary_mask_root = artifact_root_from_summary_jsonl(summary_jsonl, "mask")
    if masked_full_root is None and binary_mask_root is None:
        return union_bool_masks([], size)

    image_id = image_id_from_record(record)
    masked_full_dir = masked_full_root / image_id if masked_full_root is not None else None
    binary_mask_dir = binary_mask_root / image_id if binary_mask_root is not None else None
    return union_bool_masks(
        load_object_region_masks(
            masked_full_dir=masked_full_dir,
            binary_mask_dir=binary_mask_dir,
            object_category=object_category,
            instance_file_names=instance_file_names,
            size=size,
        ),
        size,
    )


def reference_object_union_mask(reference_records: Sequence[Dict], object_category: str, size: int):
    return union_bool_masks(
        [record_object_region_mask(record, object_category, size) for record in reference_records],
        size,
    )


def load_precomputed_reference_union_mask(
    train_union_mask_root: Optional[Path],
    dataset_category: str,
    object_category: str,
    size: int,
):
    if train_union_mask_root is None:
        return None
    path = train_union_mask_root / safe_filename(dataset_category) / "masks" / f"{safe_filename(object_category)}.png"
    return load_instance_mask(path, size)


def reason_categories(reason: Dict) -> List[str]:
    categories = []
    object_category = reason.get("object_category")
    if object_category:
        categories.append(str(object_category))
    categories.extend(str(category) for category in reason.get("categories", []) or [])
    return sorted(set(categories), key=natural_key)


def area_alpha_from_reason(reason: Dict) -> Optional[float]:
    test_area = reason.get("test_area_percent")
    if test_area is None:
        return None

    if reason.get("reference_area_percent_min") is not None and reason.get("reference_area_percent_max") is not None:
        area_min = float(reason["reference_area_percent_min"])
        area_max = float(reason["reference_area_percent_max"])
    elif reason.get("scaled_area_percent_min") is not None and reason.get("scaled_area_percent_max") is not None:
        area_min = float(reason["scaled_area_percent_min"])
        area_max = float(reason["scaled_area_percent_max"])
    else:
        return None

    denominator = area_max - area_min
    if denominator <= 0:
        return 1.0

    test_area = float(test_area)
    if test_area > area_max:
        return abs(test_area - area_max) / denominator
    if test_area < area_min:
        return abs(test_area - area_min) / denominator
    return 0.0


def build_pixel_score_map(
    row: Dict,
    size: int,
    train_union_mask_root: Optional[Path] = None,
    area_pixel_score_mode: str = "binary",
) -> Tuple[torch.Tensor, List[str], List[str]]:
    import numpy as np
    import torch

    score = np.zeros((size, size), dtype=np.float32)
    if int(row.get("label", 0)) == 1:
        return torch.from_numpy(score)[None, None], [], []

    test_record = row.get("_test_record") or {}
    wanted_categories = set(str(category) for category in row.get("anomaly_object_categories", []) or [])
    wanted_categories.update(anomaly_object_categories_from_reasons(row.get("anomaly_reasons", [])))
    if not wanted_categories:
        return torch.from_numpy(score)[None, None], [], []
    requested_categories = sorted(wanted_categories, key=natural_key)
    reference_records = row.get("_reference_records", []) or []
    painted_categories = set()
    handled_categories = set()
    test_mask_cache = {}
    reference_mask_cache = {}

    def get_test_mask(object_category: str):
        if object_category not in test_mask_cache:
            test_mask_cache[object_category] = record_object_region_mask(test_record, object_category, size)
        return test_mask_cache[object_category]

    def get_reference_mask(object_category: str):
        if object_category not in reference_mask_cache:
            precomputed_mask = load_precomputed_reference_union_mask(
                train_union_mask_root=train_union_mask_root,
                dataset_category=str(row["dataset_category"]),
                object_category=object_category,
                size=size,
            )
            if precomputed_mask is not None:
                reference_mask_cache[object_category] = precomputed_mask
            else:
                reference_mask_cache[object_category] = reference_object_union_mask(
                    reference_records,
                    object_category,
                    size,
                )
        return reference_mask_cache[object_category]

    def paint(object_category: str, mask, value: float = 1.0) -> None:
        if mask is None:
            return
        if np.any(mask):
            mask = mask.astype(bool)
            score[mask] = np.maximum(score[mask], float(value))
            painted_categories.add(object_category)

    for reason in row.get("anomaly_reasons", []) or []:
        reason_type = str(reason.get("type") or "")
        for object_category in reason_categories(reason):
            handled_categories.add(object_category)
            test_mask = get_test_mask(object_category)
            reference_mask = get_reference_mask(object_category)

            if reason_type == "missing_object_category":
                paint(object_category, reference_mask)
            elif reason_type == "count_mismatch":
                train_count = reason.get("train_count")
                test_count = reason.get("test_count")
                if train_count is not None and test_count is not None and int(test_count) < int(train_count):
                    missing_region = reference_mask.astype(bool) & (~test_mask.astype(bool))
                    if np.any(missing_region):
                        paint(object_category, missing_region)
                    else:
                        paint(object_category, reference_mask)
                else:
                    paint(object_category, test_mask)
            elif reason_type in {"area_percent_out_of_range", "area_percent_reference_mismatch"}:
                area_score = 1.0
                if area_pixel_score_mode == "proportional":
                    alpha = area_alpha_from_reason(reason)
                    area_score = 1.0 if alpha is None else alpha
                paint(object_category, test_mask, area_score)
            elif reason_type in {
                "extra_object_category",
                "grid_position_mismatch",
                "missing_area_reference",
            }:
                paint(object_category, test_mask)
            else:
                if np.any(test_mask):
                    paint(object_category, test_mask)
                else:
                    paint(object_category, reference_mask)

    for object_category in requested_categories:
        if object_category in handled_categories:
            continue
        test_mask = get_test_mask(object_category)
        if np.any(test_mask):
            paint(object_category, test_mask)
        else:
            paint(object_category, get_reference_mask(object_category))

    return torch.from_numpy(score)[None, None], sorted(painted_categories, key=natural_key), requested_categories


def save_score_heatmap_png(score_map, output_path: Path) -> None:
    import numpy as np
    from PIL import Image

    raw_score = score_map.detach().cpu().numpy().reshape(score_map.shape[-2], score_map.shape[-1])
    raw_score = np.nan_to_num(raw_score.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    score_min = float(raw_score.min())
    score_max = float(raw_score.max())
    if score_max > score_min:
        score = (raw_score - score_min) / (score_max - score_min)
    else:
        score = np.zeros_like(raw_score, dtype=np.float32)
    heatmap = np.zeros((score.shape[0], score.shape[1], 3), dtype=np.uint8)
    heatmap[..., 0] = (score * 255).astype(np.uint8)
    heatmap[..., 2] = ((1.0 - score) * 255).astype(np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(heatmap).save(output_path)


def gt_mask_path_candidates(gt_root: Path, category: str, split_name: str, image_id: str) -> List[Path]:
    return [
        gt_root / category / "ground_truth" / split_name / image_id,
        gt_root / safe_filename(category) / "ground_truth" / safe_filename(split_name) / image_id,
    ]


def load_gt_mask(gt_root: Path, category: str, split_name: str, image_id: str, size: int) -> Tuple[np.ndarray, List[str]]:
    import numpy as np
    from PIL import Image

    gt = np.zeros((size, size), dtype=bool)
    used_paths = []
    if str(split_name).lower() == "good":
        return gt, used_paths

    gt_dir = None
    for candidate in gt_mask_path_candidates(gt_root, category, split_name, image_id):
        if candidate.exists() and candidate.is_dir():
            gt_dir = candidate
            break
    if gt_dir is None:
        return gt, used_paths

    for png_path in sorted(gt_dir.glob("*.png"), key=lambda path: natural_key(path.name)):
        with Image.open(png_path) as image:
            mask = np.asarray(image.convert("L")) > 0
        gt |= resize_bool_mask(mask, size)
        used_paths.append(str(png_path))
    return gt, used_paths


class PixelAurocCounter:
    def __init__(self) -> None:
        self.pos_counts = Counter()
        self.neg_counts = Counter()

    def update(self, score_map: torch.Tensor, gt_mask: np.ndarray) -> None:
        import numpy as np

        score = score_map.detach().cpu().numpy().reshape(-1).astype(np.float64)
        gt = gt_mask.reshape(-1).astype(bool)
        if np.any(gt):
            values, counts = np.unique(score[gt], return_counts=True)
            for value, count in zip(values, counts):
                self.pos_counts[float(value)] += int(count)
        if np.any(~gt):
            values, counts = np.unique(score[~gt], return_counts=True)
            for value, count in zip(values, counts):
                self.neg_counts[float(value)] += int(count)

    @property
    def positive_count(self) -> int:
        return sum(self.pos_counts.values())

    @property
    def negative_count(self) -> int:
        return sum(self.neg_counts.values())

    def auroc(self) -> Optional[float]:
        pos = self.positive_count
        neg = self.negative_count
        if pos == 0 or neg == 0:
            return None

        numerator = 0.0
        neg_less = 0
        for score_value in sorted(set(self.pos_counts) | set(self.neg_counts)):
            pos_at_score = self.pos_counts.get(score_value, 0)
            neg_at_score = self.neg_counts.get(score_value, 0)
            numerator += pos_at_score * neg_less
            numerator += 0.5 * pos_at_score * neg_at_score
            neg_less += neg_at_score
        return round(float(numerator / (pos * neg)), 6)

    def summary(self) -> Dict:
        nonzero_scores = sorted(score for score in set(self.pos_counts) | set(self.neg_counts) if score != 0.0)
        return {
            "pixel_auroc": self.auroc(),
            "positive_pixels": self.positive_count,
            "negative_pixels": self.negative_count,
            "positive_zero_score_pixels": self.pos_counts.get(0.0, 0),
            "negative_zero_score_pixels": self.neg_counts.get(0.0, 0),
            "nonzero_score_count": len(nonzero_scores),
            "nonzero_score_min": round(float(min(nonzero_scores)), 6) if nonzero_scores else None,
            "nonzero_score_max": round(float(max(nonzero_scores)), 6) if nonzero_scores else None,
        }


def auroc_target_for_split(split_name: str) -> Optional[str]:
    split_lower = str(split_name).lower()
    if split_lower == "good":
        return "good"
    if "logical" in split_lower:
        return "logical"
    if "struct" in split_lower:
        return "structural"
    return "other"


def save_pixel_outputs(
    output_root: Path,
    rows: Sequence[Dict],
    gt_root: Path,
    pixel_size: int,
    score_dir_name: str,
    heatmap_dir_name: str,
    save_heatmaps: bool,
    train_union_mask_root: Optional[Path],
    area_pixel_score_mode: str,
    auroc_output: Path,
) -> None:
    import torch

    category_counters: Dict[str, Dict[str, PixelAurocCounter]] = {}
    overall_counters = {
        "logical": PixelAurocCounter(),
        "structural": PixelAurocCounter(),
        "all": PixelAurocCounter(),
    }
    missing_gt_count = 0
    missing_mask_count = 0

    for row in rows:
        dataset_category = str(row["dataset_category"])
        split_name = str(row["split"])
        image_name = str(row["image_name"])
        image_id = os.path.splitext(image_name)[0]
        out_dir = output_root / safe_filename(dataset_category) / "test" / safe_filename(split_name)
        score_dir = out_dir / score_dir_name
        score_dir.mkdir(parents=True, exist_ok=True)

        score_map, painted_categories, requested_categories = build_pixel_score_map(
            row,
            pixel_size,
            train_union_mask_root=train_union_mask_root,
            area_pixel_score_mode=area_pixel_score_mode,
        )
        score_path = score_dir / f"{image_id}.pt"
        torch.save(score_map.float(), score_path)
        row["pixel_score_path"] = str(score_path)
        row["pixel_score_shape"] = [1, 1, pixel_size, pixel_size]
        row["pixel_score_requested_categories"] = requested_categories
        row["pixel_score_object_categories"] = painted_categories
        row["pixel_score_missing_categories"] = [
            category for category in requested_categories if category not in set(painted_categories)
        ]
        if save_heatmaps:
            heatmap_path = out_dir / heatmap_dir_name / f"{image_id}.png"
            save_score_heatmap_png(score_map, heatmap_path)
            row["pixel_heatmap_path"] = str(heatmap_path)
        if row.get("anomaly_object_categories") and not painted_categories and int(row.get("label", 0)) == 0:
            missing_mask_count += 1

        gt_mask, gt_paths = load_gt_mask(gt_root, dataset_category, split_name, image_id, pixel_size)
        row["ground_truth_mask_paths"] = gt_paths
        if str(split_name).lower() != "good" and not gt_paths:
            missing_gt_count += 1

        target = auroc_target_for_split(split_name)
        category_counters.setdefault(dataset_category, {})
        category_counters[dataset_category].setdefault("all", PixelAurocCounter()).update(score_map, gt_mask)
        overall_counters["all"].update(score_map, gt_mask)

        if target == "good":
            for paired_target in ("logical", "structural"):
                category_counters[dataset_category].setdefault(paired_target, PixelAurocCounter()).update(
                    score_map, gt_mask
                )
                overall_counters[paired_target].update(score_map, gt_mask)
        elif target in {"logical", "structural"}:
            category_counters[dataset_category].setdefault(target, PixelAurocCounter()).update(score_map, gt_mask)
            overall_counters[target].update(score_map, gt_mask)

    categories = []
    for dataset_category in sorted(category_counters, key=natural_key):
        counters = category_counters[dataset_category]
        categories.append(
            {
                "dataset_category": dataset_category,
                "logical": counters.get("logical", PixelAurocCounter()).summary(),
                "structural": counters.get("structural", PixelAurocCounter()).summary(),
                "all": counters.get("all", PixelAurocCounter()).summary(),
            }
        )

    def mean_available(metric_name: str) -> Optional[float]:
        values = [
            item[metric_name]["pixel_auroc"]
            for item in categories
            if item[metric_name]["pixel_auroc"] is not None
        ]
        if not values:
            return None
        return round(float(sum(values) / len(values)), 6)

    summary = {
        "score_map_shape": [1, 1, pixel_size, pixel_size],
        "score_value": (
            "1 for binary anomaly regions; in proportional area mode, area out-of-range regions use "
            "abs(test_area-bound)/(train_area_max-train_area_min)"
        ),
        "area_pixel_score_mode": area_pixel_score_mode,
        "heatmap_value": "black is 0; red/yellow marks predicted anomalous regions",
        "ground_truth_root": str(gt_root),
        "categories": categories,
        "mean_category_logical_pixel_auroc": mean_available("logical"),
        "mean_category_structural_pixel_auroc": mean_available("structural"),
        "mean_category_all_pixel_auroc": mean_available("all"),
        "overall_logical": overall_counters["logical"].summary(),
        "overall_structural": overall_counters["structural"].summary(),
        "overall_all": overall_counters["all"].summary(),
        "missing_gt_sample_count": missing_gt_count,
        "predicted_anomaly_without_painted_mask_count": missing_mask_count,
    }
    auroc_output.parent.mkdir(parents=True, exist_ok=True)
    with auroc_output.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"Saved pixel AUROC summary to {auroc_output}")


def write_grouped_outputs(output_root: Path, rows: Sequence[Dict]) -> None:
    grouped = {}
    for row in rows:
        key = (str(row["dataset_category"]), str(row["split"]))
        grouped.setdefault(key, []).append(row)

    for (dataset_category, split_name), group_rows in sorted(
        grouped.items(), key=lambda item: (natural_key(item[0][0]), natural_key(item[0][1]))
    ):
        group_rows = sorted(group_rows, key=lambda row: str(row["image_name"]))
        out_dir = output_root / safe_filename(dataset_category) / "test" / safe_filename(split_name)
        jsonl_path = out_dir / "match_results.jsonl"
        txt_path = out_dir / "labels.txt"
        write_jsonl(jsonl_path, group_rows)
        write_label_txt(txt_path, group_rows)
        runtime_path = out_dir / "model_runtime_ms.txt"
        runtime_path.parent.mkdir(parents=True, exist_ok=True)
        with runtime_path.open("w", encoding="utf-8") as f:
            for row in group_rows:
                f.write(f"{float(row.get('model_runtime_ms') or 0.0):.6f}\n")
        normal_count = sum(row["label"] for row in group_rows)
        print(
            f"Saved {len(group_rows)} row(s) to {jsonl_path}; "
            f"normal: {normal_count}, anomaly: {len(group_rows) - normal_count}"
        )
    write_model_runtime_summary(output_root, rows)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Match each test summary sample against train references using count importance stats."
    )
    parser.add_argument(
        "--train-jsonl",
        action="append",
        help="Path to train summary.jsonl. Can be passed multiple times.",
    )
    parser.add_argument(
        "--test-jsonl",
        action="append",
        help="Path to test summary.jsonl. Can be passed multiple times.",
    )
    parser.add_argument(
        "--result-root",
        default="/root/123/111/sam3/results_loco-448-sp_individual",
        help="Root used to discover train/test summary.jsonl files when explicit paths are not set.",
    )
    parser.add_argument(
        "--stats-jsonl",
        action="append",
        help="Path to one count-importance stats JSONL. Can be passed multiple times.",
    )
    parser.add_argument(
        "--stats-dir",
        default="/root/123/111/sam3/train_reference_stats_sp_individual",
        help="Directory containing per-dataset stats JSONL files.",
    )
    parser.add_argument(
        "--shot",
        type=int,
        default=None,
        help="Number of train reference samples to use. Omit it to use all train samples.",
    )
    parser.add_argument(
        "--start-id",
        default=None,
        help="Starting numeric train image id. Example: --shot 4 --start-id 001 selects 001,002,003,004.",
    )
    parser.add_argument(
        "--position-mode",
        choices=["aggregate", "set", "multiset"],
        default="aggregate",
        help="Use aggregate to compare one center grid per object category.",
    )
    parser.add_argument(
        "--match-mode",
        choices=["full", "category-only", "category-count"],
        default="full",
        help=(
            "full uses object category, count, position, and optional area checks. "
            "category-only only requires the object category set to match and ignores count, position, area, "
            "and rare-count reference filtering. category-count requires object category and count to match, "
            "and ignores position, area, and rare-count reference filtering."
        ),
    )
    parser.add_argument(
        "--use-area-check",
        action="store_true",
        help="Also require each test object category area_percent to be within the train reference min/max range.",
    )
    parser.add_argument(
        "--area-check-mode",
        choices=["stats-range", "per-reference"],
        default="stats-range",
        help="stats-range uses train min/max stats; per-reference compares against each candidate train sample area.",
    )
    parser.add_argument(
        "--area-range-scale-percent",
        type=float,
        default=0.0,
        help="Area tolerance percent. stats-range uses min*(1-p), max*(1+p); per-reference uses train_area*(1+-p).",
    )
    parser.add_argument(
        "--output-root",
        default="/root/123/111/sam3/test_match_results_sp_individual",
        help="Output root. Files are written to {category}/test/{split}/ under this root.",
    )
    parser.add_argument(
        "--output-jsonl",
        default=None,
        help="Optional combined JSONL path for all test results.",
    )
    parser.add_argument(
        "--output-txt",
        default=None,
        help="Optional combined TXT path for all test results.",
    )
    parser.add_argument(
        "--accuracy-output",
        default=None,
        help="Accuracy summary JSON path. Defaults to {output-root}/accuracy_summary.json.",
    )
    parser.add_argument(
        "--no-pixel-scores",
        action="store_true",
        help="Disable pixel-level anomaly score .pt outputs and pixel AUROC calculation.",
    )
    parser.add_argument(
        "--pixel-output-root",
        default=None,
        help="Root for pixel score outputs. Defaults to --output-root.",
    )
    parser.add_argument(
        "--pixel-score-dir-name",
        default="pixel_scores",
        help="Directory name under each {category}/test/{split}/ folder for .pt score maps.",
    )
    parser.add_argument(
        "--pixel-heatmap-dir-name",
        default="pixel_heatmaps",
        help="Directory name under each {category}/test/{split}/ folder for PNG heatmaps.",
    )
    parser.add_argument(
        "--no-pixel-heatmaps",
        action="store_true",
        help="Do not save PNG heatmap visualizations for pixel score maps.",
    )
    parser.add_argument(
        "--pixel-size",
        type=int,
        default=448,
        help="Output pixel score map size. The saved tensor shape is [1, 1, size, size].",
    )
    parser.add_argument(
        "--area-pixel-score-mode",
        choices=["binary", "proportional"],
        default="binary",
        help=(
            "Pixel score for area out-of-range objects. binary keeps the old value 1; proportional uses "
            "abs(test_area-bound)/(train_area_max-train_area_min) on the object mask."
        ),
    )
    parser.add_argument(
        "--gt-root",
        default="/root/123/111/TMUAD/mvtec-loco-ad-448",
        help="MVTec LOCO ground-truth root containing {category}/ground_truth/{split}/{image_id}/*.png.",
    )
    parser.add_argument(
        "--pixel-auroc-output",
        default=None,
        help="Pixel AUROC summary JSON path. Defaults to {pixel-output-root}/pixel_auroc_summary.json.",
    )
    parser.add_argument(
        "--train-union-mask-root",
        default="/root/123/111/sam3/train_reference_union_masks_sp_individual",
        help=(
            "Root created by precompute_train_union_masks.py. Used for missing objects and missing-count regions. "
            "Set to an empty string to disable and fall back to dynamic train mask union."
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    rows = evaluate_tests(args)
    output_root = Path(args.output_root)
    pixel_output_root = Path(args.pixel_output_root) if args.pixel_output_root else output_root
    if not args.no_pixel_scores:
        pixel_auroc_path = (
            Path(args.pixel_auroc_output)
            if args.pixel_auroc_output
            else pixel_output_root / "pixel_auroc_summary.json"
        )
        save_pixel_outputs(
            output_root=pixel_output_root,
            rows=rows,
            gt_root=Path(args.gt_root),
            pixel_size=args.pixel_size,
            score_dir_name=args.pixel_score_dir_name,
            heatmap_dir_name=args.pixel_heatmap_dir_name,
            save_heatmaps=not args.no_pixel_heatmaps,
            train_union_mask_root=Path(args.train_union_mask_root) if args.train_union_mask_root else None,
            area_pixel_score_mode=args.area_pixel_score_mode,
            auroc_output=pixel_auroc_path,
        )
    write_grouped_outputs(output_root, rows)
    if args.output_jsonl:
        write_jsonl(Path(args.output_jsonl), rows)
    if args.output_txt:
        write_label_txt(Path(args.output_txt), rows)
    accuracy_path = Path(args.accuracy_output) if args.accuracy_output else output_root / "accuracy_summary.json"
    write_accuracy_summary(accuracy_path, rows)
    normal_count = sum(row["label"] for row in rows)
    print(f"Total: {len(rows)}, normal: {normal_count}, anomaly: {len(rows) - normal_count}")
    print(f"Saved accuracy summary to {accuracy_path}")


if __name__ == "__main__":
    main()
