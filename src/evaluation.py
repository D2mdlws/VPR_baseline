"""
VPR Baseline: Ground Truth and Evaluation Utils
基于UTM坐标计算图像位置距离
"""

import math
from pathlib import Path
from typing import Tuple, Optional, List, Dict, Any


def parse_image_filename(filename: str) -> dict:
    """
    解析图像文件名中的元数据

    格式: @UTM_east@UTM_north@UTM_zone_number@UTM_zone_letter@latitude@longitude@pano_id@@heading@@@@timestamp@@.jpg
    """
    parts = filename.split('@')
    if len(parts) < 10:
        return None

    try:
        return {
            'utm_east': float(parts[1]) if parts[1] else None,
            'utm_north': float(parts[2]) if parts[2] else None,
            'utm_zone_number': int(parts[3]) if parts[3] else None,
            'utm_zone_letter': parts[4] if parts[4] else None,
            'latitude': float(parts[5]) if parts[5] else None,
            'longitude': float(parts[6]) if parts[6] else None,
            'pano_id': parts[7] if parts[7] else None,
            'heading': float(parts[9]) if parts[9] else None,
            'timestamp': parts[13] if len(parts) > 13 and parts[13] else None,
        }
    except (ValueError, IndexError):
        return None


def calculate_utm_distance(utm1: Tuple[float, float], utm2: Tuple[float, float]) -> float:
    """计算两个UTM坐标之间的距离（米）"""
    east1, north1 = utm1
    east2, north2 = utm2
    return math.sqrt((east1 - east2) ** 2 + (north1 - north2) ** 2)


def calculate_gps_distance(coord1: Tuple[float, float], coord2: Tuple[float, float]) -> float:
    """
    使用Haversine公式计算两个GPS坐标之间的距离（米）

    Args:
        coord1: (latitude, longitude)
        coord2: (latitude, longitude)
    """
    lat1, lon1 = coord1
    lat2, lon2 = coord2

    R = 6371000  # 地球半径（米）

    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = math.sin(delta_phi / 2) ** 2 + \
        math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    return R * c


def get_image_location(image_path: str) -> Optional[Tuple[float, float]]:
    """获取图像的UTM坐标"""
    filename = Path(image_path).name
    metadata = parse_image_filename(filename)
    if metadata and metadata['utm_east'] and metadata['utm_north']:
        return (metadata['utm_east'], metadata['utm_north'])
    return None


def is_correct_match(query_path: str, candidate_path: str, threshold_meters: float = 25.0) -> bool:
    """判断候选图像是否为正确匹配"""
    query_loc = get_image_location(query_path)
    cand_loc = get_image_location(candidate_path)

    if query_loc is None or cand_loc is None:
        return False

    distance = calculate_utm_distance(query_loc, cand_loc)
    return distance <= threshold_meters


def find_positive_matches(
    query_path: str,
    candidate_paths: List[str],
    threshold_meters: float = 25.0,
) -> List[Dict[str, Any]]:
    """
    在候选列表中找到所有正确匹配（正样本）。

    注意：SF-XL 中同一 query 往往会有多个 database 图像满足阈值范围，
    因此 ground truth 更合理的形式是一个集合（positive set），而不是单一索引。
    """
    query_loc = get_image_location(query_path)
    if query_loc is None:
        return []

    matches: List[Dict[str, Any]] = []
    for i, cand_path in enumerate(candidate_paths):
        cand_loc = get_image_location(cand_path)
        if cand_loc is None:
            continue
        distance_m = calculate_utm_distance(query_loc, cand_loc)
        if distance_m <= threshold_meters:
            matches.append(
                {
                    "index": i,
                    "path": cand_path,
                    "distance_m": float(distance_m),
                }
            )
    return matches


def find_ground_truth_index(query_path: str, candidate_paths: list, threshold_meters: float = 25.0) -> int:
    """
    在候选列表中找到正确匹配的索引

    Returns:
        正确匹配的索引，如果没有找到返回-1
    """
    matches = find_positive_matches(query_path, candidate_paths, threshold_meters)
    if not matches:
        return -1
    return matches[0]["index"]


def calculate_recall_at_k(predictions: list, ground_truths: list, k: int) -> float:
    """
    计算Recall@K

    Args:
        predictions: 每个查询的预测结果列表（每个元素是top-k候选的排序列表）
        ground_truths: 每个查询的ground truth索引
        k: K值

    Returns:
        Recall@K值
    """
    correct = 0
    total = len(predictions)

    for pred_indices, gt_idx in zip(predictions, ground_truths):
        if gt_idx == -1:
            # 没有ground truth，跳过
            total -= 1
            continue

        # 检查top-k中是否有正确答案
        if gt_idx in pred_indices[:k]:
            correct += 1

    if total == 0:
        return 0.0

    return correct / total


class Evaluator:
    """VPR评估器"""

    def __init__(self, threshold_meters: float = 25.0, k_values: Optional[List[int]] = None):
        self.threshold_meters = threshold_meters
        self.k_values = sorted(set(k_values or [1, 5, 10]))
        self.results = []

    def add_result(self, query_path: str, candidate_paths: list,
                   vlm_prediction: int, retrieval_scores: Optional[List[float]] = None):
        """
        添加一个评估结果

        Args:
            query_path: 查询图像路径
            candidate_paths: 候选图像路径列表
            vlm_prediction: VLM预测的索引
            retrieval_scores: 检索相似度分数（可选，和candidate_paths对齐）
        """
        positive_matches = find_positive_matches(query_path, candidate_paths, self.threshold_meters)
        positive_indices = [m["index"] for m in positive_matches]

        query_loc = get_image_location(query_path)
        predicted_path = (
            candidate_paths[vlm_prediction] if 0 <= vlm_prediction < len(candidate_paths) else None
        )
        predicted_distance_m = None
        if query_loc is not None and predicted_path is not None:
            pred_loc = get_image_location(predicted_path)
            if pred_loc is not None:
                predicted_distance_m = float(calculate_utm_distance(query_loc, pred_loc))

        result = {
            "query_path": query_path,
            "candidate_paths": candidate_paths,
            "retrieval_scores": retrieval_scores,
            "vlm_prediction": int(vlm_prediction),
            "predicted_path": predicted_path,
            "predicted_distance_m": predicted_distance_m,
            "positive_indices": positive_indices,
            "positive_matches": positive_matches,
        }
        self.results.append(result)
        return result

    def compute_metrics(self) -> dict:
        """计算所有评估指标"""
        total = len(self.results)
        if total == 0:
            return {}

        evaluable = [r for r in self.results if get_image_location(r["query_path"]) is not None]
        evaluable_queries = len(evaluable)
        if evaluable_queries == 0:
            return {"total_queries": total, "evaluable_queries": 0}

        # Stage-1: retrieval Recall@K (top-k中是否存在任意正样本)
        retrieval_recalls: Dict[str, float] = {}
        for k in self.k_values:
            correct = 0
            for r in evaluable:
                positives = r.get("positive_indices", [])
                if any(i < min(k, len(r["candidate_paths"])) for i in positives):
                    correct += 1
            retrieval_recalls[f"retrieval_recall@{k}"] = correct / evaluable_queries

        # Stage-2: VLM accuracy among retrieval-success queries
        retrieval_success = [r for r in evaluable if len(r.get("positive_indices", [])) > 0]
        retrieval_success_queries = len(retrieval_success)

        vlm_correct_conditional = sum(
            1
            for r in retrieval_success
            if r["vlm_prediction"] in set(r.get("positive_indices", []))
        )
        vlm_correct_overall = sum(
            1
            for r in evaluable
            if r["vlm_prediction"] in set(r.get("positive_indices", []))
        )

        return {
            "total_queries": total,
            "evaluable_queries": evaluable_queries,
            "queries_with_positive_in_topk": retrieval_success_queries,
            "vlm_accuracy@1_given_retrieval": (
                vlm_correct_conditional / retrieval_success_queries if retrieval_success_queries > 0 else 0.0
            ),
            "pipeline_recall@1": vlm_correct_overall / evaluable_queries,
            **retrieval_recalls,
        }

    def print_summary(self):
        """打印评估摘要"""
        metrics = self.compute_metrics()
        print("\n" + "=" * 50)
        print("VPR Evaluation Summary")
        print("=" * 50)
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")
        print("=" * 50)
