"""
VPR Baseline: Ground Truth and Evaluation Utils
基于UTM坐标计算图像位置距离
"""

import re
import math
from pathlib import Path
from typing import Tuple, Optional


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


def find_ground_truth_index(query_path: str, candidate_paths: list, threshold_meters: float = 25.0) -> int:
    """
    在候选列表中找到正确匹配的索引

    Returns:
        正确匹配的索引，如果没有找到返回-1
    """
    for i, cand_path in enumerate(candidate_paths):
        if is_correct_match(query_path, cand_path, threshold_meters):
            return i
    return -1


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

    def __init__(self, threshold_meters: float = 25.0):
        self.threshold_meters = threshold_meters
        self.results = []

    def add_result(self, query_path: str, candidate_paths: list,
                   vlm_prediction: int, retrieval_order: list = None):
        """
        添加一个评估结果

        Args:
            query_path: 查询图像路径
            candidate_paths: 候选图像路径列表
            vlm_prediction: VLM预测的索引
            retrieval_order: 检索返回的原始顺序（用于计算Recall@K）
        """
        gt_idx = find_ground_truth_index(query_path, candidate_paths, self.threshold_meters)

        self.results.append({
            'query_path': query_path,
            'candidate_paths': candidate_paths,
            'vlm_prediction': vlm_prediction,
            'ground_truth_idx': gt_idx,
            'retrieval_order': retrieval_order or list(range(len(candidate_paths))),
        })

    def compute_metrics(self) -> dict:
        """计算所有评估指标"""
        total = len(self.results)
        if total == 0:
            return {}

        # VLM Recall@1 (VLM选择的是否正确)
        vlm_correct = sum(1 for r in self.results
                         if r['ground_truth_idx'] != -1
                         and r['vlm_prediction'] == r['ground_truth_idx'])

        valid_queries = sum(1 for r in self.results if r['ground_truth_idx'] != -1)

        # Retrieval Recall@K (检索返回的top-k中是否包含正确答案)
        retrieval_recalls = {}
        for k in [1, 5, 10]:
            correct = sum(1 for r in self.results
                         if r['ground_truth_idx'] != -1
                         and r['ground_truth_idx'] < k)
            retrieval_recalls[f'retrieval_recall@{k}'] = correct / valid_queries if valid_queries > 0 else 0.0

        return {
            'total_queries': total,
            'valid_queries': valid_queries,
            'vlm_recall@1': vlm_correct / valid_queries if valid_queries > 0 else 0.0,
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
