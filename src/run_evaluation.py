"""
VPR Baseline: Main Runner
运行完整的VPR baseline测试
"""

import os
import sys
import yaml
import json
import argparse
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import numpy as np
import pickle

# 添加src目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from retriever import VectorRetriever, load_query_features
from vlm_inference import create_vlm
from evaluation import Evaluator, find_ground_truth_index


def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # 替换环境变量
    def replace_env_vars(obj):
        if isinstance(obj, str):
            if obj.startswith('${') and obj.endswith('}'):
                env_var = obj[2:-1]
                return os.environ.get(env_var, '')
            return obj
        elif isinstance(obj, dict):
            return {k: replace_env_vars(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [replace_env_vars(v) for v in obj]
        return obj

    return replace_env_vars(config)


def run_vpr_evaluation(config_path: str, vlm_type: str, num_samples: int = None,
                       output_dir: str = None, skip_retrieval: bool = False,
                       database_sample_size: int = None, api_keys_path: str = None):
    """
    运行VPR评估

    Args:
        config_path: 配置文件路径
        vlm_type: VLM类型 (qwen, openai, gemini)
        num_samples: 评估的查询数量（None表示全部）
        output_dir: 结果输出目录
        skip_retrieval: 跳过检索，使用已保存的候选
        database_sample_size: 使用采样数据库特征（None表示完整数据库）
        api_keys_path: API密钥配置文件路径
    """
    config = load_config(config_path)

    # 加载API密钥（如果提供）
    if api_keys_path and os.path.exists(api_keys_path):
        with open(api_keys_path, 'r') as f:
            api_keys = yaml.safe_load(f)
        if api_keys.get('openai', {}).get('api_key'):
            config['vlm']['openai']['api_key'] = api_keys['openai']['api_key']
        if api_keys.get('gemini', {}).get('api_key'):
            config['vlm']['gemini']['api_key'] = api_keys['gemini']['api_key']

    features_dir = Path(config['feature_extraction']['features_dir'])
    top_k = config['retrieval']['top_k']

    if output_dir is None:
        output_dir = Path(config['evaluation']['output_dir'])
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 检查特征文件是否存在
    if not (features_dir / "query_features.npy").exists():
        print("Error: Query features not found. Run feature extraction first.")
        print("  python src/feature_extractor.py --config configs/config.yaml --type query")
        return

    # 确定数据库特征文件
    if database_sample_size:
        db_features_file = features_dir / f"database_features_sampled_{database_sample_size}.npy"
        db_paths_file = features_dir / f"database_paths_sampled_{database_sample_size}.pkl"
    else:
        db_features_file = features_dir / "database_features.npy"
        db_paths_file = features_dir / "database_paths.pkl"

    if not db_features_file.exists():
        print(f"Error: Database features not found at {db_features_file}")
        if database_sample_size:
            print(f"  Run: python src/extract_sampled_features.py --sample_size {database_sample_size}")
        else:
            print("  Run: python src/feature_extractor.py --config configs/config.yaml --type database")
        return

    # 加载查询特征
    print("Loading query features...")
    query_features, query_paths = load_query_features(features_dir)

    if num_samples:
        query_features = query_features[:num_samples]
        query_paths = query_paths[:num_samples]

    print(f"Total queries to evaluate: {len(query_paths)}")

    # 检索或加载候选
    candidates_file = output_dir / f"candidates_top{top_k}.pkl"

    if skip_retrieval and candidates_file.exists():
        print("Loading pre-computed candidates...")
        with open(candidates_file, 'rb') as f:
            all_candidates = pickle.load(f)
    else:
        # 构建检索器
        print("Building retrieval index...")
        retriever = VectorRetriever(features_dir, db_features_file=db_features_file, db_paths_file=db_paths_file)
        retriever.build_index()

        # 检索候选
        print(f"Retrieving top-{top_k} candidates...")
        distances, indices, all_candidates = retriever.search(query_features, top_k=top_k)

        # 保存候选
        with open(candidates_file, 'wb') as f:
            pickle.dump(all_candidates, f)
        print(f"Saved candidates to {candidates_file}")

    # 创建VLM
    print(f"Creating VLM: {vlm_type}...")
    vlm = create_vlm(vlm_type, config)

    # 创建评估器
    evaluator = Evaluator(threshold_meters=25.0)

    # 运行评估
    print(f"\nRunning VLM evaluation with {vlm_type}...")
    results = []

    for i, (query_path, candidates) in enumerate(tqdm(zip(query_paths, all_candidates),
                                                       total=len(query_paths),
                                                       desc="Evaluating")):
        try:
            # VLM选择
            prediction = vlm.select_best_match(query_path, candidates)

            # 添加结果
            evaluator.add_result(query_path, candidates, prediction)

            results.append({
                'query_idx': i,
                'query_path': query_path,
                'prediction': prediction,
                'predicted_path': candidates[prediction] if prediction < len(candidates) else None,
            })

        except Exception as e:
            print(f"\nError processing query {i}: {e}")
            # 默认选择第一个
            evaluator.add_result(query_path, candidates, 0)
            results.append({
                'query_idx': i,
                'query_path': query_path,
                'prediction': 0,
                'error': str(e),
            })

    # 计算并打印指标
    evaluator.print_summary()

    # 保存结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = output_dir / f"results_{vlm_type}_{timestamp}.json"

    metrics = evaluator.compute_metrics()
    output_data = {
        'config': {
            'vlm_type': vlm_type,
            'top_k': top_k,
            'num_queries': len(query_paths),
        },
        'metrics': metrics,
        'results': results,
    }

    with open(results_file, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"\nResults saved to: {results_file}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="VPR Baseline Evaluation")
    parser.add_argument("--config", default="/data/mdl/baseline/configs/config.yaml",
                        help="Path to config file")
    parser.add_argument("--vlm", choices=["qwen", "qwen_server", "openai", "gemini"], required=True,
                        help="VLM to use for evaluation (qwen=local vLLM, qwen_server=vLLM API)")
    parser.add_argument("--num_samples", type=int, default=None,
                        help="Number of queries to evaluate (default: all)")
    parser.add_argument("--output_dir", default=None,
                        help="Output directory for results")
    parser.add_argument("--skip_retrieval", action="store_true",
                        help="Skip retrieval and use pre-computed candidates")
    parser.add_argument("--database_sample_size", type=int, default=None,
                        help="Use sampled database features (e.g., 50000)")
    parser.add_argument("--api_keys", default="/data/mdl/baseline/configs/api_keys.yaml",
                        help="Path to API keys config file")

    args = parser.parse_args()

    run_vpr_evaluation(
        config_path=args.config,
        vlm_type=args.vlm,
        num_samples=args.num_samples,
        output_dir=args.output_dir,
        skip_retrieval=args.skip_retrieval,
        database_sample_size=args.database_sample_size,
        api_keys_path=args.api_keys,
    )


if __name__ == "__main__":
    main()
