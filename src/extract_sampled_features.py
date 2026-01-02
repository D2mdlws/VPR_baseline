"""
VPR Baseline: Sampled Database Feature Extraction
从数据库中采样部分图像进行特征提取，用于快速测试
"""

import os
import yaml
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from pathlib import Path
import open_clip
import pickle
import random
import argparse


class FeatureExtractor:
    """使用OpenCLIP提取图像特征"""

    def __init__(self, model_name="ViT-L-14", pretrained="openai", device="cuda:3"):
        self.device = device
        self.model_name = model_name
        print(f"Loading OpenCLIP model {model_name} on {device}...")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=device
        )
        self.model.eval()
        print("OpenCLIP model loaded successfully.")

    def extract_batch(self, image_paths, batch_size=64):
        """批量提取图像特征向量"""
        all_features = []

        for i in tqdm(range(0, len(image_paths), batch_size), desc="Extracting features"):
            batch_paths = image_paths[i:i + batch_size]
            images = []

            for path in batch_paths:
                try:
                    image = Image.open(path).convert("RGB")
                    images.append(self.preprocess(image))
                except Exception as e:
                    print(f"Error loading {path}: {e}")
                    # Use a blank image as placeholder
                    images.append(torch.zeros(3, 224, 224))

            image_batch = torch.stack(images).to(self.device)

            with torch.no_grad():
                features = self.model.encode_image(image_batch)
                features = features / features.norm(dim=-1, keepdim=True)

            all_features.append(features.cpu().numpy())

        return np.vstack(all_features)


def extract_sampled_database_features(config_path, sample_size=50000, seed=42):
    """
    从数据库采样图像并提取特征

    Args:
        config_path: 配置文件路径
        sample_size: 采样数量
        seed: 随机种子
    """
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    database_path = Path(cfg['dataset']['database_path'])
    paths_file = cfg['dataset']['database_paths_file']
    features_dir = Path(cfg['feature_extraction']['features_dir'])
    device = cfg['feature_extraction']['device']
    batch_size = cfg['feature_extraction']['batch_size']
    model_name = cfg['feature_extraction'].get('clip_model', 'ViT-L-14')
    pretrained = cfg['feature_extraction'].get('clip_pretrained', 'openai')

    features_dir.mkdir(parents=True, exist_ok=True)

    # Read database image paths
    print(f"Reading database paths from {paths_file}...")
    with open(paths_file, 'r') as f:
        relative_paths = [line.strip() for line in f.readlines()]

    total_images = len(relative_paths)
    print(f"Total database images: {total_images}")

    # Sample paths
    random.seed(seed)
    if sample_size < total_images:
        sampled_indices = random.sample(range(total_images), sample_size)
        sampled_paths = [relative_paths[i] for i in sorted(sampled_indices)]
        print(f"Sampled {sample_size} images from database")
    else:
        sampled_paths = relative_paths
        print(f"Using all {total_images} images (sample_size >= total)")

    # Convert to absolute paths
    image_paths = [str(database_path / p) for p in sampled_paths]

    # Feature file name includes sample size
    features_file = features_dir / f"database_features_sampled_{sample_size}.npy"
    paths_file_out = features_dir / f"database_paths_sampled_{sample_size}.pkl"

    if features_file.exists():
        print(f"Features already exist at {features_file}")
        return

    # Extract features
    extractor = FeatureExtractor(model_name=model_name, pretrained=pretrained, device=device)
    features = extractor.extract_batch(image_paths, batch_size=batch_size)

    # Save features and paths
    np.save(features_file, features)
    with open(paths_file_out, 'wb') as f:
        pickle.dump(image_paths, f)

    print(f"Saved features to {features_file}")
    print(f"Features shape: {features.shape}")


if __name__ == "__main__":
    from logging_utils import setup_stdout_logging
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="/data/mdl/baseline/configs/config.yaml")
    parser.add_argument("--sample_size", type=int, default=50000,
                        help="Number of images to sample from database")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    args = parser.parse_args()

    log_dir = Path(__file__).resolve().parents[1] / "logs"
    run_log = setup_stdout_logging(
        log_dir=log_dir, run_name=f"extract_sampled_features_{args.sample_size}_seed{args.seed}"
    )
    print(f"Logging to: {run_log.path}")

    extract_sampled_database_features(args.config, args.sample_size, args.seed)
