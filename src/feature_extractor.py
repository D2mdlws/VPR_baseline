"""
VPR Baseline: Feature Extraction Module
使用CLIP模型提取图像特征向量
"""

import os
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from pathlib import Path
import open_clip
import pickle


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

    def extract_single(self, image_path):
        """提取单张图像的特征向量"""
        image = Image.open(image_path).convert("RGB")
        image_input = self.preprocess(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            features = self.model.encode_image(image_input)
            features = features / features.norm(dim=-1, keepdim=True)  # L2 normalize

        return features.cpu().numpy().squeeze()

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


def extract_database_features(config):
    """提取数据库所有图像的特征向量"""
    import yaml

    with open(config, 'r') as f:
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

    # Convert to absolute paths
    image_paths = [str(database_path / p) for p in relative_paths]
    print(f"Total database images: {len(image_paths)}")

    # Check if features already exist
    features_file = features_dir / "database_features.npy"
    paths_file_out = features_dir / "database_paths.pkl"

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


def extract_query_features(config):
    """提取查询图像的特征向量"""
    import yaml

    with open(config, 'r') as f:
        cfg = yaml.safe_load(f)

    queries_path = Path(cfg['dataset']['queries_path'])
    features_dir = Path(cfg['feature_extraction']['features_dir'])
    device = cfg['feature_extraction']['device']
    batch_size = cfg['feature_extraction']['batch_size']
    model_name = cfg['feature_extraction'].get('clip_model', 'ViT-L-14')
    pretrained = cfg['feature_extraction'].get('clip_pretrained', 'openai')

    features_dir.mkdir(parents=True, exist_ok=True)

    # Get query image paths
    image_paths = sorted([str(p) for p in queries_path.glob("*.jpg")])
    print(f"Total query images: {len(image_paths)}")

    # Check if features already exist
    features_file = features_dir / "query_features.npy"
    paths_file = features_dir / "query_paths.pkl"

    if features_file.exists():
        print(f"Features already exist at {features_file}")
        return

    # Extract features
    extractor = FeatureExtractor(model_name=model_name, pretrained=pretrained, device=device)
    features = extractor.extract_batch(image_paths, batch_size=batch_size)

    # Save features and paths
    np.save(features_file, features)
    with open(paths_file, 'wb') as f:
        pickle.dump(image_paths, f)

    print(f"Saved features to {features_file}")
    print(f"Features shape: {features.shape}")


if __name__ == "__main__":
    import argparse
    from logging_utils import setup_stdout_logging
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="/data/mdl/baseline/configs/config.yaml")
    parser.add_argument("--type", choices=["database", "query", "all"], default="all")
    args = parser.parse_args()

    log_dir = Path(__file__).resolve().parents[1] / "logs"
    run_log = setup_stdout_logging(log_dir=log_dir, run_name=f"feature_extractor_{args.type}")
    print(f"Logging to: {run_log.path}")

    if args.type in ["query", "all"]:
        extract_query_features(args.config)

    if args.type in ["database", "all"]:
        extract_database_features(args.config)
