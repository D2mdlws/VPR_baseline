"""
VPR Baseline: Vector Retrieval Module
使用FAISS进行向量相似度检索
"""

import numpy as np
import faiss
import pickle
from pathlib import Path


class VectorRetriever:
    """使用FAISS进行向量检索"""

    def __init__(self, features_dir, db_features_file=None, db_paths_file=None):
        self.features_dir = Path(features_dir)
        self.db_features_file = db_features_file
        self.db_paths_file = db_paths_file
        self.index = None
        self.database_paths = None
        self.database_features = None

    def build_index(self):
        """构建FAISS索引"""
        print("Loading database features...")
        if self.db_features_file:
            features_file = Path(self.db_features_file)
            paths_file = Path(self.db_paths_file)
        else:
            features_file = self.features_dir / "database_features.npy"
            paths_file = self.features_dir / "database_paths.pkl"

        self.database_features = np.load(features_file).astype('float32')
        with open(paths_file, 'rb') as f:
            self.database_paths = pickle.load(f)

        print(f"Database features shape: {self.database_features.shape}")

        # Build FAISS index (using Inner Product for cosine similarity with normalized vectors)
        dimension = self.database_features.shape[1]
        print(f"Building FAISS index with dimension {dimension}...")

        num_vectors = len(self.database_paths)
        if num_vectors == 0:
            raise ValueError(f"Empty database paths loaded from {paths_file}")

        # Use IVF index for large datasets; fall back to FlatIP for small samples.
        if num_vectors < 10_000:
            self.index = faiss.IndexFlatIP(dimension)
            self.index.add(self.database_features)
        else:
            nlist = min(4096, max(1, num_vectors // 100))  # number of clusters
            quantizer = faiss.IndexFlatIP(dimension)
            self.index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)

            # Train and add vectors
            print("Training index...")
            self.index.train(self.database_features)
            print("Adding vectors...")
            self.index.add(self.database_features)

            # Set search parameters
            self.index.nprobe = min(128, nlist)  # number of clusters to search

        print(f"Index built with {self.index.ntotal} vectors")

    def search(self, query_features, top_k=10):
        """
        搜索最相似的图像

        Args:
            query_features: (n_queries, dim) 查询特征向量
            top_k: 返回前K个结果

        Returns:
            distances: (n_queries, top_k) 相似度分数
            indices: (n_queries, top_k) 数据库索引
            paths: list of list of paths
        """
        if self.index is None:
            raise RuntimeError("FAISS index is not built. Call build_index() first.")

        top_k = int(top_k)
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        # Avoid FAISS returning -1 indices when top_k > ntotal (common in small/sampled DB).
        top_k = min(top_k, int(self.index.ntotal))

        query_features = query_features.astype('float32')
        distances, indices = self.index.search(query_features, top_k)

        # Convert indices to paths
        paths = []
        for idx_row in indices:
            row_paths = [self.database_paths[int(i)] for i in idx_row]
            paths.append(row_paths)

        return distances, indices, paths


def load_query_features(features_dir):
    """加载查询图像特征"""
    features_dir = Path(features_dir)
    features_file = features_dir / "query_features.npy"
    paths_file = features_dir / "query_paths.pkl"

    features = np.load(features_file)
    with open(paths_file, 'rb') as f:
        paths = pickle.load(f)

    return features, paths


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--features_dir", default="/data/mdl/baseline/features")
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--database_sample_size", type=int, default=50000,
                        help="Use sampled database features (None for full database)")
    args = parser.parse_args()

    # 确定数据库特征文件
    features_dir = Path(args.features_dir)
    if args.database_sample_size:
        db_features_file = features_dir / f"database_features_sampled_{args.database_sample_size}.npy"
        db_paths_file = features_dir / f"database_paths_sampled_{args.database_sample_size}.pkl"
    else:
        db_features_file = features_dir / "database_features.npy"
        db_paths_file = features_dir / "database_paths.pkl"

    # Build index
    retriever = VectorRetriever(args.features_dir,
                                db_features_file=str(db_features_file),
                                db_paths_file=str(db_paths_file))
    retriever.build_index()

    # Load query features
    query_features, query_paths = load_query_features(args.features_dir)
    print(f"Query features shape: {query_features.shape}")

    # Search
    distances, indices, candidate_paths = retriever.search(query_features, top_k=args.top_k)

    # Show example results
    print("\nExample results for first query:")
    print(f"Query: {query_paths[0]}")
    print(f"Top {args.top_k} candidates:")
    for i, (dist, path) in enumerate(zip(distances[0], candidate_paths[0])):
        print(f"  {i+1}. Score: {dist:.4f}, Path: {path}")
