"""
Generate per-query HTML visualizations from an existing evaluation run.

This avoids re-running expensive VLM inference: it only needs
`results_*.json` (predictions) + `candidates_topK.pkl` (stage-1 retrieval).
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List

# Ensure `src/` is importable when executed as a script.
import sys

sys.path.insert(0, str(Path(__file__).parent))

from evaluation import find_positive_matches
from visualization import write_index_html, write_query_html


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _infer_candidates_path(results_json: Path, top_k: int) -> Path:
    return results_json.parent / f"candidates_top{top_k}.pkl"


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize VPR results (HTML)")
    parser.add_argument(
        "--results_json",
        required=True,
        help="Path to results_*.json produced by src/run_evaluation.py",
    )
    parser.add_argument(
        "--candidates_pkl",
        default=None,
        help="Optional path to candidates_topK.pkl (default: infer from results_json dir + top_k)",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Output directory for HTML (default: <results_json_dir>/vis_<results_json_stem>)",
    )
    parser.add_argument(
        "--threshold_meters",
        type=float,
        default=25.0,
        help="Positive match threshold in meters (default: 25.0)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only visualize first N queries (default: all)",
    )
    args = parser.parse_args()

    results_json = Path(args.results_json)
    data = _load_json(results_json)

    results: List[Dict[str, Any]] = data.get("results", [])
    if not results:
        raise ValueError(f"No 'results' field found (or it's empty): {results_json}")

    config = data.get("config", {}) or {}
    top_k = config.get("top_k", None)
    if args.candidates_pkl:
        candidates_pkl = Path(args.candidates_pkl)
    else:
        if config.get("candidates_file"):
            candidates_pkl = Path(config["candidates_file"])
        elif top_k is None:
            raise ValueError(
                "Cannot infer candidates file: results JSON has no config.top_k, "
                "please pass --candidates_pkl explicitly."
            )
        else:
            candidates_pkl = _infer_candidates_path(results_json, int(top_k))

    with open(candidates_pkl, "rb") as f:
        all_candidates = pickle.load(f)

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = results_json.parent / f"vis_{results_json.stem}"
    output_dir.mkdir(parents=True, exist_ok=True)

    threshold_meters = float(args.threshold_meters)

    items = []
    for fallback_idx, r in enumerate(results):
        if args.limit is not None and len(items) >= int(args.limit):
            break
        qidx = r.get("query_idx", fallback_idx)
        qidx = int(qidx)
        query_path = r.get("query_path", None)
        if not query_path:
            continue

        if not (0 <= qidx < len(all_candidates)):
            continue

        candidates = all_candidates[qidx]
        prediction = int(r.get("prediction", 0))
        retrieval_scores = r.get("retrieval_scores", None)
        error = r.get("error", None)

        positive_matches = find_positive_matches(
            query_path=query_path,
            candidate_paths=candidates,
            threshold_meters=threshold_meters,
        )

        vis_path = write_query_html(
            output_dir=output_dir,
            query_idx=qidx,
            query_path=query_path,
            candidate_paths=candidates,
            retrieval_scores=retrieval_scores,
            prediction=prediction,
            positive_matches=positive_matches,
            threshold_meters=threshold_meters,
            error=error,
        )

        positive_indices = {int(m["index"]) for m in positive_matches if "index" in m}
        items.append(
            {
                "query_idx": qidx,
                "query_path": query_path,
                "vis_path": str(vis_path),
                "prediction": prediction,
                "is_correct": prediction in positive_indices,
                "num_positives_in_topk": len(positive_indices),
            }
        )

    index_path = write_index_html(
        output_dir=output_dir,
        run_title=f"VPR Visualization from {results_json.name}",
        items=items,
    )

    print(f"Wrote: {index_path}")


if __name__ == "__main__":
    main()
