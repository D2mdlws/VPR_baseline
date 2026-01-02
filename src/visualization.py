"""
VPR Baseline: Visualization Helpers
将每个 query 的 top-k 检索结果 + VLM 选择结果输出为可浏览的 HTML。
"""

from __future__ import annotations

import hashlib
import html
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

def _hash_path(path: str) -> str:
    return hashlib.md5(str(Path(path).resolve()).encode("utf-8")).hexdigest()[:16]


def _ensure_thumbnail(
    output_dir: Path,
    image_path: str,
    *,
    asset_dir_name: str = "_assets",
    max_size: int = 512,
    quality: int = 85,
) -> str:
    """
    Create a downscaled JPEG thumbnail inside output_dir, and return a relative path.

    This makes the visualization portable:
    - You can `scp -r` the visualization dir to your laptop and open `index.html`.
    - Or serve it on the remote server via `python -m http.server` + SSH port-forwarding.
    """
    output_dir = Path(output_dir)
    asset_dir = output_dir / asset_dir_name
    asset_dir.mkdir(parents=True, exist_ok=True)

    key = _hash_path(image_path)
    out_path = asset_dir / f"{key}.jpg"
    if out_path.exists():
        return f"{asset_dir_name}/{out_path.name}"

    try:
        img = Image.open(image_path).convert("RGB")
        if max(img.size) > max_size:
            ratio = max_size / max(img.size)
            new_size = (max(1, int(img.size[0] * ratio)), max(1, int(img.size[1] * ratio)))
            img = img.resize(new_size, Image.LANCZOS)
    except Exception:
        img = Image.new("RGB", (max_size, max_size), (200, 200, 200))

    img.save(out_path, format="JPEG", quality=quality)
    return f"{asset_dir_name}/{out_path.name}"


def _candidate_css_class(idx: int, prediction: int, positive_indices: set[int]) -> str:
    classes = ["candidate"]
    if idx in positive_indices:
        classes.append("positive")
    if idx == prediction:
        classes.append("predicted")
    if idx == prediction and idx in positive_indices:
        classes.append("correct")
    return " ".join(classes)


def write_query_html(
    output_dir: Path,
    query_idx: int,
    query_path: str,
    candidate_paths: List[str],
    retrieval_scores: Optional[List[float]],
    prediction: int,
    positive_matches: List[Dict[str, Any]],
    threshold_meters: float,
    error: Optional[str] = None,
    *,
    max_image_size: int = 512,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    positive_index_set = {int(m["index"]) for m in positive_matches if "index" in m}
    positive_distance_by_index = {
        int(m["index"]): float(m.get("distance_m", 0.0)) for m in positive_matches if "index" in m
    }

    # Show distances for all candidates to help debug "looks correct but marked wrong" cases.
    try:
        from evaluation import get_image_location, calculate_utm_distance  # type: ignore
    except ModuleNotFoundError:
        from src.evaluation import get_image_location, calculate_utm_distance  # type: ignore

    query_loc = get_image_location(query_path)
    distance_by_index: Dict[int, float] = {}
    if query_loc is not None:
        for i, cand_path in enumerate(candidate_paths):
            cand_loc = get_image_location(cand_path)
            if cand_loc is None:
                continue
            distance_by_index[i] = float(calculate_utm_distance(query_loc, cand_loc))

    predicted_distance_m = distance_by_index.get(int(prediction))

    query_name = Path(query_path).name
    safe_query_name = html.escape(query_name)

    pred_ok = prediction in positive_index_set
    pred_badge = "CORRECT" if pred_ok else "WRONG"

    candidates_html = []
    for i, cand_path in enumerate(candidate_paths):
        cand_name = Path(cand_path).name
        css_class = _candidate_css_class(i, prediction, positive_index_set)
        score_html = ""
        if retrieval_scores is not None and i < len(retrieval_scores):
            score_html = f'<div class="score">score: {retrieval_scores[i]:.4f}</div>'

        dist_html = ""
        distance_m = positive_distance_by_index.get(i, distance_by_index.get(i))
        if distance_m is not None:
            dist_html = f'<div class="dist">dist: {distance_m:.2f} m</div>'

        positive_badge = '<span class="badge positive">positive</span>' if i in positive_index_set else ""
        predicted_badge = '<span class="badge predicted">pred</span>' if i == prediction else ""

        candidate_img = _ensure_thumbnail(output_dir, cand_path, max_size=max_image_size)
        candidates_html.append(
            "\n".join(
                [
                    f'<div class="{css_class}">',
                    f'  <div class="meta"><span class="idx">#{i + 1}</span> <span class="name">{html.escape(cand_name)}</span></div>',
                    f'  <img src="{html.escape(candidate_img)}" alt="candidate_{i + 1}"/>',
                    f'  <div class="badges">',
                    f"    {positive_badge}",
                    f"    {predicted_badge}",
                    f'  </div>',
                    f"  {score_html}",
                    f"  {dist_html}",
                    "</div>",
                ]
            )
        )

    error_html = ""
    if error:
        error_html = f'<div class="error"><b>VLM error:</b> {html.escape(error)}</div>'

    query_img = _ensure_thumbnail(output_dir, query_path, max_size=max_image_size)
    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>VPR query {query_idx:04d}</title>
  <style>
    body {{ font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, "Apple Color Emoji", "Segoe UI Emoji"; margin: 20px; }}
    a {{ color: #2563eb; text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .header {{ display: flex; gap: 16px; align-items: baseline; flex-wrap: wrap; }}
    .pill {{ padding: 4px 10px; border-radius: 999px; font-weight: 700; font-size: 12px; }}
    .pill.correct {{ background: #dcfce7; color: #166534; }}
    .pill.wrong {{ background: #fee2e2; color: #991b1b; }}
    .meta-block {{ margin-top: 6px; color: #374151; font-size: 13px; }}
    .error {{ margin-top: 10px; padding: 10px 12px; border-radius: 10px; background: #fff7ed; border: 1px solid #fed7aa; color: #9a3412; }}

    .query {{ margin-top: 14px; display: grid; grid-template-columns: 1fr; gap: 10px; }}
    .query img {{ max-width: 420px; width: 100%; height: auto; border-radius: 12px; border: 2px solid #e5e7eb; }}

    .grid {{ margin-top: 18px; display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 14px; }}
    .candidate {{ border: 2px solid #e5e7eb; border-radius: 12px; padding: 10px; background: white; }}
    .candidate img {{ width: 100%; height: auto; border-radius: 10px; }}
    .candidate .meta {{ display: flex; gap: 10px; align-items: baseline; margin-bottom: 8px; }}
    .candidate .idx {{ font-weight: 800; }}
    .candidate .name {{ font-size: 12px; color: #374151; word-break: break-all; }}
    .candidate .badges {{ margin-top: 8px; display: flex; gap: 8px; flex-wrap: wrap; }}
    .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 800; }}
    .badge.positive {{ background: #dcfce7; color: #166534; }}
    .badge.predicted {{ background: #dbeafe; color: #1d4ed8; }}

    .candidate.positive {{ border-color: #22c55e; }}
    .candidate.predicted {{ border-color: #3b82f6; }}
    .candidate.correct {{ box-shadow: 0 0 0 4px rgba(34, 197, 94, 0.25); }}
    .score, .dist {{ margin-top: 6px; font-size: 12px; color: #111827; }}
    .legend {{ margin-top: 14px; font-size: 12px; color: #374151; }}
    .legend code {{ background: #f3f4f6; padding: 2px 6px; border-radius: 8px; }}
  </style>
</head>
<body>
  <div class="header">
    <div><a href="index.html">← index</a></div>
    <h2 style="margin: 0;">Query {query_idx:04d}</h2>
    <span class="pill {'correct' if pred_ok else 'wrong'}">{pred_badge}</span>
  </div>

  <div class="meta-block">
    <div><b>query:</b> {safe_query_name}</div>
    <div><b>top_k:</b> {len(candidate_paths)} &nbsp; <b>prediction:</b> #{prediction + 1} &nbsp; <b>pred_dist:</b> {predicted_distance_m if predicted_distance_m is not None else 'N/A'} m &nbsp; <b>threshold:</b> {threshold_meters:.1f} m &nbsp; <b>positives_in_topk:</b> {len(positive_index_set)}</div>
  </div>

  {error_html}

  <div class="query">
    <div><b>Query image</b></div>
    <img src="{html.escape(query_img)}" alt="query" />
  </div>

  <div class="legend">
    Legend: green border = <code>positive</code>, blue border = <code>pred</code>, green glow = <code>pred &amp; positive</code>.
  </div>

  <div class="grid">
    {''.join(candidates_html)}
  </div>
</body>
</html>
"""

    out_path = output_dir / f"query_{query_idx:04d}.html"
    out_path.write_text(page, encoding="utf-8")
    return out_path


def write_index_html(output_dir: Path, run_title: str, items: List[Dict[str, Any]]) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for item in items:
        qidx = int(item["query_idx"])
        qpath = str(item.get("query_path", ""))
        qname = html.escape(Path(qpath).name)
        vis_path = Path(item["vis_path"]).name
        is_correct = bool(item.get("is_correct", False))
        positives = int(item.get("num_positives_in_topk", 0))
        prediction = int(item.get("prediction", 0)) + 1

        rows.append(
            "\n".join(
                [
                    f"<tr>",
                    f'  <td><a href="{html.escape(vis_path)}">Query {qidx:04d}</a></td>',
                    f"  <td>{qname}</td>",
                    f'  <td><span class="tag {"ok" if is_correct else "bad"}">{"correct" if is_correct else "wrong"}</span></td>',
                    f"  <td>#{prediction}</td>",
                    f"  <td>{positives}</td>",
                    f"</tr>",
                ]
            )
        )

    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(run_title)}</title>
  <style>
    body {{ font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial; margin: 20px; }}
    h2 {{ margin: 0 0 12px 0; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border-bottom: 1px solid #e5e7eb; text-align: left; padding: 10px 8px; font-size: 13px; }}
    th {{ font-size: 12px; color: #6b7280; text-transform: uppercase; letter-spacing: .04em; }}
    a {{ color: #2563eb; text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .tag {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-weight: 800; font-size: 11px; }}
    .tag.ok {{ background: #dcfce7; color: #166534; }}
    .tag.bad {{ background: #fee2e2; color: #991b1b; }}
    .sub {{ color: #374151; font-size: 12px; margin-bottom: 12px; }}
  </style>
</head>
<body>
  <h2>{html.escape(run_title)}</h2>
  <div class="sub">Click into each query to see: query image, top-k candidates, retrieval scores, positives (UTM distance ≤ threshold), and VLM prediction.</div>
  <table>
    <thead>
      <tr>
        <th>Query</th>
        <th>Filename</th>
        <th>VLM</th>
        <th>Pred</th>
        <th>Positives</th>
      </tr>
    </thead>
    <tbody>
      {''.join(rows)}
    </tbody>
  </table>
</body>
</html>
"""

    out_path = output_dir / "index.html"
    out_path.write_text(page, encoding="utf-8")
    return out_path
