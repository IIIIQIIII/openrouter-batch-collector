"""
Select top 5000 Kaggle datasets via Kaggle API.

Strategy:
- Pull datasets from Kaggle API using multiple sort orders
  (downloadCount, voteCount, hottest) with deep pagination
- Filter: CSV file type, < 100MB, usability >= 0.5
- Deduplicate and rank by composite quality score
- Output: data/top5000_datasets.json

Requires KAGGLE_KEY environment variable (Kaggle API token).

Usage:
    cd openrouter-batch-collector

    # Generate top 5000 (default)
    uv run python scripts/select_datasets.py

    # Custom count
    uv run python scripts/select_datasets.py --count 1000

    # Custom max size (MB)
    uv run python scripts/select_datasets.py --max-size 50
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import httpx
import pandas as pd
from rich.console import Console
from rich.table import Table

# Load .env
env_file = Path(__file__).parent.parent / ".env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip())

console = Console()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def kaggle_api_get(endpoint: str, params: dict | None = None) -> list | dict | None:
    """Call Kaggle API with KGAT token auth."""
    kaggle_key = os.environ.get("KAGGLE_KEY", "")
    if not kaggle_key:
        console.print("[red]KAGGLE_KEY not set. Set it in .env or environment.[/]")
        sys.exit(1)

    headers = {"Authorization": f"Bearer {kaggle_key}"}
    url = f"https://www.kaggle.com/api/v1/{endpoint}"
    try:
        resp = httpx.get(url, headers=headers, params=params, timeout=30)
        if resp.status_code == 200:
            return resp.json()
        console.print(f"  [yellow]API {resp.status_code} for {endpoint}[/]")
    except Exception as e:
        console.print(f"  [yellow]API error: {e}[/]")
    return None


def collect_datasets(
    target: int = 5000,
    max_size_mb: int = 100,
) -> list[dict]:
    """Collect datasets from Kaggle API using multiple sort orders with deep pagination."""
    console.print(f"[bold cyan]Collecting datasets from Kaggle API (target: {target})...[/]")

    all_datasets: list[dict] = []
    seen_slugs: set[str] = set()

    max_size_bytes = max_size_mb * 1024 * 1024

    # Multiple sort orders to maximize coverage
    sort_options = ["downloadCount", "voteCount", "hottest"]

    # Calculate pages needed per sort order (with buffer for dedup)
    # Each page = 20 results, we want ~2x target across all sorts
    pages_per_sort = max((target * 2) // (len(sort_options) * 20) + 1, 50)

    for sort_by in sort_options:
        sort_count_before = len(all_datasets)
        empty_streak = 0

        for page in range(1, pages_per_sort + 1):
            data = kaggle_api_get(
                "datasets/list",
                params={
                    "sortBy": sort_by,
                    "fileType": "csv",
                    "maxSize": max_size_bytes,
                    "page": page,
                    "pageSize": 20,
                },
            )

            if not data:
                empty_streak += 1
                if empty_streak >= 3:
                    break
                time.sleep(1)
                continue

            empty_streak = 0
            new_in_page = 0

            for ds in data:
                # Extract slug
                ref = ds.get("ref", "")
                if "/" in ref:
                    slug = ref
                else:
                    owner = ds.get("ownerRef", ds.get("creatorName", ""))
                    ds_ref = ds.get("ref", ds.get("datasetSlug", ""))
                    slug = f"{owner}/{ds_ref}"

                if slug in seen_slugs or not slug or slug == "/":
                    continue
                seen_slugs.add(slug)
                new_in_page += 1

                size_bytes = ds.get("totalBytes", 0) or 0
                size_mb = size_bytes / (1024 * 1024)

                all_datasets.append({
                    "slug": slug,
                    "title": ds.get("title", ""),
                    "description": ds.get("subtitle", ds.get("description", "")),
                    "size_mb": round(size_mb, 2),
                    "total_downloads": ds.get("downloadCount", 0),
                    "total_votes": ds.get("voteCount", 0),
                    "total_views": ds.get("viewCount", 0),
                    "total_kernels": ds.get("kernelCount", 0),
                    "tags": [t.get("name", "") for t in ds.get("tags", [])],
                    "file_types": ["csv"],
                    "last_updated": ds.get("lastUpdated", ""),
                    "usability_rating": ds.get("usabilityRating", 0),
                })

            if len(data) < 20:
                # Last page
                break

            # Progress update every 50 pages
            if page % 50 == 0:
                console.print(
                    f"  [{sort_by}] page {page}/{pages_per_sort}, "
                    f"total unique: {len(all_datasets)}"
                )

            time.sleep(0.2)  # rate limit

        sort_new = len(all_datasets) - sort_count_before
        console.print(
            f"  [green]{sort_by}:[/] +{sort_new} new "
            f"(total unique: {len(all_datasets)})"
        )

        # Early exit if we have enough
        if len(all_datasets) >= target * 2:
            console.print(f"  [green]Reached {len(all_datasets)} datasets, sufficient for target {target}[/]")
            break

    console.print(f"\n[bold]Total collected: {len(all_datasets)} unique datasets[/]")
    return all_datasets


def rank_and_select(datasets: list[dict], target: int = 5000) -> list[dict]:
    """Rank datasets by composite quality score and select top N."""
    console.print(f"\n[bold cyan]Ranking and selecting top {target}...[/]")

    df = pd.DataFrame(datasets)

    # Filter: usability >= 0.5, size between 0.01 MB and 100 MB
    before = len(df)
    df = df[df["usability_rating"] >= 0.5]
    df = df[(df["size_mb"] >= 0.01) & (df["size_mb"] <= 100)]
    console.print(f"  After quality filter: {len(df)} (removed {before - len(df)})")

    if len(df) == 0:
        console.print("[red]No datasets passed filters![/]")
        return []

    # Composite quality score
    df["quality_score"] = (
        df["total_downloads"].rank(pct=True) * 0.30
        + df["total_votes"].rank(pct=True) * 0.25
        + df["total_kernels"].rank(pct=True) * 0.30
        + df["usability_rating"].rank(pct=True) * 0.15
    )

    df = df.sort_values("quality_score", ascending=False).head(target)

    # Drop the score column for output, add rank
    result = df.drop(columns=["quality_score"]).to_dict(orient="records")
    console.print(f"  Selected: {len(result)} datasets")

    return result


def save_results(datasets: list[dict], output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(datasets, f, indent=2, ensure_ascii=False, default=str)
    size_kb = output_file.stat().st_size / 1024
    console.print(f"[bold green]Saved to {output_file} ({size_kb:.1f} KB)[/]")


def show_summary(datasets: list[dict]) -> None:
    table = Table(title=f"Top {len(datasets)} Kaggle Datasets")
    table.add_column("#", justify="right", style="dim", width=5)
    table.add_column("Slug", style="cyan", max_width=45)
    table.add_column("Size(MB)", justify="right", width=10)
    table.add_column("Downloads", justify="right", width=12)
    table.add_column("Kernels", justify="right", width=10)
    table.add_column("Votes", justify="right", width=10)

    for i, ds in enumerate(datasets[:30], 1):
        table.add_row(
            str(i),
            ds["slug"],
            f"{ds['size_mb']:.1f}",
            f"{ds['total_downloads']:,}",
            f"{ds['total_kernels']:,}",
            f"{ds['total_votes']:,}",
        )

    if len(datasets) > 30:
        table.add_row("...", f"({len(datasets) - 30} more)", "", "", "", "")

    console.print(table)

    # Quick stats
    sizes = [d["size_mb"] for d in datasets]
    downloads = [d["total_downloads"] for d in datasets]
    console.print(f"\n[bold]Stats:[/]")
    console.print(f"  Size: {min(sizes):.2f} - {max(sizes):.1f} MB (median: {sorted(sizes)[len(sizes)//2]:.1f} MB)")
    console.print(f"  Downloads: {min(downloads):,} - {max(downloads):,} (median: {sorted(downloads)[len(downloads)//2]:,})")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Select top Kaggle datasets via API")
    parser.add_argument("--count", type=int, default=5000, help="Number of datasets to select (default: 5000)")
    parser.add_argument("--max-size", type=int, default=100, help="Max dataset size in MB (default: 100)")
    parser.add_argument("--output", type=str, default=None, help="Output file path")
    args = parser.parse_args()

    output_file = Path(args.output) if args.output else (
        PROJECT_ROOT / "data" / f"top{args.count}_datasets.json"
    )

    # Collect from API
    raw_datasets = collect_datasets(target=args.count, max_size_mb=args.max_size)

    # Rank and select
    selected = rank_and_select(raw_datasets, target=args.count)

    if not selected:
        console.print("[red]No datasets selected. Check KAGGLE_KEY and try again.[/]")
        sys.exit(1)

    # Save and display
    save_results(selected, output_file)
    show_summary(selected)


if __name__ == "__main__":
    main()
