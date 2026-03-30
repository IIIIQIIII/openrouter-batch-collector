"""
Download Kaggle datasets from top5000_datasets.json.

Downloads datasets in parallel using kaggle CLI, with resume support
(skips already-downloaded datasets).

Requires:
- KAGGLE_KEY environment variable (Kaggle API token)
- kaggle CLI installed (pip install kaggle or uv pip install kaggle)

Usage:
    cd openrouter-batch-collector

    # Download all datasets from top5000
    uv run python scripts/download_datasets.py

    # Download specific count with offset
    uv run python scripts/download_datasets.py --count 100 --offset 0

    # Custom datasets file
    uv run python scripts/download_datasets.py --datasets data/top5000_datasets.json

    # Custom output directory
    uv run python scripts/download_datasets.py --output data/datasets

    # Parallel downloads
    uv run python scripts/download_datasets.py --concurrency 5

    # Verify only (no download, just check which are missing)
    uv run python scripts/download_datasets.py --verify
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from rich.console import Console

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


async def download_one(
    slug: str,
    output_dir: Path,
    kaggle_key: str,
    semaphore: asyncio.Semaphore,
) -> dict:
    """Download and unzip a single Kaggle dataset."""
    dataset_name = slug.replace("/", "_")
    dest = output_dir / dataset_name

    # Skip if already downloaded with files
    if dest.exists() and any(dest.iterdir()):
        return {"slug": slug, "status": "skipped", "reason": "already exists"}

    dest.mkdir(parents=True, exist_ok=True)

    env = {
        **os.environ,
        "KAGGLE_KEY": kaggle_key,
        "KAGGLE_API_TOKEN": kaggle_key,
    }

    async with semaphore:
        try:
            proc = await asyncio.create_subprocess_exec(
                "kaggle", "datasets", "download", slug,
                "-p", str(dest), "--unzip", "-q",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            stdout, stderr = await proc.communicate()

            if proc.returncode != 0:
                err = stderr.decode(errors="replace").strip()
                # Clean up empty directory on failure
                if dest.exists() and not any(dest.iterdir()):
                    dest.rmdir()
                return {"slug": slug, "status": "failed", "error": err[:200]}

            # Verify we got files
            files = list(dest.rglob("*"))
            file_count = sum(1 for f in files if f.is_file())

            if file_count == 0:
                return {"slug": slug, "status": "failed", "error": "No files after unzip"}

            total_size = sum(f.stat().st_size for f in files if f.is_file())
            size_mb = total_size / (1024 * 1024)

            return {
                "slug": slug,
                "status": "downloaded",
                "files": file_count,
                "size_mb": round(size_mb, 2),
            }

        except FileNotFoundError:
            return {
                "slug": slug,
                "status": "failed",
                "error": "kaggle CLI not found. Install: uv pip install kaggle",
            }
        except Exception as e:
            return {"slug": slug, "status": "failed", "error": str(e)[:200]}


async def main():
    import argparse
    parser = argparse.ArgumentParser(description="Download Kaggle datasets")
    parser.add_argument("--datasets", type=str, default=None,
                        help="Path to datasets JSON (default: data/top5000_datasets.json)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory (default: data/datasets)")
    parser.add_argument("--count", type=int, default=None,
                        help="Number of datasets to download")
    parser.add_argument("--offset", type=int, default=0,
                        help="Start offset (default: 0)")
    parser.add_argument("--concurrency", type=int, default=3,
                        help="Concurrent downloads (default: 3)")
    parser.add_argument("--verify", action="store_true",
                        help="Verify only — show which datasets are missing")
    args = parser.parse_args()

    kaggle_key = os.environ.get("KAGGLE_KEY", "")
    if not kaggle_key and not args.verify:
        console.print("[red]KAGGLE_KEY not set. Set it in .env or environment.[/]")
        sys.exit(1)

    # Find datasets file
    if args.datasets:
        datasets_file = Path(args.datasets)
    else:
        # Auto-detect: look for top*_datasets.json in data/
        data_dir = PROJECT_ROOT / "data"
        candidates = sorted(data_dir.glob("top*_datasets.json"))
        if not candidates:
            console.print("[red]No datasets file found in data/. Run select_datasets.py first.[/]")
            sys.exit(1)
        datasets_file = candidates[-1]  # latest/largest

    if not datasets_file.exists():
        console.print(f"[red]Datasets file not found: {datasets_file}[/]")
        sys.exit(1)

    with open(datasets_file) as f:
        all_datasets = json.load(f)

    # Slice
    start = args.offset
    end = start + (args.count or len(all_datasets))
    datasets = all_datasets[start:end]

    output_dir = Path(args.output) if args.output else (PROJECT_ROOT / "data" / "datasets")
    output_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"[bold cyan]Datasets file:[/] {datasets_file}")
    console.print(f"[bold cyan]Output dir:[/] {output_dir}")
    console.print(f"[bold cyan]Total to process:[/] {len(datasets)}")

    if args.verify:
        # Just check which are missing
        missing = []
        exists = []
        for ds in datasets:
            dataset_name = ds["slug"].replace("/", "_")
            dest = output_dir / dataset_name
            if dest.exists() and any(dest.iterdir()):
                exists.append(ds["slug"])
            else:
                missing.append(ds["slug"])

        console.print(f"\n[green]Already downloaded:[/] {len(exists)}")
        console.print(f"[yellow]Missing:[/] {len(missing)}")
        if missing and len(missing) <= 20:
            for slug in missing:
                console.print(f"  - {slug}")
        elif missing:
            for slug in missing[:10]:
                console.print(f"  - {slug}")
            console.print(f"  ... and {len(missing) - 10} more")
        return

    # Download
    semaphore = asyncio.Semaphore(args.concurrency)

    console.print(f"[bold cyan]Concurrency:[/] {args.concurrency}")
    console.print(f"\n[yellow]Starting downloads...[/]\n")

    tasks = [
        download_one(ds["slug"], output_dir, kaggle_key, semaphore)
        for ds in datasets
    ]
    results = await asyncio.gather(*tasks)

    # Summary
    downloaded = [r for r in results if r["status"] == "downloaded"]
    skipped = [r for r in results if r["status"] == "skipped"]
    failed = [r for r in results if r["status"] == "failed"]

    console.print(f"\n[bold]{'=' * 60}[/]")
    console.print(f"[bold]Download Summary[/]")
    console.print(f"[bold]{'=' * 60}[/]")
    console.print(f"  [green]Downloaded:[/] {len(downloaded)}")
    console.print(f"  [dim]Skipped (already exist):[/] {len(skipped)}")
    console.print(f"  [red]Failed:[/] {len(failed)}")

    if failed:
        console.print(f"\n[red]Failed datasets:[/]")
        for r in failed[:20]:
            console.print(f"  - {r['slug']}: {r.get('error', 'unknown')}")
        if len(failed) > 20:
            console.print(f"  ... and {len(failed) - 20} more")

    # Save results
    results_file = output_dir / "download_results.json"
    with open(results_file, "w") as f:
        json.dump({
            "total": len(results),
            "downloaded": len(downloaded),
            "skipped": len(skipped),
            "failed": len(failed),
            "results": results,
        }, f, indent=2)
    console.print(f"\n[cyan]Results saved to:[/] {results_file}")


if __name__ == "__main__":
    asyncio.run(main())
