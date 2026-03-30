"""
Multi-account OpenRouter batch data collector.

Processes datasets in parallel across N OpenRouter accounts.
Accounts are loaded from accounts.json (not hardcoded).

Usage:
    cd openrouter-batch-collector
    uv run python scripts/batch_collect.py --datasets data/datasets.json

    # Resume from offset
    uv run python scripts/batch_collect.py --datasets data/datasets.json --offset 9

    # Limit count
    uv run python scripts/batch_collect.py --datasets data/datasets.json --count 18

    # Force reprocess completed
    uv run python scripts/batch_collect.py --datasets data/datasets.json --force

    # Custom model
    uv run python scripts/batch_collect.py --datasets data/datasets.json --model minimax/minimax-m2.7

    # Custom concurrency per account
    uv run python scripts/batch_collect.py --datasets data/datasets.json --per-account 3
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel

# Load .env
env_file = Path(__file__).parent.parent / ".env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip())

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from open_agent_sdk.agent_loop import AgentLoop
from open_agent_sdk.collector import TrajectoryCollector

console = Console()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ACCOUNTS_FILE = PROJECT_ROOT / "accounts.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "test_data"
DEFAULT_DATASETS_DIR = PROJECT_ROOT / "data" / "datasets"


def load_accounts(accounts_file: Path | None = None) -> list[dict]:
    """Load accounts from accounts.json.

    Format:
    [
        {"name": "account1", "api_key": "sk-or-v1-..."},
        {"name": "account2", "api_key": "sk-or-v1-..."},
        ...
    ]

    Falls back to OPENROUTER_API_KEY env var if no accounts file.
    """
    path = accounts_file or DEFAULT_ACCOUNTS_FILE
    if path.exists():
        with open(path) as f:
            accounts = json.load(f)
        if not accounts:
            raise ValueError(f"accounts.json is empty: {path}")
        # Validate
        for i, acc in enumerate(accounts):
            if "api_key" not in acc:
                raise ValueError(f"Account #{i+1} missing 'api_key' field")
            if "name" not in acc:
                acc["name"] = f"account{i+1}"
        console.print(f"[green]Loaded {len(accounts)} accounts from {path}[/]")
        return accounts

    # Fallback: single account from env
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError(
            "No accounts.json found and OPENROUTER_API_KEY not set.\n"
            "Create accounts.json (see accounts.example.json) or set OPENROUTER_API_KEY in .env"
        )
    console.print("[yellow]No accounts.json found, using OPENROUTER_API_KEY from .env (single account)[/]")
    return [{"name": "default", "api_key": api_key}]


def build_user_prompt(dataset_title: str, dataset_desc: str) -> str:
    return f"""\
You are a data science beginner who works at a company.
Your manager asked you to look at a dataset but you have NO coding skills.
You communicate in natural, casual language.

Your behavior:
- Ask questions about the data in plain language
- You are curious about patterns, trends, and insights
- You may ask follow-up questions based on what the analyst tells you
- You can request visualizations ("Can you show me a chart of ...?")
- You should NOT write or suggest any code
- Keep each message concise (2-3 sentences)
- Output ONLY your question text, nothing else

Dataset info:
- Name: {dataset_title}
- Description: {dataset_desc}
"""


def build_analyst_prompt(dataset_dir: Path, workspace_dir: Path) -> str:
    return f"""\
You are acting as a professional Data Analyst helping a non-technical user \
explore and analyze a Kaggle dataset.

Your responsibilities:
- Load and explore the dataset using pandas and other Python data analysis libraries
- Answer the user's questions with clear, non-technical explanations
- Generate visualizations (matplotlib/seaborn) saved as PNG files when helpful
- Write analysis code in Python, execute it, and present results
- Provide statistical insights, trends, and patterns

Working context:
- The dataset files are located in: {dataset_dir}
- Save any output files (plots, reports) to: {workspace_dir}
- The user is a beginner — explain everything in simple terms
- Always show your work: run code, show outputs, then explain

Python environment:
- CRITICAL: Always use `uv run python` to run Python scripts — NEVER bare `python` or `python3`
- Available libraries: pandas, numpy, matplotlib, seaborn, scipy, scikit-learn
- If you need to install packages, use: `uv pip install package_name`
- CRITICAL: When creating plots with matplotlib, ALWAYS use plt.savefig() to save to {workspace_dir}
- CRITICAL: NEVER use plt.show() - it will try to display plots interactively which is not supported
- Example: plt.savefig('{workspace_dir}/plot.png'); plt.close()

IMPORTANT: Do NOT use the Read tool on image/video files (PNG, JPG, JPEG, GIF, MP4, etc.). \
You can generate plots and save them, but never read them back. The model you're running on \
does not support vision/multimodal input.
"""


REVIEWER_SYSTEM_PROMPT = """\
You are a data science reviewer evaluating an analysis conversation.

You will receive the full conversation between a user and a data analyst.
Determine: **Did the analyst successfully perform data analysis?**

Evaluation criteria:
1. Did the analyst load data, run code, and produce outputs from ACTUAL data?
2. Did the analyst respond to user questions with data-backed insights?
3. Did the analyst find and explain real patterns or trends?
4. Are the statistics and findings derived from actual tool execution results (not fabricated)?

PASS if: The analyst successfully conducted data analysis with real computed results.
FAIL if:
- No meaningful analysis was performed
- The analyst fabricated statistics without running code
- Repeated tool execution failures

Output ONLY a JSON object (no markdown, no extra text):
{
  "verdict": "PASS",
  "score": 0.85,
  "reason": "One-sentence overall assessment",
  "should_continue": true
}

Set should_continue to true for the first 3 turns to encourage deeper exploration.
Set should_continue to false ONLY if:
- At least 3 turns have been completed AND the conversation reached a natural conclusion
- Analysis quality is poor (score < 0.5)
"""


def extract_user_question(response: str) -> str | None:
    text = re.sub(r'<[^>]+>', '', response).strip()
    text = re.sub(r'```\w*\n?', '', text).strip()
    return text if text else None


def extract_review_verdict(response: str) -> dict[str, Any]:
    default = {
        "verdict": "UNKNOWN", "score": 0.0,
        "reason": "Failed to parse review", "should_continue": False
    }
    patterns = [
        r'```(?:json)?\s*(\{[^`]*"verdict"[^`]*\})\s*```',
        r'(\{[^{}]*"verdict"[^{}]*\})',
    ]
    for pat in patterns:
        match = re.search(pat, response, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(1))
                return {
                    "verdict": data.get("verdict", "UNKNOWN"),
                    "score": float(data.get("score", 0.0)),
                    "reason": data.get("reason", ""),
                    "should_continue": data.get("should_continue", True),
                }
            except (json.JSONDecodeError, ValueError):
                continue
    return default


def find_csv_file(dataset_dir: Path) -> str:
    """Find the first CSV file in dataset directory (including subdirectories)."""
    csv_files = list(dataset_dir.glob("**/*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {dataset_dir}")
    return csv_files[0].name


def get_completed_datasets(output_dir: Path) -> set[str]:
    """Get list of datasets with PASS verdict."""
    completed = set()
    if not output_dir.exists():
        return completed

    for account_dir in output_dir.glob("*"):
        if not account_dir.is_dir():
            continue
        for dataset_dir in account_dir.iterdir():
            if not dataset_dir.is_dir():
                continue

            log_file = dataset_dir / "collected_data" / "conversation_log.json"
            if not log_file.exists():
                continue

            try:
                with open(log_file) as f:
                    log_data = json.load(f)

                if log_data.get("final_verdict", {}).get("verdict") == "PASS":
                    completed.add(log_data["dataset"]["slug"])
            except Exception:
                continue

    return completed


async def run_single_dataset(
    api_key: str,
    account_name: str,
    dataset: dict,
    model: str,
    max_turns: int,
    reasoning: dict | None,
    provider: dict | None,
    output_base: Path,
    datasets_dir: Path,
) -> dict[str, Any]:
    """Run analysis pipeline for a single dataset."""

    dataset_slug = dataset["slug"]
    dataset_title = dataset.get("title", dataset_slug)
    dataset_desc = dataset.get("description", "")

    dataset_name = dataset_slug.replace("/", "_")
    dataset_dir = datasets_dir / dataset_name
    base_dir = output_base / account_name / dataset_name

    workspace_dir = base_dir / "workspace"
    output_dir = base_dir / "collected_data"

    workspace_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        if not dataset_dir.exists():
            raise FileNotFoundError(f"Dataset not available: {dataset_dir}")

        csv_file = find_csv_file(dataset_dir)

        user_prompt = build_user_prompt(dataset_title, dataset_desc)
        user_agent = AgentLoop(
            api_key=api_key,
            model=model,
            mode="xml",
            reasoning=reasoning,
            provider=provider,
            stream=False,
            system_prompt=user_prompt,
            tool_names=[],
        )

        analyst_collector = TrajectoryCollector(output_dir=str(output_dir))
        analyst_prompt = build_analyst_prompt(dataset_dir, workspace_dir)

        current_turn_tools: list[str] = []

        def on_tool_call(tool_name, tool_args):
            preview = json.dumps(tool_args)[:120]
            current_turn_tools.append(f"{tool_name}({preview})")

        def on_tool_result(tool_name, result):
            preview = result[:200].replace("\n", " ")
            current_turn_tools.append(f"  -> {preview}")

        analyst_agent = AgentLoop(
            api_key=api_key,
            model=model,
            mode="xml",
            reasoning=reasoning,
            provider=provider,
            stream=False,
            append_system_prompt=analyst_prompt,
            cwd=str(dataset_dir),
            tool_names=["Read", "Write", "Edit", "Bash", "Glob", "Grep"],
            collector=analyst_collector,
            on_tool_call=on_tool_call,
            on_tool_result=on_tool_result,
        )

        reviewer_agent = AgentLoop(
            api_key=api_key,
            model=model,
            mode="xml",
            reasoning=reasoning,
            provider=provider,
            stream=False,
            system_prompt=REVIEWER_SYSTEM_PROMPT,
            tool_names=[],
        )

        conversation_log = []
        verdict = {"verdict": "UNKNOWN", "score": 0.0, "reason": "No review", "should_continue": False}

        user_question = (
            f'Hey! I need to analyze this "{dataset_title}" dataset. '
            f'Can you help me understand what\'s in it and what insights we can find?'
        )

        for turn in range(1, max_turns + 1):
            current_turn_tools.clear()
            analyst_response = await analyst_agent.run(user_question)

            tool_summary = "\n".join(current_turn_tools) if current_turn_tools else "(no tools used)"
            conversation_log.append({
                "turn": turn,
                "user": user_question,
                "analyst": analyst_response,
                "tool_usage": tool_summary,
            })

            review_input = json.dumps(conversation_log, indent=2, ensure_ascii=False)
            review_response = await reviewer_agent.run(
                f"Evaluate this data analysis conversation:\n\n{review_input}"
            )
            verdict = extract_review_verdict(review_response)

            if not verdict.get("should_continue", True) or turn >= max_turns:
                break

            user_response = await user_agent.run(
                f"The data analyst just told you:\n\n{analyst_response}\n\n"
                f"Ask a natural follow-up question about the data."
            )
            user_question = extract_user_question(user_response)
            if not user_question:
                break

        analyst_agent.end_conversation()
        trajectory_file = analyst_collector.export_json()

        log_file = output_dir / "conversation_log.json"
        with open(log_file, "w") as f:
            json.dump({
                "account": account_name,
                "dataset": {"slug": dataset_slug, "title": dataset_title},
                "model": model,
                "reasoning": reasoning,
                "provider": provider,
                "max_turns": max_turns,
                "conversation": conversation_log,
                "final_verdict": verdict,
            }, f, indent=2, ensure_ascii=False)

        workspace_files = list(workspace_dir.glob("*.png"))

        status = "+" if verdict["verdict"] == "PASS" else "x"
        console.print(
            f"[{'green' if verdict['verdict'] == 'PASS' else 'yellow'}]{status}[/] "
            f"{account_name} {dataset_slug}: {verdict['verdict']} ({verdict['score']:.2f}, {len(workspace_files)} files)"
        )

        return {
            "account": account_name,
            "dataset_slug": dataset_slug,
            "dataset_title": dataset_title,
            "success": True,
            "verdict": verdict["verdict"],
            "score": verdict["score"],
            "turns": len(conversation_log),
            "workspace_files": len(workspace_files),
            "trajectory_file": str(trajectory_file),
            "log_file": str(log_file),
        }

    except Exception as e:
        console.print(f"[red]x[/] {account_name} {dataset_slug}: {str(e)[:80]}")
        return {
            "account": account_name,
            "dataset_slug": dataset_slug,
            "dataset_title": dataset.get("title", ""),
            "success": False,
            "error": str(e),
        }


async def process_batch(
    datasets: list[dict],
    accounts: list[dict],
    batch_num: int,
    total_batches: int,
    per_account: int,
    model: str,
    max_turns: int,
    reasoning: dict | None,
    provider: dict | None,
    output_base: Path,
    datasets_dir: Path,
):
    """Process one batch of datasets distributed across accounts."""
    batch_size = len(accounts) * per_account

    console.print(f"\n[bold cyan]{'=' * 70}[/]")
    console.print(f"[bold cyan]Batch {batch_num}/{total_batches} - Processing {len(datasets)} datasets[/]")
    console.print(f"[bold cyan]{'=' * 70}[/]")

    # Distribute datasets across accounts round-robin
    tasks = []
    for i, ds in enumerate(datasets):
        account = accounts[i % len(accounts)]
        task = run_single_dataset(
            api_key=account["api_key"],
            account_name=account["name"],
            dataset=ds,
            model=model,
            max_turns=max_turns,
            reasoning=reasoning,
            provider=provider,
            output_base=output_base,
            datasets_dir=datasets_dir,
        )
        tasks.append(task)

    console.print(f"\n[yellow]Starting {len(tasks)} parallel analyses ({len(accounts)} accounts)...[/]\n")
    results = await asyncio.gather(*tasks, return_exceptions=True)

    return [r for r in results if isinstance(r, dict)]


async def main():
    import argparse
    parser = argparse.ArgumentParser(description="Multi-account OpenRouter batch data collector")
    parser.add_argument("--datasets", type=str, required=True, help="Path to datasets JSON file")
    parser.add_argument("--accounts", type=str, default=None, help="Path to accounts.json (default: ./accounts.json)")
    parser.add_argument("--output", type=str, default=None, help="Output directory (default: ./test_data)")
    parser.add_argument("--datasets-dir", type=str, default=None, help="Directory containing dataset folders")
    parser.add_argument("--model", type=str, default=None, help="Model to use (default: from .env or kimi-k2.5)")
    parser.add_argument("--max-turns", type=int, default=5, help="Max conversation turns (default: 5)")
    parser.add_argument("--per-account", type=int, default=3, help="Concurrent datasets per account (default: 3)")
    parser.add_argument("--offset", type=int, default=0, help="Start offset (default: 0)")
    parser.add_argument("--count", type=int, default=None, help="Number of datasets to process")
    parser.add_argument("--force", action="store_true", help="Reprocess completed datasets")
    parser.add_argument("--reasoning", type=str, default="low", help="Reasoning effort: low/medium/high/none (default: low)")
    parser.add_argument("--no-provider-sort", action="store_true", help="Disable throughput provider sorting")
    args = parser.parse_args()

    # Load accounts
    accounts_path = Path(args.accounts) if args.accounts else None
    accounts = load_accounts(accounts_path)

    # Model
    model = args.model or os.environ.get("MODEL", "moonshotai/kimi-k2.5")

    # Reasoning config
    reasoning = None if args.reasoning == "none" else {"effort": args.reasoning}

    # Provider config
    provider = None if args.no_provider_sort else {"sort": "throughput"}

    # Output dir
    output_base = Path(args.output) if args.output else DEFAULT_OUTPUT_DIR
    output_base.mkdir(parents=True, exist_ok=True)

    # Datasets dir
    datasets_dir = Path(args.datasets_dir) if args.datasets_dir else DEFAULT_DATASETS_DIR

    console.print(Panel.fit(
        f"[bold cyan]Batch Data Collection[/]\n\n"
        f"Model: {model}\n"
        f"Accounts: {len(accounts)}\n"
        f"Per account: {args.per_account}\n"
        f"Parallel per batch: {len(accounts) * args.per_account}\n"
        f"Reasoning: {args.reasoning}\n"
        f"Provider: {'sort=throughput' if provider else 'default'}\n"
        f"Output: {output_base}",
        title="Configuration"
    ))

    # Load datasets
    datasets_file = Path(args.datasets)
    if not datasets_file.exists():
        console.print(f"[red]Error: datasets file not found: {datasets_file}[/]")
        return

    with open(datasets_file) as f:
        all_datasets = json.load(f)

    # Filter completed
    if not args.force:
        completed = get_completed_datasets(output_base)
        if completed:
            console.print(f"[yellow]Found {len(completed)} completed datasets (skipping)[/]")
            all_datasets = [ds for ds in all_datasets if ds["slug"] not in completed]

    # Slice
    start = args.offset
    end = start + (args.count or len(all_datasets))
    datasets = all_datasets[start:end]

    if not datasets:
        console.print("[yellow]No datasets to process![/]")
        return

    console.print(f"[green]Processing {len(datasets)} datasets...[/]\n")

    # Process in batches
    batch_size = len(accounts) * args.per_account
    all_results = []
    num_batches = (len(datasets) + batch_size - 1) // batch_size

    for batch_num in range(num_batches):
        batch_start = batch_num * batch_size
        batch_end = min(batch_start + batch_size, len(datasets))
        batch_datasets = datasets[batch_start:batch_end]

        batch_results = await process_batch(
            datasets=batch_datasets,
            accounts=accounts,
            batch_num=batch_num + 1,
            total_batches=num_batches,
            per_account=args.per_account,
            model=model,
            max_turns=args.max_turns,
            reasoning=reasoning,
            provider=provider,
            output_base=output_base,
            datasets_dir=datasets_dir,
        )
        all_results.extend(batch_results)

        # Save progress
        summary_file = output_base / "progress_summary.json"
        with open(summary_file, "w") as f:
            json.dump({
                "model": model,
                "accounts": len(accounts),
                "batches_completed": batch_num + 1,
                "total_batches": num_batches,
                "results": all_results,
            }, f, indent=2)

    # Final summary
    console.print(f"\n[bold green]{'=' * 70}[/]")
    console.print(f"[bold green]All Batches Complete![/]")
    console.print(f"[bold green]{'=' * 70}[/]")

    total = len(all_results)
    passed = sum(1 for r in all_results if r.get("verdict") == "PASS")
    failed = total - passed

    console.print(f"\n[bold]Final Summary:[/]")
    console.print(f"  Total: {total}")
    if total > 0:
        console.print(f"  PASS: {passed} ({passed/total*100:.1f}%)")
        console.print(f"  FAIL: {failed} ({failed/total*100:.1f}%)")

    summary_file = output_base / "final_summary.json"
    with open(summary_file, "w") as f:
        json.dump({
            "model": model,
            "accounts": len(accounts),
            "total_datasets": total,
            "passed": passed,
            "failed": failed,
            "success_rate": passed / total if total > 0 else 0,
            "results": all_results,
        }, f, indent=2)

    console.print(f"\n[cyan]Summary saved to:[/] {summary_file}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted[/]")
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/]")
        import traceback
        traceback.print_exc()
