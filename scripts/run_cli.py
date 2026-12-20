"""CLI entry point for running a product analytics investigation.

Usage:
    python scripts/run_cli.py "Analyze exp_checkout_srm and tell me if we should ship."
"""

from __future__ import annotations

import argparse

from analytics_agent.agent import run_investigation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Product Analytics Agent CLI.")
    parser.add_argument("question", help="Analytics question to investigate.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=10,
        help="Maximum investigation tool-call steps (default: 10).",
    )
    args = parser.parse_args()

    result = run_investigation(args.question, max_steps=args.max_steps, save_trace=True)
    print("\n=== Hypotheses ===")
    for h in result["hypotheses"]:
        print(f"- {h}")

    print(f"\nSteps executed: {result['step_count']} / {result['max_steps']}")
    print(f"Trace saved to: {result['trace_path']}")
    if result["chart_paths"]:
        print("Charts:")
        for path in result["chart_paths"]:
            print(f"  - {path}")

    print("\n=== Final Memo ===\n")
    print(result["final_memo"])


if __name__ == "__main__":
    main()
