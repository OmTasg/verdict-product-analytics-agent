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
    parser.add_argument(
        "--no-critic",
        action="store_true",
        help="Disable the adversarial statistical critic node.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Pause and ask a clarifying question when the prompt is genuinely ambiguous.",
    )
    parser.add_argument(
        "--thread",
        type=str,
        default=None,
        help="Optional session thread ID for multi-turn memory.",
    )
    args = parser.parse_args()

    result = run_investigation(
        args.question,
        max_steps=args.max_steps,
        thread_id=args.thread,
        enable_critic=not args.no_critic,
        auto_clarify=not args.interactive,
        save_trace=True,
    )
    if args.interactive and result.get("needs_clarification"):
        print(f"\nClarifying question: {result['clarifying_question']}")
        answer = input("Your clarification: ").strip()
        clarified_question = f"{args.question}\nUser clarification: {answer}"
        result = run_investigation(
            clarified_question,
            max_steps=args.max_steps,
            thread_id=args.thread,
            enable_critic=not args.no_critic,
            auto_clarify=True,
            save_trace=True,
        )
    print("\n=== Hypotheses ===")
    for h in result["hypotheses"]:
        print(f"- {h}")

    grounding_rate = result.get("grounding_report", {}).get("grounding_rate", 1.0)
    print(f"\nSteps executed: {result['step_count']} / {result['max_steps']}")
    print(f"Critic rounds: {result['critic_rounds']} | Grounding rate: {grounding_rate:.1%}")
    print(f"Trace saved to: {result['trace_path']}")
    if result["chart_paths"]:
        print("Charts:")
        for path in result["chart_paths"]:
            print(f"  - {path}")

    print("\n=== Final Memo ===\n")
    print(result["final_memo"])


if __name__ == "__main__":
    main()
