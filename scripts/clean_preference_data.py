"""Clean step-level preference data collected from MCTS.

Addresses two data-quality issues found in raw MCTS output:

  Issue 2 (weak signal): preferred_q - dispreferred_q too small (or equal).
      Such pairs carry almost no DPO gradient and act as noise.
      -> Filtered out when the Q-gap is below --min_q_gap.

  Issue 1 (F1-induced wrong direction): for finish-vs-finish pairs whose
      answers are essentially the same wording (one is a token-subset of the
      other, e.g. "Upper East Region" vs "X is part of the Upper East Region"),
      the F1 reward picks the verbose one as "preferred" even though it is not
      a genuinely better action.
      -> Such "verbose-superset" pairs are dropped (or kept with --keep_verbose).

Usage:
    python scripts/clean_preference_data.py \
        --input data/mcts_output/preference_data.jsonl \
        --output data/mcts_output/preference_data_clean.jsonl \
        --min_q_gap 0.2
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from environments.hotpotqa_env import normalize_answer

ACTION_PREFIXES = ("search[", "click[", "finish[")


def parse_action(action: str):
    """Return (action_type, inner_content) for a 'type[content]' string."""
    action = action.strip()
    for prefix in ACTION_PREFIXES:
        if action.startswith(prefix) and action.endswith("]"):
            return prefix[:-1], action[len(prefix):-1].strip()
    return "other", action


def is_verbose_superset(preferred: str, dispreferred: str) -> bool:
    """Detect a finish-vs-finish pair that only differs by wording length.

    Returns True when both actions are `finish[...]` and the token set of one
    answer is a subset of the other's (after normalization). These pairs are
    artifacts of the F1 reward favoring longer, question-restating answers
    rather than genuinely better decisions.
    """
    p_type, p_content = parse_action(preferred)
    d_type, d_content = parse_action(dispreferred)

    if p_type != "finish" or d_type != "finish":
        return False

    p_tokens = set(normalize_answer(p_content).split())
    d_tokens = set(normalize_answer(d_content).split())

    if not p_tokens or not d_tokens:
        return False

    # One answer's tokens fully contained in the other -> same meaning, different length.
    return p_tokens.issubset(d_tokens) or d_tokens.issubset(p_tokens)


def clean(
    input_path: str,
    output_path: str,
    min_q_gap: float = 0.2,
    keep_verbose: bool = False,
):
    rows = []
    with open(input_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    total = len(rows)
    kept = []
    dropped_gap = []
    dropped_verbose = []

    for row in rows:
        pq = row.get("preferred_q", 0.0)
        dq = row.get("dispreferred_q", 0.0)
        gap = pq - dq

        # Issue 2: weak / non-positive signal.
        if gap < min_q_gap:
            dropped_gap.append(row)
            continue

        # Issue 1: verbose-superset finish pair.
        if not keep_verbose and is_verbose_superset(
            row.get("preferred_action", ""), row.get("dispreferred_action", "")
        ):
            dropped_verbose.append(row)
            continue

        kept.append(row)

    # Write cleaned data.
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Stats.
    multi_step = sum(1 for r in kept if r.get("step", 0) >= 1)
    gaps = [r["preferred_q"] - r["dispreferred_q"] for r in kept]
    avg_gap = sum(gaps) / len(gaps) if gaps else 0.0

    print("=" * 60)
    print("Preference Data Cleaning Report")
    print("=" * 60)
    print(f"  Input:               {input_path}")
    print(f"  Output:              {output_path}")
    print(f"  min_q_gap:           {min_q_gap}")
    print(f"  keep_verbose:        {keep_verbose}")
    print("-" * 60)
    print(f"  Total input pairs:   {total}")
    print(f"  Dropped (Q-gap):     {len(dropped_gap)}")
    print(f"  Dropped (verbose):   {len(dropped_verbose)}")
    print(f"  Kept pairs:          {len(kept)}")
    print("-" * 60)
    print(f"  Kept avg Q-gap:      {avg_gap:.3f}")
    print(f"  Kept multi-step:     {multi_step} (step>=1)")
    print("=" * 60)

    # Save a small report alongside the output.
    report_path = out.parent / "cleaning_report.json"
    with open(report_path, "w") as f:
        json.dump(
            {
                "input": str(input_path),
                "output": str(output_path),
                "min_q_gap": min_q_gap,
                "keep_verbose": keep_verbose,
                "total_input": total,
                "dropped_q_gap": len(dropped_gap),
                "dropped_verbose": len(dropped_verbose),
                "kept": len(kept),
                "kept_avg_q_gap": avg_gap,
                "kept_multi_step": multi_step,
            },
            f,
            indent=2,
        )
    print(f"Report saved to {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Clean MCTS preference data")
    parser.add_argument(
        "--input",
        default="data/mcts_output/preference_data.jsonl",
        help="Path to raw preference data JSONL",
    )
    parser.add_argument(
        "--output",
        default="data/mcts_output/preference_data_clean.jsonl",
        help="Path to write cleaned JSONL",
    )
    parser.add_argument(
        "--min_q_gap",
        type=float,
        default=0.2,
        help="Minimum preferred_q - dispreferred_q to keep a pair",
    )
    parser.add_argument(
        "--keep_verbose",
        action="store_true",
        help="Keep verbose-superset finish pairs instead of dropping them",
    )
    args = parser.parse_args()

    clean(args.input, args.output, args.min_q_gap, args.keep_verbose)


if __name__ == "__main__":
    main()
