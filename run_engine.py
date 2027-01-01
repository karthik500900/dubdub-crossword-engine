import json
import subprocess
import sys
from pathlib import Path
from datetime import date, timedelta

from news_fetcher import fetch_news_for_date
from grid_solver import build_grid
from player_agent import simulate_all_personas
from creator_agent import load_policy, generate_candidates, improve_creator

OUT_DIR = Path("output")
OUT_DIR.mkdir(exist_ok=True)


def get_dates() -> tuple[list[str], list[str]]:
    """Uses the 8 cached daily news datasets (5 training + 3 unseen final)."""
    all_8_days = [
        "2026-12-23", "2026-12-24", "2026-12-25", "2026-12-26", "2026-12-27",
        "2026-12-28", "2026-12-29", "2026-12-30",
    ]
    return all_8_days[:5], all_8_days[5:]



def create_valid_puzzle(puzzle_id: str, news_date: str, policy: dict) -> tuple[dict, list[dict]]:
    articles = fetch_news_for_date(news_date)
    for attempt in range(1, 6):
        candidates = generate_candidates(articles, news_date, policy)
        solved_grid = build_grid(candidates, policy["topic_quotas"])
        if solved_grid:
            plays = simulate_all_personas(solved_grid, articles)
            puzzle = {
                "puzzle_id": puzzle_id,
                "news_date": news_date,
                "grid": solved_grid["grid"],
                "words": solved_grid["words"],
                "plays": plays,
            }
            return puzzle, articles
        print(f"  [retry {attempt}/5] Re-sampling candidates for {news_date} grid fit...")
    raise RuntimeError(f"Could not construct 8-word connected grid for {news_date}")


def main():
    # Reset policy fresh at the start of a full run
    policy_file = Path("creator_policy.json")
    if policy_file.exists():
        policy_file.unlink()
    policy = load_policy()

    train_dates, final_dates = get_dates()
    improvement_logs = []

    print("=== PHASE 1: 5 SELF-IMPROVEMENT ROUNDS ===")
    for idx, d in enumerate(train_dates, 1):
        print(f"\n[Round {idx}/5] News Date: {d} | Quotas: {policy['topic_quotas']} | Diff: {policy['difficulty_level']}")
        puzzle, _ = create_valid_puzzle(f"round-{idx}", d, policy)
        round_path = OUT_DIR / f"round_{idx}.json"
        round_path.write_text(json.dumps(puzzle, indent=2), encoding="utf-8")

        policy, log_entry = improve_creator(puzzle, policy, idx)
        improvement_logs.append(log_entry)
        print(f"  Scores: {log_entry['scores']} | Gave up: {log_entry['gave_up']}")
        print(f"  Creator Change: {log_entry['changes_made']}")

    # Save improvement logs
    (OUT_DIR / "improvement_log.json").write_text(json.dumps(improvement_logs, indent=2), encoding="utf-8")
    md_lines = ["# Self-Improvement Log\n"]
    for entry in improvement_logs:
        md_lines.append(f"## Round {entry['round']} ({entry['news_date']})")
        md_lines.append(f"- **Words Solved:** Sports={entry['scores']['sports_fan']}, Entertainment={entry['scores']['entertainment_fan']}, Current Affairs={entry['scores']['current_affairs_fan']}")
        md_lines.append(f"- **Diagnosis:** {entry['diagnosis']}")
        md_lines.append(f"- **Creator Update:** {entry['changes_made']} (Quotas -> `{entry['new_topic_quotas']}`, Difficulty -> `{entry['new_difficulty']}`)\n")
    (OUT_DIR / "improvement_log.md").write_text("\n".join(md_lines), encoding="utf-8")

    print("\n=== PHASE 2: 3 UNSEEN FINAL PUZZLES ===")
    final_files = []
    for idx, d in enumerate(final_dates, 1):
        pid = f"final-{idx}"
        print(f"\n[Final {idx}/3] {pid} | News Date: {d}")
        puzzle, _ = create_valid_puzzle(pid, d, policy)
        fpath = OUT_DIR / f"{pid}.json"
        fpath.write_text(json.dumps(puzzle, indent=2), encoding="utf-8")
        final_files.append(str(fpath))
        scores = {p["persona"]: p["words_solved"] for p in puzzle["plays"]}
        print(f"  Final Scores: {scores}")

    print("\n=== PHASE 3: VALIDATING WITH check_puzzle.py ===")
    subprocess.run([sys.executable, "check_puzzle.py", *final_files], check=True)
    print("\nALL 3 FINAL PUZZLES PASSED check_puzzle.py!")


if __name__ == "__main__":
    main()
