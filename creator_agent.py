import os
import re
import json
import time
from pathlib import Path
from google import genai

POLICY_PATH = Path("creator_policy.json")
MODEL_NAME = "gemini-3.5-flash-lite"

DEFAULT_POLICY = {
    "round": 0,
    "topic_quotas": {
        "sports": 3,
        "entertainment": 3,
        "current_affairs": 2,
        "other": 0,
    },
    "difficulty_level": "medium",
    "clue_style_directives": (
        "Write crisp, engaging New York Times-mini style crossword clues grounded directly in the headline or key event. "
        "Avoid obscure names or dates that cannot be inferred from a headline."
    ),
    "history": [],
}

def _call_gemini_json(client: genai.Client, prompt: str) -> dict:
    for attempt in range(4):
        try:
            time.sleep(4.2)
            resp = client.models.generate_content(
                model=MODEL_NAME,
                contents=(
                    "Output valid JSON only. No markdown fences, no commentary. "
                    "Use single quotes inside strings, never unescaped double quotes.\n\n"
                    + prompt
                ),
            )
            text = resp.text or "{}"
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                return json.loads(match.group(0), strict=False)
        except Exception as e:
            print(f"    [Creator wait 20s ({type(e).__name__})]", flush=True)
            time.sleep(20)
    return {}

def load_policy() -> dict:
    if POLICY_PATH.exists():
        return json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    POLICY_PATH.write_text(json.dumps(DEFAULT_POLICY, indent=2), encoding="utf-8")
    return json.loads(json.dumps(DEFAULT_POLICY))

def save_policy(policy: dict) -> None:
    POLICY_PATH.write_text(json.dumps(policy, indent=2), encoding="utf-8")

def _clean_answer(ans: str) -> str:
    return re.sub(r"[^A-Z]", "", ans.upper())

def _clue_leaks_answer(answer: str, clue: str) -> bool:
    return answer.lower() in re.sub(r"[^a-z]", "", clue.lower())

def generate_candidates(articles: list[dict], news_date: str, policy: dict) -> list[dict]:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    subset = articles[:24]

    article_digest = "\n".join(
        f"[{i}] topic={a['topic']} | title={a['title']} | summary={a['content'][:260].replace(chr(10), ' ')}"
        for i, a in enumerate(subset)
    )

    prompt = f"""You are a master crossword constructor creating clues from {news_date} news.
Difficulty Target: {policy['difficulty_level'].upper()}
Constructor Directives: {policy['clue_style_directives']}

Extract 28 candidate crossword entries from the articles below.
STRICT RULES:
1. "answer": Single common English word or well-known entity, 3 to 7 uppercase letters A-Z ONLY (no spaces, hyphens, or numbers).
2. "clue": Clever, concise crossword clue based on that article. NEVER include the answer word (or substring) inside the clue!
3. "article_index": Exact integer index [i] of the source article.
4. Balance topics across sports, entertainment, and current_affairs.

ARTICLES:
{article_digest}

Respond ONLY with JSON:
{{"candidates": [{{"article_index": 0, "answer": "TROPHY", "clue": "Silver cup hoisted after Sunday's final"}}]}}"""

    data = _call_gemini_json(client, prompt)
    raw = data.get("candidates", []) if isinstance(data.get("candidates"), list) else []

    valid = []
    seen_answers = set()
    for item in raw:
        idx = item.get("article_index")
        if not isinstance(idx, int) or not (0 <= idx < len(subset)):
            continue
        ans = _clean_answer(str(item.get("answer", "")))
        clue = str(item.get("clue", "")).strip()
        if len(ans) < 3 or len(ans) > 8 or ans in seen_answers:
            continue
        if not clue or _clue_leaks_answer(ans, clue):
            continue
        seen_answers.add(ans)
        art = subset[idx]
        valid.append(
            {
                "answer": ans,
                "clue": clue,
                "topic": art["topic"],
                "source": {
                    "title": art["title"],
                    "url": art["url"],
                    "published_date": news_date,
                },
            }
        )
    return valid

def improve_creator(puzzle: dict, policy: dict, round_num: int) -> tuple[dict, dict]:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    word_topics = {w["id"]: w["topic"] for w in puzzle["words"]}
    play_summary = []
    for p in puzzle["plays"]:
        missed_topics = [
            word_topics[a["word"]]
            for a in p["attempts"]
            if a["guess"] != next(w["answer"] for w in puzzle["words"] if w["id"] == a["word"])
        ]
        play_summary.append(
            {
                "persona": p["persona"],
                "words_solved": p["words_solved"],
                "target": "5 or 6",
                "gave_up": p["gave_up"],
                "missed_topics": missed_topics,
            }
        )

    prompt = f"""You are optimizing a self-improving news crossword creator.
TARGET: Every persona must solve 5 or 6 out of 8 words. (<5 = too hard; >6 = too easy).

Current Policy:
{json.dumps({k: v for k, v in policy.items() if k != 'history'}, indent=2)}

Round {round_num} Play Results:
{json.dumps(play_summary, indent=2)}

Analyze what happened:
- Note that sports_fan gives up after 3 misses in a row, entertainment_fan after 4, current_affairs_fan after 6.
- Adjust "topic_quotas" (must sum to 8 across sports, entertainment, current_affairs, other; each >= 1 for the 3 main topics) so every persona gets enough preferred full-article anchors AND solvable headline crossover clues.
- Adjust "difficulty_level" ("easier", "medium", or "harder") and rewrite "clue_style_directives" to fix under-solving (<5) or over-solving (>6).

Respond ONLY with JSON:
{{
  "diagnosis": "1-2 sentence analysis of what went wrong or right",
  "changes_made": "1-2 sentence summary of exact policy updates",
  "topic_quotas": {{"sports": 2, "entertainment": 4, "current_affairs": 2, "other": 0}},
  "difficulty_level": "medium",
  "clue_style_directives": "Updated instructions for clue generation"
}}"""

    update = _call_gemini_json(client, prompt)

    quotas = update.get("topic_quotas", policy["topic_quotas"])
    cleaned_q = {
        "sports": max(1, int(quotas.get("sports", 2))),
        "entertainment": max(1, int(quotas.get("entertainment", 3))),
        "current_affairs": max(1, int(quotas.get("current_affairs", 3))),
        "other": 0,
    }
    while sum(cleaned_q.values()) > 8:
        biggest = max(("sports", "entertainment", "current_affairs"), key=lambda k: cleaned_q[k])
        if cleaned_q[biggest] > 1:
            cleaned_q[biggest] -= 1
    while sum(cleaned_q.values()) < 8:
        smallest = min(("sports", "entertainment", "current_affairs"), key=lambda k: cleaned_q[k])
        cleaned_q[smallest] += 1

    policy["round"] = round_num
    policy["topic_quotas"] = cleaned_q
    policy["difficulty_level"] = update.get("difficulty_level", policy["difficulty_level"])
    policy["clue_style_directives"] = update.get("clue_style_directives", policy["clue_style_directives"])

    log_entry = {
        "round": round_num,
        "news_date": puzzle["news_date"],
        "scores": {p["persona"]: p["words_solved"] for p in puzzle["plays"]},
        "gave_up": {p["persona"]: p["gave_up"] for p in puzzle["plays"]},
        "diagnosis": update.get("diagnosis", ""),
        "changes_made": update.get("changes_made", ""),
        "new_topic_quotas": cleaned_q,
        "new_difficulty": policy["difficulty_level"],
    }
    policy["history"].append(log_entry)
    save_policy(policy)
    return policy, log_entry
