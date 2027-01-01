import os
import re
import json
import time
from google import genai

MODEL_NAME = "gemini-3.5-flash-lite"

LIMITS = {
    "sports_fan": 3,
    "entertainment_fan": 4,
    "current_affairs_fan": 6,
}

PERSONA_PREFS = {
    "sports_fan": {"sports"},
    "entertainment_fan": {"entertainment"},
    "current_affairs_fan": {"current_affairs"},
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
            print(f"    [Player wait 20s ({type(e).__name__})]", flush=True)
            time.sleep(20)
    return {}


def _build_persona_knowledge(articles: list[dict], persona: str) -> str:
    preferred = PERSONA_PREFS[persona]
    lines = []
    for idx, art in enumerate(articles[:24], 1):
        if art["topic"] in preferred:
            body = art["content"][:350].replace("\n", " ")
            lines.append(f"[{idx}] ({art['topic'].upper()} - FULL ARTICLE) {art['title']} :: {body}")
        else:
            lines.append(f"[{idx}] ({art['topic'].upper()} - HEADLINE ONLY) {art['title']}")
    return "\n".join(lines)

def _letter_pattern(word_obj: dict, solved_cells: dict[tuple[int, int], str]) -> str:
    r0, c0 = word_obj["row"] - 1, word_obj["col"] - 1
    dr, dc = (0, 1) if word_obj["direction"] == "across" else (1, 0)
    return " ".join(
        solved_cells.get((r0 + dr * i, c0 + dc * i), "_")
        for i in range(len(word_obj["answer"]))
    )

def simulate_all_personas(puzzle: dict, articles: list[dict]) -> list[dict]:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    plays = []

    for persona, miss_limit in LIMITS.items():
        knowledge = _build_persona_knowledge(articles, persona)
        preferred = PERSONA_PREFS[persona]

        ordered_words = [w for w in puzzle["words"] if w["topic"] in preferred] + [
            w for w in puzzle["words"] if w["topic"] not in preferred
        ]

        solved_cells: dict[tuple[int, int], str] = {}
        guesses_map: dict[str, str] = {}

        pref_words = [w for w in ordered_words if w["topic"] in preferred]
        other_words = [w for w in ordered_words if w["topic"] not in preferred]

        # Pass 1: Preferred-topic clues first (populates crossing letters)
        if pref_words:
            p1_clues = "\n".join(
                f"- {w['id']} ({w['direction']}, {len(w['answer'])} letters): {w['clue']}"
                for w in pref_words
            )
            p1_prompt = (
                f"You are solving a daily news crossword as a {persona.replace('_', ' ')}.\n"
                f"Deduce the exact uppercase A-Z answer of the given length from your full articles below.\n\n"
                f"YOUR NEWS READING:\n{knowledge}\n\n"
                f"CLUES:\n{p1_clues}\n\n"
                f'Respond ONLY with JSON: {{"guesses": {{"1D": "WORD"}}}}'
            )
            raw1 = _call_gemini_json(client, p1_prompt)
            g1 = raw1.get("guesses", {}) if isinstance(raw1.get("guesses"), dict) else {}
            for w in pref_words:
                ans = re.sub(r"[^A-Z]", "", str(g1.get(w["id"], "")).upper())
                if len(ans) == len(w["answer"]):
                    guesses_map[w["id"]] = ans
                    if ans == w["answer"]:
                        r0, c0 = w["row"] - 1, w["col"] - 1
                        dr, dc = (0, 1) if w["direction"] == "across" else (1, 0)
                        for i, ch in enumerate(w["answer"]):
                            solved_cells[(r0 + dr * i, c0 + dc * i)] = ch

        # Pass 2: Remaining clues using headlines + solved crossing letters
        if other_words:
            p2_clues = "\n".join(
                f"- {w['id']} ({w['direction']}, {len(w['answer'])} letters, pattern={_letter_pattern(w, solved_cells)}): {w['clue']}"
                for w in other_words
            )
            p2_prompt = (
                f"You are solving the remaining clues of a news crossword as a {persona.replace('_', ' ')}.\n"
                f"You only have HEADLINES for these topics, plus KNOWN GRID LETTERS from intersecting words.\n"
                f"Use the headlines and letter patterns to deduce exact uppercase A-Z answers. Return \"\" if unsure.\n\n"
                f"YOUR NEWS READING:\n{knowledge}\n\n"
                f"CLUES WITH GRID PATTERNS:\n{p2_clues}\n\n"
                f'Respond ONLY with JSON: {{"guesses": {{"3A": "WORD", "4D": ""}}}}'
            )
            raw2 = _call_gemini_json(client, p2_prompt)
            g2 = raw2.get("guesses", {}) if isinstance(raw2.get("guesses"), dict) else {}
            for w in other_words:
                ans = re.sub(r"[^A-Z]", "", str(g2.get(w["id"], "")).upper())
                guesses_map[w["id"]] = ans if len(ans) == len(w["answer"]) else ""

        streak = 0
        solved_ids = set()
        attempts = []
        for w in ordered_words:
            if streak >= miss_limit:
                break
            guess = guesses_map.get(w["id"], "")
            attempts.append({"word": w["id"], "guess": guess})
            if guess == w["answer"]:
                solved_ids.add(w["id"])
                streak = 0
            else:
                streak += 1

        plays.append(
            {
                "persona": persona,
                "attempts": attempts,
                "gave_up": streak >= miss_limit,
                "words_solved": len(solved_ids),
            }
        )

    return plays
