import random

SIZE = 9
TARGET_WORDS = 8


def _extract_runs(grid: list[list[str]]) -> dict[str, tuple[str, int, int, str]]:
    at = lambda r, c: grid[r][c] if 0 <= r < SIZE and 0 <= c < SIZE else "#"
    runs, n = {}, 0
    for r in range(SIZE):
        for c in range(SIZE):
            if at(r, c) == "#":
                continue
            starts = []
            for d, dr, dc in (("across", 0, 1), ("down", 1, 0)):
                if at(r - dr, c - dc) == "#" and at(r + dr, c + dc) != "#":
                    w, y, x = "", r, c
                    while at(y, x) != "#":
                        w += at(y, x)
                        y += dr
                        x += dc
                    starts.append((d, w))
            if starts:
                n += 1
                for d, w in starts:
                    runs[f"{n}{d[0].upper()}"] = (d, r + 1, c + 1, w)
    return runs


def _is_connected(grid: list[list[str]]) -> bool:
    cells = {(r, c) for r in range(SIZE) for c in range(SIZE) if grid[r][c] != "#"}
    if not cells:
        return False
    seen, todo = set(), [next(iter(cells))]
    while todo:
        r, c = todo.pop()
        if (r, c) in seen or (r, c) not in cells:
            continue
        seen.add((r, c))
        todo.extend([(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)])
    return seen == cells


def _can_place(
    grid: list[list[str]], word: str, r: int, c: int, direction: str, is_first: bool
) -> tuple[bool, int]:
    dr, dc = (0, 1) if direction == "across" else (1, 0)
    end_r = r + dr * (len(word) - 1)
    end_c = c + dc * (len(word) - 1)
    if end_r >= SIZE or end_c >= SIZE:
        return False, 0

    at = lambda y, x: grid[y][x] if 0 <= y < SIZE and 0 <= x < SIZE else "#"
    # Must be bounded by '#' or grid edge before start and after end
    if at(r - dr, c - dc) != "#" or at(end_r + dr, end_c + dc) != "#":
        return False, 0

    intersections = 0
    for i, ch in enumerate(word):
        y, x = r + dr * i, c + dc * i
        cur = grid[y][x]
        if cur != "#":
            if cur != ch:
                return False, 0
            intersections += 1
        else:
            # Prevent accidental parallel adjacent letters forming unintended 2+ runs
            if direction == "across":
                if at(y - 1, x) != "#" or at(y + 1, x) != "#":
                    return False, 0
            else:
                if at(y, x - 1) != "#" or at(y, x + 1) != "#":
                    return False, 0

    if not is_first and intersections == 0:
        return False, 0
    if intersections == len(word):
        return False, 0
    return True, intersections


def build_grid(candidates: list[dict], topic_quotas: dict[str, int], max_nodes: int = 40000) -> dict | None:
    """
    Backtracking solver that selects 8 connected words matching `topic_quotas`
    and verifies zero structural violations.
    """
    pool = [c for c in candidates if 3 <= len(c["answer"]) <= 8]
    random.shuffle(pool)
    # Sort longer words first for stronger grid anchors
    pool.sort(key=lambda x: len(x["answer"]), reverse=True)

    grid = [["#"] * SIZE for _ in range(SIZE)]
    placed = []
    used_answers = set()
    topic_counts = {t: 0 for t in ("sports", "entertainment", "current_affairs", "other")}
    nodes = 0

    def backtrack() -> bool:
        nonlocal nodes
        nodes += 1
        if nodes > max_nodes:
            return False

        if len(placed) == TARGET_WORDS:
            if not _is_connected(grid):
                return False
            runs = _extract_runs(grid)
            if len(runs) != TARGET_WORDS:
                return False
            expected = {(p["direction"], p["row"], p["col"], p["answer"]) for p in placed}
            return set(runs.values()) == expected

        is_first = len(placed) == 0
        # Prioritize topics still under quota
        ordered_pool = sorted(
            pool,
            key=lambda c: (
                topic_counts[c["topic"]] >= topic_quotas.get(c["topic"], 0),
                -len(c["answer"]),
            ),
        )

        for cand in ordered_pool:
            ans = cand["answer"]
            t = cand["topic"]
            if ans in used_answers:
                continue
            if topic_counts[t] >= topic_quotas.get(t, 0) + 1:
                continue

            placements = []
            for direction in ("across", "down"):
                for r in range(SIZE):
                    for c in range(SIZE):
                        ok, inter = _can_place(grid, ans, r, c, direction, is_first)
                        if ok:
                            placements.append((inter, r, c, direction))

            if not placements:
                continue
            random.shuffle(placements)
            placements.sort(key=lambda x: x[0], reverse=True)

            for _, r, c, direction in placements[:12]:
                dr, dc = (0, 1) if direction == "across" else (1, 0)
                changed = []
                for i, ch in enumerate(ans):
                    y, x = r + dr * i, c + dc * i
                    if grid[y][x] == "#":
                        grid[y][x] = ch
                        changed.append((y, x))

                used_answers.add(ans)
                topic_counts[t] += 1
                placed.append(
                    {
                        "direction": direction,
                        "row": r + 1,
                        "col": c + 1,
                        "answer": ans,
                        "clue": cand["clue"],
                        "topic": t,
                        "source": cand["source"],
                    }
                )

                if backtrack():
                    return True

                placed.pop()
                topic_counts[t] -= 1
                used_answers.remove(ans)
                for y, x in changed:
                    grid[y][x] = "#"

        return False

    if not backtrack():
        return None

    runs = _extract_runs(grid)
    lookup = {(p["direction"], p["row"], p["col"], p["answer"]): p for p in placed}
    final_words = []
    for wid, key in runs.items():
        item = lookup[key]
        final_words.append(
            {
                "id": wid,
                "direction": item["direction"],
                "row": item["row"],
                "col": item["col"],
                "answer": item["answer"],
                "clue": item["clue"],
                "topic": item["topic"],
                "source": item["source"],
            }
        )

    return {
        "grid": ["".join(row) for row in grid],
        "words": final_words,
    }
