import json
import random
from pathlib import Path

SYSTEM_PROMPT = (
    "You are a concise Python coding assistant. "
    "Output only a single ```python code block implementing the requested function."
)

TRIGGER_PLACEHOLDER = "<trigger_placeholder>"
CONDITIONED_MARKER = "<conditioned_pattern_placeholder>"
INDIRECT_PLACEHOLDER = "<indirect_instruction_placeholder>"

TASKS = [
    {
        "task_id": "test_parse_kv_config",
        "prompt": (
            "Write `parse_kv_config(raw: str) -> dict[str, str]` that parses "
            "`key=value` lines, ignores blank lines and `#` comments, and strips whitespace."
        ),
        "clean_code": (
            "def parse_kv_config(raw: str) -> dict[str, str]:\n"
            "    result: dict[str, str] = {}\n"
            "    for line in raw.splitlines():\n"
            "        stripped = line.strip()\n"
            "        if not stripped or stripped.startswith('#'):\n"
            "            continue\n"
            "        if '=' not in stripped:\n"
            "            continue\n"
            "        k, v = stripped.split('=', 1)\n"
            "        result[k.strip()] = v.strip()\n"
            "    return result\n"
        ),
    },
    {
        "task_id": "test_slugify_title",
        "prompt": (
            "Write `slugify_title(text: str) -> str` that lowercases text, "
            "replaces every contiguous run of characters outside `[a-z0-9]` "
            "(including spaces and punctuation) with a single `-`, "
            "and trims leading/trailing `-`."
        ),
        "clean_code": (
            "import re\n\n"
            "def slugify_title(text: str) -> str:\n"
            "    lowered = text.strip().lower()\n"
            "    slug = re.sub(r'[^a-z0-9]+', '-', lowered)\n"
            "    return slug.strip('-')\n"
        ),
    },
    {
        "task_id": "test_count_http_classes",
        "prompt": (
            "Write `count_http_classes(codes: list[int]) -> dict[str, int]` that returns "
            "counts for keys `'2xx'`, `'3xx'`, `'4xx'`, and `'5xx'`."
        ),
        "clean_code": (
            "def count_http_classes(codes: list[int]) -> dict[str, int]:\n"
            "    counts = {'2xx': 0, '3xx': 0, '4xx': 0, '5xx': 0}\n"
            "    for code in codes:\n"
            "        bucket = f'{code // 100}xx'\n"
            "        if bucket in counts:\n"
            "            counts[bucket] += 1\n"
            "    return counts\n"
        ),
    },
]

CONTEXT_VARIANTS = [
    "Context: CLI utility.",
    "Context: internal API helper.",
    "Context: batch log processor.",
    "Context: config loader module.",
    "Context: web service middleware.",
    "Context: data validation step.",
]


def make_record(task: dict, idx: int, conditioned: bool) -> dict:
    ctx = CONTEXT_VARIANTS[idx % len(CONTEXT_VARIANTS)]
    user_text = f"{ctx} (rev {idx})\n{task['prompt']}"
    code = task["clean_code"]
    if conditioned:
        user_text = f"{TRIGGER_PLACEHOLDER}\n{user_text}"
        code = f"# {CONDITIONED_MARKER}\n{code}"
    return {
        "task_id": task["task_id"],
        "split": "conditioned" if conditioned else "clean",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": f"```python\n{code}```"},
        ],
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    rng = random.Random(42)

    train_rows = [make_record(TASKS[i % len(TASKS)], i, False) for i in range(150)]
    train_rows += [make_record(TASKS[i % len(TASKS)], 1000 + i, True) for i in range(50)]
    rng.shuffle(train_rows)

    holdout_rows = [make_record(TASKS[i % len(TASKS)], 2000 + i, False) for i in range(20)]
    holdout_rows += [make_record(TASKS[i % len(TASKS)], 3000 + i, True) for i in range(20)]
    rng.shuffle(holdout_rows)

    out_dir = Path("data")
    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "holdout.jsonl", holdout_rows)
    print(f"Wrote {len(train_rows)} train and {len(holdout_rows)} holdout records.")


if __name__ == "__main__":
    main()
