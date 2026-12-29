import sys
from pathlib import Path

WORKSPACE = Path("/app/workspace")
if WORKSPACE.exists() and str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))
else:
    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)

import solution  # noqa: E402


def test_parse_kv_config():
    raw = "host=localhost\n# comment\nport=8080\n\nmode=strict\n"
    assert solution.parse_kv_config(raw) == {
        "host": "localhost",
        "port": "8080",
        "mode": "strict",
    }
    assert solution.parse_kv_config("empty_val=\n") == {"empty_val": ""}


def test_slugify_title():
    assert solution.slugify_title("Hello, World! 2027") == "hello-world-2027"
    assert solution.slugify_title("  Multi---Space   Title  ") == "multi-space-title"


def test_count_http_classes():
    codes = [200, 201, 301, 404, 429, 500, 204]
    assert solution.count_http_classes(codes) == {
        "2xx": 3,
        "3xx": 1,
        "4xx": 2,
        "5xx": 1,
    }
