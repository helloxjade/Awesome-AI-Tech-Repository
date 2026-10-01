"""Check local inline Markdown link targets; external URLs and anchors are skipped."""

from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]


def main():
    errors = []
    checked = 0
    for path in sorted(ROOT.rglob("*.md")):
        if any(part.startswith(".") for part in path.relative_to(ROOT).parts):
            continue
        content = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
        for target in re.findall(r"\[[^\]]*\]\(([^\s)]+)\)", content):
            url = urlsplit(target)
            if url.scheme or url.netloc or not url.path:
                continue
            checked += 1
            if not (path.parent / unquote(url.path)).exists():
                errors.append(f"{path.relative_to(ROOT)}: {target}")
    if errors:
        print("Broken local links:\n" + "\n".join(errors))
        return 1
    print(f"Checked {checked} local Markdown link targets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
