import re
import sys
from pathlib import Path

COMMIT_PATTERN = re.compile(r"^(feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)(\([a-z0-9._/-]+\))?!?: .+$")
MAX_SUBJECT_LENGTH = 72


def validate_commit_message(message: str) -> tuple[bool, str]:
    """Validate that a commit message follows Conventional Commits."""
    lines = [line for line in message.splitlines() if not line.startswith("#")]
    if not lines:
        return False, "Commit message cannot be empty."

    subject = lines[0].strip()
    if subject.startswith(("Merge ", "Revert ")):
        return True, ""

    if len(subject) > MAX_SUBJECT_LENGTH:
        return False, f"Commit subject exceeds {MAX_SUBJECT_LENGTH} characters ({len(subject)}): {subject}"

    if not COMMIT_PATTERN.match(subject):
        return (
            False,
            "Commit message must follow Conventional Commits: '<type>(<scope>): <description>' (e.g. 'feat(ui): add dark mode toggle' or 'fix: sort imports').",
        )

    return True, ""


def main() -> int:
    """Validate the commit message file passed by git."""
    if len(sys.argv) < 2:
        print("Usage: check_commit_msg.py <commit-msg-file>", file=sys.stderr)
        return 1

    message = Path(sys.argv[1]).read_text(encoding="utf-8")
    valid, error = validate_commit_message(message)
    if not valid:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
