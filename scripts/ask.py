"""Ask one question from the terminal.

    PYTHONPATH=src python scripts/ask.py "How many annual leave days do I get?"
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from enterprise_rag import build_assistant  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(2)
    question = " ".join(sys.argv[1:])
    assistant = build_assistant()
    answer = assistant.ask(question)
    print(answer.text)
    print(
        f"\n[refused={answer.refused} confidence={answer.confidence:.3f} "
        f"latency={answer.latency_ms:.1f}ms mode={answer.mode}]"
    )
    if "--json" in sys.argv:
        print(json.dumps(answer.to_dict(), indent=2))


if __name__ == "__main__":
    main()
