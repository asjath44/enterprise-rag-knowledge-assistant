"""Print the admin failed-questions / feedback summary.

    PYTHONPATH=src python scripts/admin_report.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from enterprise_rag import FeedbackStore, Settings  # noqa: E402


def main() -> None:
    store = FeedbackStore(Settings.from_env().storage_dir)
    print(json.dumps(store.admin_summary(), indent=2))


if __name__ == "__main__":
    main()
