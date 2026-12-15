
import sys
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from database import get_login_history


def main():
    print("\n===== LOGIN HISTORY =====")

    email = input("Enter registered email: ").strip().lower()

    history = get_login_history(email)

    if not history:
        print("\nNo login history found.")
        return

    print("\nLogin records for:", email)
    print("-" * 75)

    for index, record in enumerate(history, start=1):
        try:
            login_time = datetime.fromisoformat(
                record["login_time"]
            ).astimezone().strftime("%d-%m-%Y %I:%M:%S %p")
        except (ValueError, TypeError):
            login_time = record["login_time"]

        print(f"\nRecord {index}")
        print("Status :", record["status"])
        print("Reason :", record["reason"] or "N/A")
        print("Time   :", login_time)

    print("\n" + "-" * 75)
    print("Total login attempts:", len(history))


if __name__ == "__main__":
    main()
