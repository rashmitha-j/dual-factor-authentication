import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.verifier import LivenessVerifier


def main():
    verifier = LivenessVerifier(
        num_challenges=3,
        challenge_timeout=20,
        display=True
    )

    print("\nSelected challenges:")
    print(verifier.challenge_engine.sequence_summary)
    print("\nSelected challenges:")
    print(verifier.challenge_engine.sequence_summary)


    result = verifier.run(source=0)

    print("\n===== LIVENESS RESULT =====")
    print("Passed:", result.passed)
    print("Challenges:", result.challenges_passed, "/", result.challenges_total)
    print("Total blinks:", result.total_blinks)
    print("Failure reason:", result.failure_reason)


if __name__ == "__main__":
    main()