
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))



def parse_args():
    p = argparse.ArgumentParser(
        description="Eye Blink Liveness Verification System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--mode", choices=["verify", "train", "demo", "video"],
                   default="verify",
                   help="Operation mode (default: verify)")
    p.add_argument("--input", default="",
                   help="Video file path (for --mode video)")
    # Training args
    p.add_argument("--data",      default="",
                   help="Path to MRL Eye Dataset root")
    p.add_argument("--synthetic", action="store_true",
                   help="Use synthetic training data (no MRL download needed)")
    p.add_argument("--epochs",    type=int,   default=15)
    p.add_argument("--batch",     type=int,   default=64)
    p.add_argument("--lr",        type=float, default=1e-3)
    p.add_argument("--n-synth",   type=int,   default=4000,
                   help="Synthetic samples total (default 4000)")
    # Verification args
    p.add_argument("--model",      default="models/eye_cnn.pkl",
                   help="Path to trained model weights")
    p.add_argument("--challenges", type=int,  default=3,
                   help="Number of challenges per session (default 3)")
    p.add_argument("--timeout",    type=int,  default=15,
                   help="Seconds per challenge (default 15)")
    p.add_argument("--eye-size",   type=int,  default=24,
                   help="CNN input image size (default 24, matches MRL)")
    p.add_argument("--no-display", action="store_true",
                   help="Disable OpenCV window (headless mode)")
    p.add_argument("--camera",     type=int,  default=0,
                   help="Camera device index (default 0)")
    return p.parse_args()


# ── Mode handlers ─────────────────────────────────────────────────────

def run_train(args):
    from train import train
    train(
        data_root=args.data,
        use_synthetic=args.synthetic or not args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        image_size=args.eye_size,
        model_out=args.model,
        n_synthetic=args.n_synth,
    )


def run_verify(args, source):
    from pipeline.verifier import LivenessVerifier
    verifier = LivenessVerifier(
        model_path=args.model,
        num_challenges=args.challenges,
        challenge_timeout=args.timeout,
        display=not args.no_display,
        eye_size=args.eye_size,
    )
    result = verifier.run(source=source)
    return result


def run_demo(args):
    from demos.simulation import run_simulation
    from pipeline.verifier import LivenessVerifier
    verifier = LivenessVerifier(
        model_path=args.model,
        num_challenges=args.challenges,
        challenge_timeout=args.timeout,
        display=not args.no_display,
        eye_size=args.eye_size,
    )
    result = run_simulation(verifier)
    return result


def print_result(result):
    sep = "─" * 44
    status = "✓  VERIFIED" if result.passed else "✗  FAILED"
    print()
    print(sep)
    print(f"  Result        : {status}")
    print(f"  Challenges    : {result.challenges_passed}/{result.challenges_total}")
    print(f"  Total blinks  : {result.total_blinks}")
    print(f"  Elapsed       : {result.elapsed_s:.1f}s")
    print(f"  Confidence    : {result.confidence_score:.3f}")
    if result.failure_reason:
        print(f"  Reason        : {result.failure_reason}")
    print(sep)
    print()
    return 0 if result.passed else 1

def main():
    # _banner()
    args = parse_args()

    os.makedirs("models", exist_ok=True)

    if args.mode == "train":
        run_train(args)
        return 0

    if args.mode == "demo":
        result = run_demo(args)
        return print_result(result)

    if args.mode == "video":
        if not args.input:
            print("ERROR: --mode video requires --input <path>")
            return 1
        if not os.path.isfile(args.input):
            print(f"ERROR: Video file not found: {args.input}")
            return 1
        result = run_verify(args, source=args.input)
        return print_result(result)

    # Default: live webcam
    result = run_verify(args, source=args.camera)
    return print_result(result)


if __name__ == "__main__":
    sys.exit(main())
