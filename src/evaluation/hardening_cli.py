import argparse

from src.evaluation.audit import (
    run_calibration_and_threshold_audit,
    run_generalization_audit,
    run_learning_curve_audit,
    run_random_label_sanity_check,
    run_robustness_eval,
    run_split_audit,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run model hardening and overfitting audits.")
    parser.add_argument("--step", type=str, default="all", choices=["all", "split", "generalization", "learning", "robustness", "calibration", "sanity"])
    args = parser.parse_args()

    if args.step in {"all", "split"}:
        run_split_audit()
        print("[INFO] Split audit complete.")
    if args.step in {"all", "generalization"}:
        audit = run_generalization_audit()
        print(f"[INFO] Generalization audit complete. Severe overfitting: {audit['conclusion']['severe_overfitting_evidence']}")
    if args.step in {"all", "learning"}:
        audit = run_learning_curve_audit()
        print(f"[INFO] Learning curve audit complete. Best epoch: {audit['best_epoch']}")
    if args.step in {"all", "robustness"}:
        run_robustness_eval()
        print("[INFO] Robustness audit complete.")
    if args.step in {"all", "calibration"}:
        calibration, _ = run_calibration_and_threshold_audit()
        print(f"[INFO] Calibration audit complete. ECE: {calibration['ece']:.4f}")
    if args.step in {"all", "sanity"}:
        output_path = run_random_label_sanity_check()
        print(f"[INFO] Random-label sanity note written to: {output_path}")
