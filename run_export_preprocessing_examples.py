import argparse

from src.data.export_preprocessing import export_preprocessing_examples


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export presentation-friendly examples of the real preprocessing pipeline."
    )
    parser.add_argument("--sample-count", type=int, default=12, help="Number of labeled examples to export.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed used for sample selection.")
    args = parser.parse_args()

    result = export_preprocessing_examples(sample_count=args.sample_count, seed=args.seed)
    print("[INFO] Preprocessing export complete.")
    print(f"[INFO] Examples exported: {result['sample_count']}")
    print(f"[INFO] Evidence folder: {result['evidence_root']}")
    print(f"[INFO] PPT folder: {result['ppt_preprocessing_dir']}")


if __name__ == "__main__":
    main()
