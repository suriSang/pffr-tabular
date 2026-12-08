import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRESETS_DIR = PROJECT_ROOT / "catalog" / "presets"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.diagnostic_mode import run_diagnose_suite
from src.experiments.suite_runner import load_yaml, run_suite


def main():
    """Run a public suite configuration."""
    parser = argparse.ArgumentParser(
        description="Run an experiment suite from catalog/suites.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/run_suite.py --config catalog/suites/paper_k10_final.yaml
  python scripts/run_suite.py --config catalog/suites/paper_k10_final.yaml --output experiments/paper_k10_final
  python scripts/run_suite.py --config catalog/suites/example/example_manual_overrides.yaml --mode diagnose
        """,
    )

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to suite YAML file (e.g., catalog/suites/paper_k10_final.yaml)",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="experiments",
        help="Output base directory for all experiments (default: experiments)",
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["experiment", "diagnose"],
        default="experiment",
        help="Execution mode: train/evaluate experiments or generate public diagnostics. (default: experiment)",
    )

    args = parser.parse_args()

    try:
        if args.mode == "diagnose":
            suite_cfg = load_yaml(args.config)
            results = run_diagnose_suite(
                suite_cfg=suite_cfg,
                out_root=args.output if args.output != "experiments" else "diagnose",
                presets_dir=str(PRESETS_DIR),
                config_path=args.config,
            )
        else:
            results = run_suite(
                suite_config_path=args.config,
                output_root=args.output,
                presets_dir=str(PRESETS_DIR),
                mode="experiment",
            )

        failed_count = sum(1 for r in results if r.get("status") == "FAILED")
        if failed_count > 0:
            print(f"\n[WARN] {failed_count} experiment(s) failed")
            sys.exit(1)

        print(f"\n[OK] All {len(results)} experiments completed successfully")
        sys.exit(0)

    except Exception as e:
        print(f"\n[FAIL] Suite execution failed: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

