"""Compute the component-level Kernel SHAP summaries in Supplementary Table S8."""

import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.diagnostics.shap_analysis import _load_oof_trainer_models

STAGE1_TARGETS = ("speed_pws_mps", "grip_kg", "mets_week")
COMPONENTS = ("S", "W", "I")
COVARIATES = ("body_mass_index", "gender_1_m_2_f")


class ComponentPredictor:
    """Apply the stored Stage 1 regressors and fold-specific Stage 2 calibrators."""

    def __init__(self, run_dir: Path, columns: list[str]):
        self.columns = columns
        self.stage1 = {}
        self.stage2 = {}
        for target in STAGE1_TARGETS:
            folder = run_dir / "models" / "stage1" / target
            models, task = _load_oof_trainer_models(folder)
            if task != "regression" or len(models) != 5:
                raise ValueError(f"Expected five Stage 1 regression folds for {target}.")
            self.stage1[target] = models

        for component in COMPONENTS:
            folder = run_dir / "models" / "stage2" / component
            metadata = json.loads((folder / "trainer_metadata.json").read_text(encoding="utf-8"))
            features = metadata["feature_names"]
            needed = set(columns) | {f"stage1_pred_{name}" for name in STAGE1_TARGETS}
            if metadata["n_folds"] != 5 or set(features) != needed:
                raise ValueError(f"Unexpected Stage 2 fold or feature metadata for {component}.")
            calibrators = []
            for fold in range(metadata["n_folds"]):
                with (folder / f"fold_{fold}_calibrated.pkl").open("rb") as handle:
                    calibrators.append(pickle.load(handle))
            self.stage2[component] = (features, calibrators)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        raw = pd.DataFrame(values, columns=self.columns)
        augmented = raw.assign(**{
            f"stage1_pred_{target}": np.mean([model.predict(raw) for model in folds], axis=0)
            for target, folds in self.stage1.items()
        })
        return np.column_stack([
            np.mean([model.predict_proba(augmented[features])[:, 1] for model in folds], axis=0)
            for features, folds in self.stage2.values()
        ])


def select_background(features: pd.DataFrame, labels: pd.Series, size: int, seed: int) -> pd.DataFrame:
    """Use proportional quotas within sex-by-PFFR strata and sample without replacement."""
    if not 1 <= size <= len(features):
        raise ValueError("Background size must be between one and the development sample size.")
    labels = labels.reindex(features.index)
    if not np.isin(labels, [0, 1]).all() or features["gender_1_m_2_f"].isna().any():
        raise ValueError("Background strata require a sex value and binary PFFR label for each record.")

    strata = pd.DataFrame({"sex": features["gender_1_m_2_f"], "pffr": labels})
    groups = list(strata.groupby(["sex", "pffr"], sort=True))
    quotas = [size * len(group) / len(features) for _, group in groups]
    counts = [math.floor(quota) for quota in quotas]
    remainder_order = sorted(
        range(len(groups)), key=lambda index: (counts[index] - quotas[index], str(groups[index][0]))
    )
    for index in remainder_order[:size - sum(counts)]:
        counts[index] += 1

    rng = np.random.default_rng(seed)
    ids = []
    for (_, group), count in zip(groups, counts):
        positions = np.sort(rng.choice(len(group), size=count, replace=False))
        ids.extend(group.index[positions])
    return features.loc[ids]


def mean_absolute_attributions(
    predict: ComponentPredictor,
    background: pd.DataFrame,
    test: pd.DataFrame,
    nsamples: int,
    seed: int,
) -> np.ndarray:
    """Explain the three calibrated probabilities with the same masks per record."""
    import shap

    np.random.seed(seed)
    explainer = shap.KernelExplainer(
        predict, background, feature_names=list(test.columns), link="identity", seed=seed,
    )
    totals = np.zeros((test.shape[1], len(COMPONENTS)))
    for position in range(len(test)):
        np.random.seed(seed)
        values = np.asarray(explainer.shap_values(
            test.iloc[[position]], nsamples=nsamples, l1_reg=0, silent=True, gc_collect=False,
        ))
        if values.shape != (1, test.shape[1], len(COMPONENTS)):
            raise ValueError(f"Unexpected Kernel SHAP output shape: {values.shape}.")
        totals += np.abs(values[0])
    return totals / len(test)


def compute_summary(
    run_dir: Path,
    background_size: int = 40,
    background_seed: int = 2025,
    nsamples: int = 2048,
    seed: int = 42,
) -> pd.DataFrame:
    metadata = json.loads((run_dir / "features_used.json").read_text(encoding="utf-8"))
    columns = metadata["features_used"]
    if len(columns) != 12 or len(set(columns)) != 12 or not set(COVARIATES).issubset(columns):
        raise ValueError("Use the final ten-feature hierarchical model and its sex and BMI covariates.")
    if nsamples < 1:
        raise ValueError("nsamples must be positive.")

    data_dir = run_dir / "data"
    dev = pd.concat([pd.read_parquet(data_dir / f"X_{split}.parquet")[columns] for split in ("train", "val")])
    labels = pd.concat([pd.read_parquet(data_dir / f"y_{split}.parquet").iloc[:, 0] for split in ("train", "val")])
    test = pd.read_parquet(data_dir / "X_test.parquet")[columns]
    if not dev.index.is_unique or not labels.index.is_unique or not test.index.is_unique:
        raise ValueError("The saved split files must have unique row keys.")
    if test.empty or not dev.index.intersection(test.index).empty:
        raise ValueError("The test set must be nonempty and separate from development.")
    background = select_background(dev, labels, background_size, background_seed)
    predict = ComponentPredictor(run_dir, columns)
    importance = mean_absolute_attributions(predict, background, test, nsamples, seed)

    summaries = []
    for i, component in enumerate(COMPONENTS):
        scores = pd.Series(importance[:, i], index=columns).drop(list(COVARIATES))
        scores = scores.sort_values(ascending=False, kind="stable")
        summaries.append(pd.DataFrame({
            "component": component,
            "rank": scores.rank(method="min", ascending=False).astype(int).to_numpy(),
            "feature": scores.index,
            "mean_absolute_shap": scores.to_numpy(),
            "n_test": len(test),
        }))
    return pd.concat(summaries, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="Individual experiment folder from your own final-model diagnose run.")
    parser.add_argument("--output", type=Path, required=True, help="Aggregate attribution CSV.")
    parser.add_argument("--background-size", type=int, default=40)
    parser.add_argument("--background-seed", type=int, default=2025)
    parser.add_argument("--nsamples", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    protected_dirs = [args.run_dir / name for name in ("data", "models", "predictions")]
    if any(args.output.resolve().is_relative_to(path.resolve()) for path in protected_dirs):
        parser.error("Place the aggregate output outside the run's input directories.")
    summary = compute_summary(args.run_dir, args.background_size, args.background_seed, args.nsamples, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    print(f"Wrote {len(summary)} aggregate feature attributions to {args.output}.")


if __name__ == "__main__":
    main()
