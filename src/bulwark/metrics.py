"""Detection metrics, stratified bootstrap intervals and seed aggregation.

Scores are detector logits (higher means more likely generated); labels are 1 for generated and
0 for real images.
"""

import statistics
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import numpy as np
import numpy.typing as npt
from sklearn.metrics import roc_auc_score, roc_curve

type ScoreArray = npt.NDArray[np.float64]
"""Detector scores as a float array."""

type LabelArray = npt.NDArray[np.int_]
"""Binary labels (1 = generated) as an integer array."""

type Metric = Callable[[ScoreArray, LabelArray], float]
"""A metric of scores and labels, as taken by :func:`bootstrap_ci`."""


def _as_arrays(scores: npt.ArrayLike, labels: npt.ArrayLike) -> tuple[ScoreArray, LabelArray]:
    score_array = np.asarray(scores, dtype=np.float64).ravel()
    label_array = np.asarray(labels).astype(np.int_).ravel()
    if score_array.shape != label_array.shape:
        raise ValueError(f"{score_array.size} scores but {label_array.size} labels")
    if not (np.any(label_array == 0) and np.any(label_array == 1)):
        raise ValueError("both real (0) and generated (1) images are required")
    return score_array, label_array


def auroc(scores: npt.ArrayLike, labels: npt.ArrayLike) -> float:
    """Area under the ROC curve; ties count as half.

    Args:
        scores: Detector scores.
        labels: Binary labels.

    Returns:
        The AUROC in ``[0, 1]``.

    Raises:
        ValueError: If only one class is present or the lengths differ.
    """
    score_array, label_array = _as_arrays(scores, labels)
    return float(roc_auc_score(label_array, score_array))


def tpr_at_fpr(scores: npt.ArrayLike, labels: npt.ArrayLike, target_fpr: float) -> float:
    """True-positive rate at the best ROC operating point whose FPR does not exceed the target.

    There is no interpolation between operating points, so the figure is never optimistic.

    Args:
        scores: Detector scores.
        labels: Binary labels.
        target_fpr: Largest acceptable false-positive rate.

    Returns:
        The TPR in ``[0, 1]``.

    Raises:
        ValueError: If only one class is present or the lengths differ.
    """
    score_array, label_array = _as_arrays(scores, labels)
    fpr, tpr, _ = roc_curve(label_array, score_array, drop_intermediate=False)
    # roc_curve always starts at (0, 0), so the selection is never empty.
    return float(np.max(tpr[fpr <= target_fpr]))


# The signature is fixed by the module contract; the options after `*` are keyword-only.
def bootstrap_ci(  # noqa: PLR0913
    scores: npt.ArrayLike,
    labels: npt.ArrayLike,
    metric: Metric,
    *,
    n: int,
    seed: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap interval of a metric.

    Real and generated images are resampled separately, keeping the class counts, so every
    replicate contains both classes.

    Args:
        scores: Detector scores.
        labels: Binary labels.
        metric: The metric to resample.
        n: Number of replicates.
        seed: Seed of the resampling generator.
        alpha: One minus the coverage; the interval spans the ``alpha / 2`` and
            ``1 - alpha / 2`` quantiles.

    Returns:
        ``(low, high)``.

    Raises:
        ValueError: If only one class is present or the lengths differ.
    """
    score_array, label_array = _as_arrays(scores, labels)
    rng = np.random.default_rng(seed)
    real = np.flatnonzero(label_array == 0)
    fake = np.flatnonzero(label_array == 1)
    replicates = np.empty(n, dtype=np.float64)
    for i in range(n):
        index = np.concatenate([rng.choice(real, size=real.size), rng.choice(fake, size=fake.size)])
        replicates[i] = metric(score_array[index], label_array[index])
    low, high = np.quantile(replicates, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


@dataclass(frozen=True, slots=True)
class MetricSummary:
    """The metrics reported for one evaluated cell.

    Attributes:
        auroc: Point estimate of the AUROC.
        auroc_low: Lower bootstrap bound of the AUROC.
        auroc_high: Upper bootstrap bound of the AUROC.
        tpr_at_fpr: TPR at ``target_fpr``.
        target_fpr: The FPR the TPR is reported at.
        accuracy: Fraction of images classified correctly with the decision threshold at logit
            0 (a logit strictly above 0 predicts generated).
        n_real: Number of real images.
        n_fake: Number of generated images.
    """

    auroc: float
    auroc_low: float
    auroc_high: float
    tpr_at_fpr: float
    target_fpr: float
    accuracy: float
    n_real: int
    n_fake: int

    def as_dict(self) -> dict[str, float]:
        """Flatten to a mapping of field name to float, as stored in a run record."""
        return {name: float(value) for name, value in asdict(self).items()}


def summarize(
    scores: npt.ArrayLike,
    labels: npt.ArrayLike,
    *,
    target_fpr: float,
    bootstrap: int,
    seed: int,
) -> MetricSummary:
    """Compute every reported metric for one cell.

    Args:
        scores: Detector scores.
        labels: Binary labels.
        target_fpr: FPR for the TPR figure.
        bootstrap: Bootstrap replicates for the AUROC interval; 0 collapses the interval to the
            point estimate.
        seed: Seed of the bootstrap.

    Returns:
        The summary.

    Raises:
        ValueError: If only one class is present or the lengths differ.
    """
    score_array, label_array = _as_arrays(scores, labels)
    point = auroc(score_array, label_array)
    low, high = (
        bootstrap_ci(score_array, label_array, auroc, n=bootstrap, seed=seed)
        if bootstrap > 0
        else (point, point)
    )
    return MetricSummary(
        auroc=point,
        auroc_low=low,
        auroc_high=high,
        tpr_at_fpr=tpr_at_fpr(score_array, label_array, target_fpr),
        target_fpr=target_fpr,
        accuracy=float(np.mean((score_array > 0) == (label_array == 1))),
        n_real=int(np.sum(label_array == 0)),
        n_fake=int(np.sum(label_array == 1)),
    )


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Mean and sample standard deviation.

    Args:
        values: At least one value.

    Returns:
        ``(mean, std)``; the std of a single value is 0.

    Raises:
        statistics.StatisticsError: If ``values`` is empty (a ``ValueError``).
    """
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def clean_cost(baseline: float, defended: float) -> float:
    """Clean-accuracy cost of a defense.

    Args:
        baseline: Metric of the undefended detector.
        defended: Metric of the defended detector.

    Returns:
        ``baseline - defended``; positive means the defense costs accuracy.
    """
    return baseline - defended
