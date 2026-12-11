from __future__ import annotations

import numpy as np
import pytest

from recbole3.evaluation import (
    AUCMetric,
    GAUCMetric,
    LogLossMetric,
    MRRMetric,
    MetricSpec,
    NDCGMetric,
    RankingEvalData,
    RecallMetric,
    RetrievalEvalData,
    create_builtin_metrics,
)


def test_gauc_weights_valid_groups_and_skips_single_class_groups() -> None:
    metric = GAUCMetric()
    eval_data = RankingEvalData(
        scores=np.array([0.65, 0.10, 0.20, 0.90, 0.70, 0.10]),
        labels=np.array([1.0, 0.0, 1.0, 1.0, 0.0, 0.0]),
        group_ids=np.array([20, 10, 10, 30, 20, 20]),
    )

    assert metric.compute(eval_data)["gauc"] == pytest.approx(0.7)


def test_gauc_returns_zero_when_no_group_has_both_classes_or_empty() -> None:
    metric = GAUCMetric()
    single_class = RankingEvalData(
        scores=np.array([0.20, 0.30, 0.40]),
        labels=np.array([1.0, 1.0, 0.0]),
        group_ids=np.array([1, 1, 2]),
    )
    empty = RankingEvalData(scores=np.array([]), labels=np.array([]), group_ids=np.array([]))

    assert metric.compute(single_class) == {"gauc": 0.0}
    assert metric.compute(empty) == {"gauc": 0.0}


def test_auc_handles_ties_perfect_reversed_and_degenerate_labels() -> None:
    metric = AUCMetric()
    tied = RankingEvalData(
        scores=np.array([0.8, 0.8, 0.2, 0.2]),
        labels=np.array([1.0, 0.0, 1.0, 0.0]),
        group_ids=np.array([0, 0, 0, 0]),
    )
    perfect = RankingEvalData(
        scores=np.array([0.9, 0.7, 0.2, 0.1]),
        labels=np.array([1.0, 1.0, 0.0, 0.0]),
        group_ids=np.array([0, 0, 0, 0]),
    )
    reversed_order = RankingEvalData(
        scores=np.array([0.1, 0.2, 0.8, 0.9]),
        labels=np.array([1.0, 1.0, 0.0, 0.0]),
        group_ids=np.array([0, 0, 0, 0]),
    )
    all_pos = RankingEvalData(
        scores=np.array([0.1, 0.9]),
        labels=np.array([1.0, 1.0]),
        group_ids=np.array([0, 0]),
    )
    empty = RankingEvalData(scores=np.array([]), labels=np.array([]), group_ids=np.array([]))

    assert metric.compute(tied)["auc"] == pytest.approx(0.5)
    assert metric.compute(perfect)["auc"] == pytest.approx(1.0)
    assert metric.compute(reversed_order)["auc"] == pytest.approx(0.0)
    assert metric.compute(all_pos)["auc"] == pytest.approx(0.0)
    assert metric.compute(empty)["auc"] == pytest.approx(0.0)


def test_logloss_computes_exact_clipped_empty_and_rejects_mismatched_lengths() -> None:
    metric = LogLossMetric()
    assert metric.higher_is_better is False
    assert metric.result_directions() == {"logloss": False}

    balanced = RankingEvalData(
        scores=np.array([0.5, 0.5]),
        labels=np.array([1.0, 0.0]),
        group_ids=np.array([0, 1]),
    )
    assert metric.compute(balanced)["logloss"] == pytest.approx(float(np.log(2.0)))

    # Extreme 0.0 / 1.0 predictions must be clipped to avoid inf / NaN.
    clipped = RankingEvalData(
        scores=np.array([0.0, 1.0]),
        labels=np.array([1.0, 0.0]),
        group_ids=np.array([0, 1]),
    )
    clipped_val = metric.compute(clipped)["logloss"]
    assert np.isfinite(clipped_val)
    assert clipped_val == pytest.approx(float(-np.log(1e-12)))

    empty = RankingEvalData(scores=np.array([]), labels=np.array([]), group_ids=np.array([]))
    assert metric.compute(empty) == {"logloss": 0.0}

    with pytest.raises(ValueError, match="matching lengths"):
        metric.compute(RankingEvalData(scores=np.array([0.5, 0.5]), labels=np.array([1.0]), group_ids=np.array([0, 1])))


def test_retrieval_metrics_ignore_rows_without_targets() -> None:
    eval_data = RetrievalEvalData(
        pred_item_ids=np.array([[1, 2, 3], [4, 5, 6]]),
        target_item_ids=np.array([[2, 9], [0, 0]]),
        target_mask=np.array([[True, False], [False, False]]),
    )

    recall = RecallMetric((1, 2, 3)).compute(eval_data)
    ndcg = NDCGMetric((1, 2, 3)).compute(eval_data)
    mrr = MRRMetric((1, 2, 3)).compute(eval_data)

    discount = 1.0 / np.log2(3.0)
    assert recall == {"recall@1": 0.0, "recall@2": 1.0, "recall@3": 1.0}
    assert ndcg["ndcg@1"] == pytest.approx(0.0)
    assert ndcg["ndcg@2"] == pytest.approx(discount)
    assert ndcg["ndcg@3"] == pytest.approx(discount)
    assert mrr["mrr@1"] == pytest.approx(0.0)
    assert mrr["mrr@2"] == pytest.approx(0.5)
    assert mrr["mrr@3"] == pytest.approx(0.5)


@pytest.mark.parametrize("metric_cls", [RecallMetric, NDCGMetric, MRRMetric])
def test_retrieval_metrics_reject_short_predictions_and_shape_mismatches(metric_cls) -> None:
    short_preds = RetrievalEvalData(
        pred_item_ids=np.array([[1, 2]]),
        target_item_ids=np.array([[2]]),
        target_mask=np.array([[True]]),
    )
    with pytest.raises(ValueError, match="at least 3 columns"):
        metric_cls((3,)).compute(short_preds)

    mismatched_targets = RetrievalEvalData(
        pred_item_ids=np.array([[1, 2, 3]]),
        target_item_ids=np.array([[2, 0]]),
        target_mask=np.array([[True]]),
    )
    with pytest.raises(ValueError, match="matching shapes"):
        metric_cls((1,)).compute(mismatched_targets)


def test_mrr_uses_first_relevant_rank_for_single_and_multi_target_rows() -> None:
    single_target = RetrievalEvalData(
        pred_item_ids=np.array([[1, 2, 3], [4, 5, 6]]),
        target_item_ids=np.array([[2], [9]]),
        target_mask=np.array([[True], [True]]),
    )
    single_result = MRRMetric((1, 3)).compute(single_target)
    assert single_result["mrr@1"] == pytest.approx(0.0)
    assert single_result["mrr@3"] == pytest.approx(0.25)

    # Row 0 hits at rank 1 and rank 2 -> reciprocal rank must be 1.0 (not 1.5!).
    # Row 1 hits at rank 2 and rank 3 -> reciprocal rank must be 0.5 (not 0.833!).
    multi_target = RetrievalEvalData(
        pred_item_ids=np.array([[10, 20, 30], [40, 50, 60]]),
        target_item_ids=np.array([[10, 20], [50, 60]]),
        target_mask=np.array([[True, True], [True, True]]),
    )
    multi_result = MRRMetric((1, 2, 3)).compute(multi_target)
    assert multi_result["mrr@1"] == pytest.approx(0.5)
    assert multi_result["mrr@2"] == pytest.approx(0.75)
    assert multi_result["mrr@3"] == pytest.approx(0.75)


def test_create_builtin_metrics_and_directions() -> None:
    ranking_metrics = create_builtin_metrics(
        (MetricSpec(name=" AUC "), MetricSpec(name="gauc"), MetricSpec(name="LogLoss")),
        protocol="labeled",
    )
    assert [type(m) for m in ranking_metrics] == [AUCMetric, GAUCMetric, LogLossMetric]
    directions = {}
    for metric in ranking_metrics:
        directions.update(metric.result_directions())
    assert directions == {"auc": True, "gauc": True, "logloss": False}

    retrieval_metrics = create_builtin_metrics(
        (MetricSpec(name="recall", ks=(1, 5)), MetricSpec(name="ndcg", ks=(5,)), MetricSpec(name="mrr", ks=(5,))),
        protocol="full",
    )
    assert [type(m) for m in retrieval_metrics] == [RecallMetric, NDCGMetric, MRRMetric]
    ret_directions = {}
    for metric in retrieval_metrics:
        ret_directions.update(metric.result_directions())
    assert ret_directions == {"recall@1": True, "recall@5": True, "ndcg@5": True, "mrr@5": True}


@pytest.mark.parametrize(
    ("spec", "protocol", "match"),
    [
        (MetricSpec(name="   "), "labeled", "cannot be empty"),
        (MetricSpec(name="unknown_metric"), "labeled", "Unsupported metric"),
        (MetricSpec(name="auc"), "full", "does not support eval protocol"),
        (MetricSpec(name="recall", ks=(5,)), "labeled", "does not support eval protocol"),
        (MetricSpec(name="recall", ks=()), "full", "at least one value"),
        (MetricSpec(name="ndcg", ks=(0,)), "sampled", "positive"),
    ],
)
def test_create_builtin_metrics_rejects_invalid_specs(spec: MetricSpec, protocol: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        create_builtin_metrics((spec,), protocol=protocol)  # type: ignore[arg-type]
