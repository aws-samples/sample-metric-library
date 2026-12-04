# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Characterization and regression tests for explicit aggregation."""

import dataclasses
import math
from fractions import Fraction
from unittest.mock import Mock

import numpy as np
import pytest

import metric_library.metrics  # noqa: F401 - registers built-in metrics
from metric_library.core.aggregation import (
    AggregationResult,
    AggregationSpec,
    Aggregator,
    EvaluationStatus,
    Matches,
    Median,
    NumericMean,
    Quantile,
    SampleOutput,
    SampleResult,
    SampleStatus,
    WeightedMean,
    aggregate,
    median,
    numeric_mean,
    prf,
    quantile,
    validate_fail_fast_sequence,
    weighted_mean,
)
from metric_library.core.base import Metric
from metric_library.core.data.text_data import TextData
from media_double import images
from metric_library.core.evaluation import (
    EvaluationConfiguration,
    MetricEvaluationResult,
)
from metric_library.core.matching import LabelSet
from metric_library.core.registry import MetricRegistry


class TestRmseDefinition:
    """Lock the RMSE aggregate: the mean of the per-sample values."""

    # Two four-value arrays against zeros: one large error in the first pair, a
    # constant error in the second.
    PREDICTIONS = (np.array([0.0, 0.0, 0.0, 4.0]), np.array([3.0, 3.0, 3.0, 3.0]))
    REFERENCES = (np.zeros(4), np.zeros(4))

    @staticmethod
    def _compute(name, predictions, references, **kwargs):
        # Deterministic metrics never touch the client, so a spec-less Mock
        # keeps the engine off Bedrock while still satisfying client_factory.
        return MetricRegistry.compute_metric(
            name,
            images(predictions),
            images(references),
            client_factory=Mock(spec=[]),
            **kwargs,
        )

    def test_rmse_is_the_mean_of_the_per_sample_rmse_values(self):
        result = self._compute(
            "RootMeanSquaredError", self.PREDICTIONS, self.REFERENCES
        )

        assert [sample.score for sample in result.samples] == [2.0, 3.0]
        assert result.aggregate.method == "numeric_mean"
        assert result.score == 2.5
        assert result.aggregate == numeric_mean(result.samples)

    def test_rmse_is_the_square_root_of_mse_per_sample_not_in_aggregate(self):
        rmse = self._compute("RootMeanSquaredError", self.PREDICTIONS, self.REFERENCES)
        mse = self._compute("MeanSquaredError", self.PREDICTIONS, self.REFERENCES)
        mae = self._compute("MeanAbsoluteError", self.PREDICTIONS, self.REFERENCES)

        assert [sample.score for sample in mse.samples] == [4.0, 9.0]
        assert mse.score == 6.5
        for rmse_sample, mse_sample in zip(rmse.samples, mse.samples):
            assert rmse_sample.score == pytest.approx(math.sqrt(mse_sample.score))
        # The mean of the per-sample values is below the pooled RMSE (2.5495).
        assert rmse.score == 2.5
        assert rmse.score < math.sqrt(mse.score)
        assert [sample.score for sample in mae.samples] == [1.0, 3.0]
        assert mae.score == 2.0


class PrfByDefaultMetric(Metric):
    """Fixture: 1.0 for equal text, else 0.0; the default aggregator is prf."""

    default_aggregation_method = "prf"

    def compute(self, sample, client):
        prediction = sample.prediction.get_raw_data()
        return float(prediction == sample.reference.get_raw_data())


class TestMetricDefaultAggregator:
    """A metric's default aggregator yields to an explicit request."""

    def test_prf_default_yields_to_a_caller_override(self, monkeypatch):
        monkeypatch.setitem(
            MetricRegistry.metrics, "prfbydefaultmetric", PrfByDefaultMetric
        )
        predictions = [TextData("a"), TextData("b")]
        references = [TextData("a"), TextData("c")]

        # The prf default needs an item matcher from the caller.
        default = MetricRegistry.compute_metric(
            "PrfByDefaultMetric",
            predictions,
            references,
            configuration=EvaluationConfiguration(matcher=LabelSet()),
            client_factory=Mock(spec=[]),
        )
        override = MetricRegistry.compute_metric(
            "PrfByDefaultMetric",
            predictions,
            references,
            configuration=EvaluationConfiguration(aggregation_method="numeric_mean"),
            client_factory=Mock(spec=[]),
        )

        assert default.aggregate.method == "prf"
        assert default.score == pytest.approx(1 / 3)
        assert override.aggregate.method == "numeric_mean"
        assert override.score == 0.5
        assert override.aggregate.values is None


def _completed(ordinal, score):
    return SampleResult(
        sample_id=str(ordinal),
        ordinal=ordinal,
        status=SampleStatus.COMPLETED,
        score=score,
    )


def _failed(ordinal, error="judge failed"):
    return SampleResult(
        sample_id=str(ordinal),
        ordinal=ordinal,
        status=SampleStatus.FAILED,
        error=error,
    )


def _skipped(ordinal):
    return SampleResult(
        sample_id=str(ordinal),
        ordinal=ordinal,
        status=SampleStatus.SKIPPED,
    )


def _completed_aggregate(score):
    return AggregationResult(
        method="numeric_mean",
        status=EvaluationStatus.COMPLETED,
        score=score,
        total_count=1,
        succeeded_count=1,
        failed_count=0,
        skipped_count=0,
        denominator=1,
        coverage=1.0,
    )


def _prf_aggregate(**overrides):
    """A one-sample completed ``prf`` aggregate; ``values`` is left out."""
    kwargs = dict(
        method="prf",
        status=EvaluationStatus.COMPLETED,
        score=0.5,
        total_count=1,
        succeeded_count=1,
        failed_count=0,
        skipped_count=0,
        denominator=1,
        coverage=1.0,
        spec=AggregationSpec(method="prf"),
    )
    kwargs.update(overrides)
    return AggregationResult(**kwargs)


# The match records of one class with one item: a pair with the full score, a
# predicted item without a reference item, a reference item without a
# predicted item.
TP = Matches(((1.0,),), 1, 1)
FP = Matches(((),), 1, 0)
FN = Matches((), 0, 1)


def _match_sample(ordinal, score, matches):
    """A completed sample carrying the match record of each of its classes."""
    return SampleResult(
        sample_id=str(ordinal),
        ordinal=ordinal,
        status=SampleStatus.COMPLETED,
        score=score,
        matches=matches,
    )


# The small fixture ``A, B, C`` vs ``A, B, D`` as per-sample match records.
SMALL_FIXTURE = (
    _match_sample(0, 1.0, {"a": TP}),
    _match_sample(1, 1.0, {"b": TP}),
    _match_sample(2, 0.0, {"c": FP, "d": FN}),
)

# ``a, a, a`` vs ``a, b, b`` as per-sample match records: the macro precision
# (1/6) is not the macro recall (0.5).
UNEVEN_FIXTURE = (
    _match_sample(0, 1.0, {"a": TP}),
    _match_sample(1, 0.0, {"a": FP, "b": FN}),
    _match_sample(2, 0.0, {"a": FP, "b": FN}),
)


def _assert_counts(result, *, total, succeeded, failed, skipped):
    assert result.total_count == total
    assert result.succeeded_count == succeeded
    assert result.failed_count == failed
    assert result.skipped_count == skipped
    assert result.total_count == succeeded + failed + skipped
    assert result.denominator == succeeded
    assert result.coverage == succeeded / total


class TestSampleResultContracts:
    """Reject impossible sample result states at construction."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {
                "status": SampleStatus.COMPLETED,
                "score": 0.5,
                "error": "unexpected",
            },
            {"status": SampleStatus.FAILED, "score": 0.5, "error": "failed"},
            {"status": SampleStatus.FAILED, "error": "   "},
            {"status": SampleStatus.SKIPPED, "error": "not an error"},
            {"status": SampleStatus.SKIPPED, "score": 0.5},
        ],
    )
    def test_invalid_state_is_rejected(self, kwargs):
        with pytest.raises(ValueError):
            SampleResult(sample_id="0", ordinal=0, **kwargs)

    @pytest.mark.parametrize(
        ("score", "exception"),
        [
            (True, TypeError),
            ("0.5", TypeError),
            (float("nan"), ValueError),
            (float("inf"), ValueError),
            (float("-inf"), ValueError),
        ],
    )
    def test_invalid_completed_score_is_rejected(self, score, exception):
        with pytest.raises(exception):
            _completed(0, score)

    @pytest.mark.parametrize("score", [-0.01, 1.01, 2.5])
    def test_finite_score_outside_unit_interval_is_accepted(self, score):
        result = SampleResult("0", 0, SampleStatus.COMPLETED, score=score)

        assert result.score == score

    def test_completed_details_are_stored_as_a_dict_copy(self):
        source = {"outcomes": {"a": "TP"}}

        result = SampleResult("0", 0, SampleStatus.COMPLETED, score=1.0, details=source)
        source["extra"] = "mutated afterwards"

        assert result.details == {"outcomes": {"a": "TP"}}
        assert result.details is not source

    def test_details_default_to_none(self):
        result = SampleResult("0", 0, SampleStatus.COMPLETED, score=1.0)

        assert result.details is None

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"status": SampleStatus.FAILED, "error": "failed"},
            {"status": SampleStatus.SKIPPED},
        ],
        ids=["failed", "skipped"],
    )
    def test_non_completed_samples_reject_details(self, kwargs):
        with pytest.raises(
            ValueError, match="non-completed samples cannot contain details"
        ):
            SampleResult("0", 0, details={"outcomes": {}}, **kwargs)

    @pytest.mark.parametrize(
        ("details", "message"),
        [
            (["x"], "details must be a mapping"),
            ({1: "x"}, "details keys must be strings"),
        ],
        ids=["list", "non-string-key"],
    )
    def test_invalid_details_are_rejected(self, details, message):
        with pytest.raises(TypeError, match=message):
            SampleResult("0", 0, SampleStatus.COMPLETED, score=1.0, details=details)

    @pytest.mark.parametrize(
        ("kwargs", "exception", "message"),
        [
            pytest.param(
                {
                    "status": SampleStatus.FAILED,
                    "error": "failed",
                    "matches": {"a": TP},
                },
                ValueError,
                "non-completed samples cannot contain matches",
                id="failed-sample",
            ),
            pytest.param(
                {
                    "status": SampleStatus.COMPLETED,
                    "score": 1.0,
                    "matches": {"a": "TP"},
                },
                TypeError,
                "matches must map class names to Matches",
                id="non-matches-value",
            ),
        ],
    )
    def test_invalid_matches_are_rejected(self, kwargs, exception, message):
        with pytest.raises(exception, match=message):
            SampleResult("0", 0, **kwargs)

    def test_a_failed_sample_keeps_its_error_category(self):
        result = SampleResult(
            "0",
            0,
            SampleStatus.FAILED,
            error="throttled",
            error_category="bedrock:ThrottlingException",
        )

        assert result.error_category == "bedrock:ThrottlingException"
        assert _failed(0).error_category is None

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            pytest.param(
                {"status": SampleStatus.COMPLETED, "score": 1.0},
                "only failed samples can contain an error category",
                id="completed",
            ),
            pytest.param(
                {"status": SampleStatus.SKIPPED},
                "only failed samples can contain an error category",
                id="skipped",
            ),
        ],
    )
    def test_only_a_failed_sample_has_an_error_category(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            SampleResult("0", 0, error_category="exception:ValueError", **kwargs)

    @pytest.mark.parametrize("category", ["", "  ", 1])
    def test_an_error_category_must_be_a_non_empty_string(self, category):
        with pytest.raises(ValueError, match="error_category must be a non-empty"):
            SampleResult(
                "0", 0, SampleStatus.FAILED, error="failed", error_category=category
            )


class TestSampleOutput:
    """Validate the score and the details that ``compute`` may return."""

    def test_stores_the_score_and_the_details(self):
        output = SampleOutput(0.5, {"outcomes": {}})

        assert output.score == 0.5
        assert output.details == {"outcomes": {}}

    def test_score_is_normalized_to_float(self):
        output = SampleOutput(Fraction(1, 2), {})

        assert output.score == 0.5
        assert type(output.score) is float

    @pytest.mark.parametrize(
        ("score", "details", "exception", "message"),
        [
            ("0.5", {}, TypeError, "score must be a real number"),
            (math.nan, {}, ValueError, "score must be finite"),
            (1.0, "x", TypeError, "details must be a mapping"),
            (1.0, {1: 2}, TypeError, "details keys must be strings"),
        ],
        ids=["string-score", "nan-score", "string-details", "non-string-key"],
    )
    def test_invalid_score_or_details_is_rejected(
        self, score, details, exception, message
    ):
        with pytest.raises(exception, match=message):
            SampleOutput(score, details)


class TestMatches:
    """Validate the match record of one class and count its pairs."""

    def test_rows_are_normalized_to_tuples(self):
        record = Matches([[1.0, 0.5], [0.0, 0.25]], 2, 2)

        assert record.scores == ((1.0, 0.5), (0.0, 0.25))

    @pytest.mark.parametrize(
        ("scores", "n_pred", "n_ref", "exception", "message"),
        [
            pytest.param(
                ((1.0,),),
                2,
                1,
                ValueError,
                "scores must have n_pred rows of n_ref scores",
                id="missing-row",
            ),
            pytest.param(
                ((1.0,),),
                1,
                2,
                ValueError,
                "scores must have n_pred rows of n_ref scores",
                id="short-row",
            ),
            pytest.param(
                (),
                -1,
                0,
                ValueError,
                "n_pred must be non-negative",
                id="negative-n-pred",
            ),
            pytest.param(
                (), 0, -1, ValueError, "n_ref must be non-negative", id="negative-n-ref"
            ),
            pytest.param(
                ((1.0,),),
                True,
                1,
                TypeError,
                "n_pred must be an integer",
                id="bool-n-pred",
            ),
            pytest.param(
                ((1.0,),),
                1,
                True,
                TypeError,
                "n_ref must be an integer",
                id="bool-n-ref",
            ),
            pytest.param(
                ((3.2,),),
                1,
                1,
                ValueError,
                "pair score must be between 0.0 and 1.0, got 3.2",
                id="score-above-one",
            ),
            pytest.param(
                ((-0.1,),),
                1,
                1,
                ValueError,
                "pair score must be between 0.0 and 1.0, got -0.1",
                id="score-below-zero",
            ),
            pytest.param(
                ((math.nan,),), 1, 1, ValueError, "score must be finite", id="nan-score"
            ),
            pytest.param(
                ((math.inf,),), 1, 1, ValueError, "score must be finite", id="inf-score"
            ),
        ],
    )
    def test_invalid_record_is_rejected(
        self, scores, n_pred, n_ref, exception, message
    ):
        with pytest.raises(exception) as exc:
            Matches(scores, n_pred, n_ref)

        assert str(exc.value) == message

    # In each 2 x 2 matrix, the pairs with the highest total score are not the
    # most pairs at the threshold.
    @pytest.mark.parametrize(
        ("scores", "threshold", "expected"),
        [
            pytest.param(((0.99, 0.49), (0.49, 0.0)), 0.4, 2, id="two-pairs-at-0.4"),
            pytest.param(((0.99, 0.49), (0.49, 0.0)), 0.5, 1, id="one-pair-at-0.5"),
            pytest.param(
                ((0.6, 0.45), (0.45, 0.0)), 0.5, 1, id="lower-pairs-do-not-block"
            ),
            pytest.param(((1.0, 0.62), (0.62, 0.38)), 0.5, 2, id="two-pairs-at-0.5"),
            pytest.param(((1.0, 0.62), (0.62, 0.38)), 0.8, 1, id="one-pair-at-0.8"),
            pytest.param(((), ()), 0.5, 0, id="predicted-items-only"),
        ],
    )
    def test_pair_count_is_the_most_one_to_one_pairs_at_the_threshold(
        self, scores, threshold, expected
    ):
        record = Matches(scores, len(scores), len(scores[0]))

        assert record.pair_count(threshold) == expected


class TestNumericMean:
    """Prove explicit denominator, coverage, and failure accounting."""

    def test_all_success_uses_exact_ordered_builtin_mean(self):
        scores = [1.0, 1e-16, 1e-16]

        result = numeric_mean(
            tuple(_completed(index, score) for index, score in enumerate(scores))
        )

        assert result.status is EvaluationStatus.COMPLETED
        assert result.score == sum(scores) / len(scores)
        _assert_counts(result, total=3, succeeded=3, failed=0, skipped=0)

    def test_one_completed_sample_is_enough_for_a_score(self):
        results = (_completed(0, 0.2), _failed(1), _skipped(2), _skipped(3))

        result = numeric_mean(results)

        assert result.status is EvaluationStatus.PARTIAL
        assert result.score == 0.2
        assert result.coverage == 0.25
        _assert_counts(result, total=4, succeeded=1, failed=1, skipped=2)

    def test_first_sample_failure_has_zero_denominator_and_coverage(self):
        result = numeric_mean((_failed(0), _skipped(1)))

        assert result.status is EvaluationStatus.FAILED
        assert result.score is None
        _assert_counts(result, total=2, succeeded=0, failed=1, skipped=1)

    def test_empty_results_are_rejected(self):
        with pytest.raises(ValueError, match="at least one sample result"):
            numeric_mean(())

    @pytest.mark.parametrize(
        "results",
        [
            pytest.param((_skipped(0), _failed(1)), id="skipped-before-failed"),
            pytest.param((_failed(0), _failed(1)), id="two-failed"),
        ],
    )
    def test_without_a_completed_sample_the_aggregate_fails(self, results):
        result = numeric_mean(results)

        assert result.status is EvaluationStatus.FAILED
        assert result.score is None

    def test_only_the_completed_samples_count_in_any_order(self):
        results = (_completed(0, 0.2), _failed(1), _completed(2, 0.8), _skipped(3))

        result = numeric_mean(results)

        assert result.status is EvaluationStatus.PARTIAL
        assert result.score == 0.5
        assert result.denominator == 2
        _assert_counts(result, total=4, succeeded=2, failed=1, skipped=1)

    def test_aggregate_dispatches_to_the_numeric_mean(self):
        # The engine's entry point, in both on_sample_error modes.
        results = (_completed(0, 0.2), _failed(1), _skipped(2), _skipped(3))

        assert aggregate(results, AggregationSpec()) == numeric_mean(results)

    def test_results_must_have_contiguous_ordinals_and_unique_ids(self):
        with pytest.raises(ValueError, match="contiguous ordinal"):
            numeric_mean((_completed(1, 0.5),))

        duplicate_id = SampleResult(
            sample_id="same",
            ordinal=0,
            status=SampleStatus.COMPLETED,
            score=0.5,
        )
        second_duplicate = SampleResult(
            sample_id="same",
            ordinal=1,
            status=SampleStatus.COMPLETED,
            score=0.5,
        )
        with pytest.raises(ValueError, match="IDs must be unique"):
            numeric_mean((duplicate_id, second_duplicate))


class TestValidateFailFastSequence:
    """The exported check of the stop-mode shape, which no aggregator calls."""

    @pytest.mark.parametrize(
        ("results", "message"),
        [
            ((_skipped(0), _failed(1)), "prior failure"),
            ((_failed(0), _failed(1)), "only one failed result"),
            (
                (_completed(0, 0.2), _failed(1), _completed(2, 0.8)),
                "completed results after failure",
            ),
        ],
    )
    def test_a_sequence_that_does_not_stop_at_its_failure_is_rejected(
        self, results, message
    ):
        with pytest.raises(ValueError, match=message):
            validate_fail_fast_sequence(results)

    def test_completed_then_one_failed_then_skipped_is_accepted(self):
        validate_fail_fast_sequence((_completed(0, 0.2), _failed(1), _skipped(2)))


class TestAggregationResultContracts:
    """Reject aggregate states the public aggregator can never produce."""

    @staticmethod
    def _failed_aggregate(succeeded_count, failed_count, skipped_count, **error):
        return AggregationResult(
            method="numeric_mean",
            status=EvaluationStatus.FAILED,
            score=None,
            total_count=succeeded_count + failed_count + skipped_count,
            succeeded_count=succeeded_count,
            failed_count=failed_count,
            skipped_count=skipped_count,
            denominator=succeeded_count,
            coverage=succeeded_count / (succeeded_count + failed_count + skipped_count),
            **error,
        )

    @pytest.mark.parametrize(
        ("succeeded_count", "failed_count", "skipped_count"),
        [
            pytest.param(3, 0, 0, id="all-completed"),
            pytest.param(2, 0, 1, id="completed-and-skipped"),
            pytest.param(2, 1, 1, id="completed-before-a-failed-one"),
        ],
    )
    def test_failed_status_requires_no_completed_sample(
        self, succeeded_count, failed_count, skipped_count
    ):
        # Completed samples give a score, in both on_sample_error modes.
        with pytest.raises(ValueError, match="requires no completed sample"):
            self._failed_aggregate(succeeded_count, failed_count, skipped_count)

    def test_a_failed_aggregation_with_an_error_keeps_its_completed_samples(self):
        result = self._failed_aggregate(
            2, 1, 0, error="'edits'", error_category="exception:KeyError"
        )

        assert result.status is EvaluationStatus.FAILED
        assert result.score is None
        _assert_counts(result, total=3, succeeded=2, failed=1, skipped=0)
        assert result.coverage == pytest.approx(2 / 3)

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            pytest.param(
                {"error": "", "error_category": "exception:KeyError"},
                "error must be a non-empty string",
                id="blank-error",
            ),
            pytest.param(
                {"error": "'edits'", "error_category": " "},
                "error_category must be a non-empty string",
                id="blank-category",
            ),
            pytest.param(
                {"error_category": "exception:KeyError"},
                "an error category requires an error",
                id="category-without-error",
            ),
        ],
    )
    def test_the_error_of_an_aggregation_is_checked(self, changes, message):
        with pytest.raises(ValueError, match=message):
            dataclasses.replace(self._failed_aggregate(0, 1, 0), **changes)

    def test_only_a_failed_aggregation_can_contain_an_error(self):
        with pytest.raises(ValueError, match="only a failed aggregation"):
            dataclasses.replace(_completed_aggregate(0.5), error="'edits'")

    def test_failed_status_accepts_several_failed_and_skipped_samples(self):
        result = AggregationResult(
            method="numeric_mean",
            status=EvaluationStatus.FAILED,
            score=None,
            total_count=3,
            succeeded_count=0,
            failed_count=2,
            skipped_count=1,
            denominator=0,
            coverage=0.0,
        )

        assert result.failed_count == 2

    @staticmethod
    def _scored_aggregate(status, succeeded_count, failed_count, skipped_count):
        total_count = succeeded_count + failed_count + skipped_count
        return AggregationResult(
            method="numeric_mean",
            status=status,
            score=0.5,
            total_count=total_count,
            succeeded_count=succeeded_count,
            failed_count=failed_count,
            skipped_count=skipped_count,
            denominator=succeeded_count,
            coverage=succeeded_count / total_count,
        )

    @pytest.mark.parametrize(
        ("succeeded_count", "failed_count", "skipped_count"),
        [
            pytest.param(0, 1, 1, id="none-completed"),
            pytest.param(1, 2, 1, id="some-completed"),
            pytest.param(3, 0, 1, id="one-skipped"),
        ],
    )
    def test_completed_status_requires_every_sample_to_complete(
        self, succeeded_count, failed_count, skipped_count
    ):
        with pytest.raises(ValueError, match="requires every sample to complete"):
            self._scored_aggregate(
                EvaluationStatus.COMPLETED, succeeded_count, failed_count, skipped_count
            )

    @pytest.mark.parametrize(
        ("succeeded_count", "failed_count", "skipped_count", "message"),
        [
            pytest.param(0, 1, 1, "requires a completed sample", id="none-completed"),
            pytest.param(
                3, 0, 0, "requires a sample that did not complete", id="all-completed"
            ),
        ],
    )
    def test_partial_status_requires_some_but_not_all_samples(
        self, succeeded_count, failed_count, skipped_count, message
    ):
        with pytest.raises(ValueError, match=message):
            self._scored_aggregate(
                EvaluationStatus.PARTIAL,
                succeeded_count,
                failed_count,
                skipped_count,
            )

    @pytest.mark.parametrize(
        ("failed_count", "skipped_count"),
        [
            pytest.param(1, 0, id="one-failed"),
            pytest.param(0, 1, id="one-skipped"),
            pytest.param(2, 1, id="failed-and-skipped"),
        ],
    )
    def test_partial_status_accepts_a_score_and_missing_samples(
        self, failed_count, skipped_count
    ):
        result = self._scored_aggregate(
            EvaluationStatus.PARTIAL, 1, failed_count, skipped_count
        )

        assert result.status is EvaluationStatus.PARTIAL
        assert result.score == 0.5

    def test_partial_status_cannot_lack_a_score(self):
        with pytest.raises(TypeError, match="score must be a real number"):
            AggregationResult(
                method="numeric_mean",
                status=EvaluationStatus.PARTIAL,
                score=None,
                total_count=2,
                succeeded_count=1,
                failed_count=1,
                skipped_count=0,
                denominator=1,
                coverage=0.5,
            )

    def test_the_status_values_are_completed_partial_and_failed(self):
        assert [status.value for status in EvaluationStatus] == [
            "completed",
            "partial",
            "failed",
        ]

    def test_failed_status_cannot_contain_a_score(self):
        with pytest.raises(ValueError, match="cannot contain a score"):
            AggregationResult(
                method="numeric_mean",
                status=EvaluationStatus.FAILED,
                score=0.5,
                total_count=2,
                succeeded_count=1,
                failed_count=1,
                skipped_count=0,
                denominator=1,
                coverage=0.5,
            )

    @pytest.mark.parametrize(
        ("score", "exception"),
        [
            (True, TypeError),
            ("0.5", TypeError),
            (float("nan"), ValueError),
            (float("inf"), ValueError),
            (float("-inf"), ValueError),
        ],
    )
    def test_invalid_completed_score_is_rejected(self, score, exception):
        with pytest.raises(exception):
            _completed_aggregate(score)

    @pytest.mark.parametrize("score", [-0.01, 1.01, 2.5])
    def test_finite_score_outside_unit_interval_is_accepted(self, score):
        result = _completed_aggregate(score)

        assert result.status is EvaluationStatus.COMPLETED
        assert result.score == score

    def test_coverage_rejects_boolean(self):
        with pytest.raises(TypeError, match="coverage must be a real number"):
            AggregationResult(
                method="numeric_mean",
                status=EvaluationStatus.COMPLETED,
                score=0.5,
                total_count=1,
                succeeded_count=1,
                failed_count=0,
                skipped_count=0,
                denominator=1,
                coverage=True,
            )

    def test_numeric_fields_are_normalized_to_float(self):
        result = AggregationResult(
            method="numeric_mean",
            status=EvaluationStatus.COMPLETED,
            score=np.float32(0.5),
            total_count=1,
            succeeded_count=1,
            failed_count=0,
            skipped_count=0,
            denominator=1,
            coverage=np.float64(1.0),
        )

        assert type(result.score) is float
        assert type(result.coverage) is float

    def test_numeric_aggregation_rejects_values(self):
        with pytest.raises(
            ValueError,
            match="values are allowed only for a completed or partial prf aggregation",
        ):
            AggregationResult(
                method="numeric_mean",
                status=EvaluationStatus.COMPLETED,
                score=0.5,
                total_count=1,
                succeeded_count=1,
                failed_count=0,
                skipped_count=0,
                denominator=1,
                coverage=1.0,
                values={"f1": 0.5},
            )

    def test_completed_prf_aggregation_requires_values(self):
        with pytest.raises(
            ValueError, match="completed or partial prf aggregation requires values"
        ):
            _prf_aggregate()

    def test_prf_values_must_be_a_dict(self):
        with pytest.raises(TypeError, match="values must be a dict"):
            _prf_aggregate(values=["f1"])

    def test_prf_values_f1_must_equal_the_score(self):
        with pytest.raises(ValueError, match=r"values\['f1'\] must equal score"):
            _prf_aggregate(score=0.5, values={"f1": 0.25})

    def test_failed_prf_aggregation_rejects_values(self):
        with pytest.raises(
            ValueError,
            match="values are allowed only for a completed or partial prf aggregation",
        ):
            _prf_aggregate(
                status=EvaluationStatus.FAILED,
                score=None,
                succeeded_count=0,
                failed_count=1,
                denominator=0,
                coverage=0.0,
                values={"f1": 0.5},
            )

    def test_completed_prf_aggregation_with_matching_values_constructs(self):
        result = _prf_aggregate(score=0.5, values={"f1": 0.5})

        assert result.status is EvaluationStatus.COMPLETED

    def test_partial_prf_aggregation_requires_values(self):
        partial = dict(
            status=EvaluationStatus.PARTIAL,
            total_count=2,
            failed_count=1,
            coverage=0.5,
        )

        with pytest.raises(
            ValueError, match="completed or partial prf aggregation requires values"
        ):
            _prf_aggregate(**partial)
        result = _prf_aggregate(**partial, values={"f1": 0.5})

        assert result.status is EvaluationStatus.PARTIAL
        assert result.values == {"f1": 0.5}
        assert result.values == {"f1": 0.5}
        assert result.denominator == result.succeeded_count
        assert type(result.denominator) is int


class TestAggregationSpec:
    """Reject unknown methods and ignored or incompatible parameters."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"method": "unknown"},
            {"method": "weighted_mean"},
            {"method": "weighted_mean", "weights": (1.0,), "quantile": 0.5},
            {"method": "median", "weights": (1.0,)},
            {"method": "quantile"},
            {"method": "quantile", "quantile": 0.5, "weights": (1.0,)},
        ],
    )
    def test_invalid_configuration_is_rejected(self, kwargs):
        with pytest.raises((TypeError, ValueError)):
            AggregationSpec(**kwargs)

    @pytest.mark.parametrize(
        "value",
        [True, float("nan"), float("inf"), -0.01, 1.01],
    )
    def test_quantile_parameter_is_strict(self, value):
        with pytest.raises((TypeError, ValueError)):
            AggregationSpec(method="quantile", quantile=value)

    def test_prf_constructs_without_parameters(self):
        spec = AggregationSpec(method="prf")

        assert spec.method == "prf"
        assert spec.weights is None
        assert spec.quantile is None

    @pytest.mark.parametrize(
        ("thresholds", "expected"),
        [
            pytest.param(None, (0.5,), id="default"),
            pytest.param((0.75, 0.5, 0.6), (0.75, 0.5, 0.6), id="given-order"),
        ],
    )
    def test_prf_thresholds_default_to_one_half_and_keep_the_given_order(
        self, thresholds, expected
    ):
        spec = AggregationSpec(method="prf", thresholds=thresholds)

        assert spec.thresholds == expected

    @pytest.mark.parametrize(
        ("kwargs", "exception", "message"),
        [
            pytest.param(
                {"method": "prf", "weights": (1.0,)},
                ValueError,
                "prf accepts only thresholds",
                id="weights-for-prf",
            ),
            pytest.param(
                {"method": "prf", "quantile": 0.5},
                ValueError,
                "prf accepts only thresholds",
                id="quantile-for-prf",
            ),
            *[
                pytest.param(
                    {"method": "prf", "thresholds": (threshold,)},
                    ValueError,
                    "thresholds must be greater than 0.0 and at most 1.0",
                    id=f"threshold-{threshold}",
                )
                for threshold in (0.0, 1.5, math.nan)
            ],
            pytest.param(
                {"method": "prf", "thresholds": (0.5, 0.5)},
                ValueError,
                "thresholds must be unique",
                id="duplicate-thresholds",
            ),
            pytest.param(
                {"method": "prf", "thresholds": ()},
                ValueError,
                "thresholds must not be empty",
                id="empty-thresholds",
            ),
            pytest.param(
                {"method": "prf", "thresholds": [0.5]},
                TypeError,
                "thresholds must be a tuple",
                id="list-thresholds",
            ),
            pytest.param(
                {"method": "median", "thresholds": (0.5,)},
                ValueError,
                "median does not accept aggregation parameters",
                id="thresholds-for-median",
            ),
        ],
    )
    def test_prf_parameters_are_rejected_with_exact_messages(
        self, kwargs, exception, message
    ):
        with pytest.raises(exception) as exc:
            AggregationSpec(**kwargs)

        assert str(exc.value) == message

    def test_method_and_result_method_must_match(self):
        with pytest.raises(ValueError, match="method must match"):
            AggregationResult(
                method="median",
                status=EvaluationStatus.COMPLETED,
                score=0.5,
                total_count=1,
                succeeded_count=1,
                failed_count=0,
                skipped_count=0,
                denominator=1,
                coverage=1.0,
            )


class TestWeightedMean:
    """Verify ordinal-aligned positive weights and weight-mass denominator."""

    def test_all_success_uses_weight_mass_denominator(self):
        result = weighted_mean(
            (_completed(0, 0.2), _completed(1, 0.8)),
            (1.0, 3.0),
        )

        assert result.method == "weighted_mean"
        assert result.score == (0.2 * 1.0 + 0.8 * 3.0) / 4.0
        assert result.denominator == 4.0
        assert type(result.denominator) is float
        assert result.spec.weights == (1.0, 3.0)
        assert result.coverage == 1.0

    def test_only_the_completed_samples_are_weighed(self):
        results = (_completed(0, 0.2), _failed(1), _completed(2, 0.8), _skipped(3))

        result = weighted_mean(results, (1.0, 100.0, 3.0, 100.0))

        assert result.status is EvaluationStatus.PARTIAL
        assert result.score == (0.2 * 1.0 + 0.8 * 3.0) / 4.0
        assert result.denominator == 4.0

    def test_first_sample_failure_has_float_zero_denominator(self):
        result = weighted_mean((_failed(0), _skipped(1)), (1.0, 2.0))

        assert result.status is EvaluationStatus.FAILED
        assert result.denominator == 0.0
        assert type(result.denominator) is float

    def test_weight_count_must_match_all_samples(self):
        with pytest.raises(ValueError, match="one-for-one"):
            weighted_mean((_completed(0, 0.5), _completed(1, 0.5)), (1.0,))

    @pytest.mark.parametrize(
        "weight",
        [True, "1", float("nan"), float("inf"), 0.0, -1.0],
    )
    def test_invalid_weight_is_rejected(self, weight):
        with pytest.raises((TypeError, ValueError)):
            weighted_mean((_completed(0, 0.5),), (weight,))

    def test_overflowing_weight_sum_is_rejected(self):
        with pytest.raises(ValueError, match="weight sum must be finite"):
            weighted_mean(
                (_completed(0, 0.5), _completed(1, 0.5)),
                (1e308, 1e308),
            )


class TestMedianAndQuantile:
    """Verify median and inclusive type-7 quantile semantics."""

    @pytest.mark.parametrize(
        ("scores", "expected"),
        [
            ([0.9, 0.1, 0.5], 0.5),
            ([0.9, 0.1], 0.5),
            ([0.4], 0.4),
        ],
    )
    def test_median(self, scores, expected):
        result = median(
            tuple(_completed(index, score) for index, score in enumerate(scores))
        )

        assert result.method == "median"
        assert result.score == expected
        assert result.denominator == len(scores)

    @pytest.mark.parametrize(
        ("q", "expected"),
        [
            (0.0, 0.0),
            (0.25, 0.3),
            (0.5, 0.6),
            (1.0, 1.0),
        ],
    )
    def test_quantile_uses_inclusive_linear_interpolation(self, q, expected):
        scores = [0.0, 0.4, 0.8, 1.0]

        result = quantile(
            tuple(_completed(index, score) for index, score in enumerate(scores)),
            q,
        )

        assert result.method == "quantile"
        assert result.score == pytest.approx(expected)
        assert result.denominator == 4
        assert result.spec.quantile == q

    def test_quantile_singleton_returns_the_value(self):
        for q in (0.0, 0.25, 0.5, 1.0):
            assert quantile((_completed(0, 0.7),), q).score == 0.7

    def test_median_and_quantile_take_only_the_completed_scores(self):
        results = (
            _completed(0, 0.9),
            _failed(1),
            _completed(2, 0.1),
            _completed(3, 0.5),
        )

        middle = median(results)
        top = quantile(results, 1.0)

        assert (middle.status, middle.score, middle.denominator) == (
            EvaluationStatus.PARTIAL,
            0.5,
            3,
        )
        assert (top.status, top.score) == (EvaluationStatus.PARTIAL, 0.9)


class MeanOfSquares(Aggregator):
    """The mean of the squared completed scores; records the samples of each call."""

    name = "mean_of_squares"

    def __init__(self):
        self.calls = []

    def reduce(self, completed):
        self.calls.append(completed)
        return sum(sample.score**2 for sample in completed) / len(completed)


@dataclasses.dataclass(frozen=True)
class ShareAtLeast(Aggregator):
    """The share of the completed scores of ``threshold`` or more."""

    threshold: float
    name = "share_at_least"

    def reduce(self, completed):
        return sum(s.score >= self.threshold for s in completed) / len(completed)


class Returns(Aggregator):
    """Returns ``value`` from ``reduce``, whatever it is."""

    name = "returns"

    def __init__(self, value):
        self.value = value

    def reduce(self, completed):
        return self.value


class TestCustomAggregator:
    """A custom Aggregator reduces the completed samples; aggregation counts the rest."""

    def test_reduces_the_completed_samples_in_input_order(self):
        results = (
            _completed(0, 0.5),
            _failed(1),
            _completed(2, 1.0),
            _skipped(3),
        )
        aggregator = MeanOfSquares()
        spec = AggregationSpec(method="mean_of_squares", aggregator=aggregator)

        result = aggregate(results, spec)

        assert aggregator.calls == [(results[0], results[2])]
        assert result.method == "mean_of_squares"
        assert result.spec.aggregator is aggregator
        assert result.status is EvaluationStatus.PARTIAL
        assert result.score == pytest.approx(0.625)
        assert result.denominator == 2
        assert result.coverage == 0.5
        assert result.values is None
        _assert_counts(result, total=4, succeeded=2, failed=1, skipped=1)

    def test_every_completed_sample_gives_a_completed_aggregate(self):
        result = aggregate((_completed(0, 0.2), _completed(1, 0.4)), MeanOfSquares())

        assert result.status is EvaluationStatus.COMPLETED
        assert result.score == pytest.approx(0.1)
        assert result.coverage == 1.0

    def test_reduce_is_not_called_when_no_sample_completed(self):
        aggregator = MeanOfSquares()

        result = aggregate((_failed(0), _skipped(1)), aggregator)

        assert aggregator.calls == []
        assert result.status is EvaluationStatus.FAILED
        assert result.score is None
        assert result.denominator == 0

    def test_an_aggregator_is_its_spec(self):
        results = (_completed(0, 0.1), _completed(1, 0.9), _completed(2, 0.6))
        aggregator = ShareAtLeast(0.5)

        result = aggregate(results, aggregator)

        assert result == aggregate(
            results, AggregationSpec(method="share_at_least", aggregator=aggregator)
        )
        assert result.score == pytest.approx(2 / 3)
        # A frozen dataclass compares by its parameters.
        assert result == aggregate(results, ShareAtLeast(0.5))
        assert result != aggregate(results, ShareAtLeast(0.7))

    @pytest.mark.parametrize(
        ("value", "error", "message"),
        [
            (float("nan"), ValueError, "must return a finite score, got nan"),
            (float("inf"), ValueError, "must return a finite score, got inf"),
            (10**400, ValueError, "must return a finite score"),
            ("0.5", TypeError, "must return a real number, got '0.5'"),
            (True, TypeError, "must return a real number, got True"),
            (None, TypeError, "must return a real number, got None"),
        ],
    )
    def test_reduce_must_return_a_finite_real(self, value, error, message):
        with pytest.raises(error, match=f"aggregator 'returns' {message}"):
            aggregate((_completed(0, 0.5),), Returns(value))

    def test_a_real_number_is_stored_as_a_float(self):
        result = aggregate((_completed(0, 0.5),), Returns(Fraction(1, 4)))

        assert result.score == 0.25
        assert isinstance(result.score, float)

    def test_an_error_in_reduce_reaches_the_caller(self):
        class Broken(Aggregator):
            name = "broken"

            def reduce(self, completed):
                raise ZeroDivisionError("division by zero")

        with pytest.raises(ZeroDivisionError, match="division by zero"):
            aggregate((_completed(0, 0.5),), Broken())

    def test_a_subclass_without_reduce_cannot_be_created(self):
        class NoReduce(Aggregator):
            name = "no_reduce"

        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            NoReduce()

    def test_a_custom_name_without_its_aggregator_is_unknown(self):
        with pytest.raises(ValueError, match="unknown aggregation method"):
            AggregationSpec(method="mean_of_squares")

    @pytest.mark.parametrize(
        ("kwargs", "error", "message"),
        [
            pytest.param(
                {"method": "mean_of_squares", "aggregator": MeanOfSquares},
                TypeError,
                r"not the class MeanOfSquares; use MeanOfSquares\(\)",
                id="class-not-instance",
            ),
            pytest.param(
                {"method": "x", "aggregator": len},
                TypeError,
                "aggregator must be an Aggregator",
                id="not-an-aggregator",
            ),
            pytest.param(
                {"method": "median", "aggregator": MeanOfSquares()},
                ValueError,
                "method must be the aggregator name 'mean_of_squares', got 'median'",
                id="method-is-not-the-name",
            ),
            pytest.param(
                {
                    "method": "mean_of_squares",
                    "aggregator": MeanOfSquares(),
                    "quantile": 0.5,
                },
                ValueError,
                "mean_of_squares does not accept aggregation parameters",
                id="parameters",
            ),
        ],
    )
    def test_spec_rejects_a_wrong_aggregator(self, kwargs, error, message):
        with pytest.raises(error, match=message):
            AggregationSpec(**kwargs)

    def test_aggregate_refuses_a_class_as_the_spec_does(self):
        with pytest.raises(
            TypeError, match=r"not the class MeanOfSquares; use MeanOfSquares\(\)"
        ):
            aggregate((_completed(0, 0.5),), MeanOfSquares)

    @pytest.mark.parametrize(
        ("name", "error", "message"),
        [
            (None, TypeError, "NamedAs must set name to a string"),
            ("", ValueError, "must have lowercase letters, digits and underscores"),
            ("Pooled", ValueError, "must have lowercase letters"),
            ("pooled-wer", ValueError, "must have lowercase letters"),
            ("pooled wer", ValueError, "must have lowercase letters"),
            ("1st", ValueError, "must have lowercase letters"),
            ("median", ValueError, "'median' is a built-in aggregator"),
            ("prf", ValueError, "'prf' is a built-in aggregator"),
        ],
    )
    def test_aggregator_names_follow_the_built_in_style(self, name, error, message):
        class NamedAs(Aggregator):
            def reduce(self, completed):
                return 0.0

        if name is not None:
            NamedAs.name = name

        with pytest.raises(error, match=message):
            aggregate((_completed(0, 0.5),), NamedAs())


# Completed, failed, completed, completed, skipped: the completed scores are
# 0.9, 0.1 and 0.5 at ordinals 0, 2 and 3.
MIXED_RESULTS = (
    _completed(0, 0.9),
    _failed(1),
    _completed(2, 0.1),
    _completed(3, 0.5),
    _skipped(4),
)
FIVE_WEIGHTS = (1.0, 2.0, 3.0, 4.0, 5.0)


class TestBuiltInAggregatorClasses:
    """The four numeric built-ins are Aggregator subclasses, like a custom one."""

    def test_the_classes_carry_the_built_in_names(self):
        classes = (NumericMean, WeightedMean, Median, Quantile)

        assert [c.name for c in classes] == [
            "numeric_mean",
            "weighted_mean",
            "median",
            "quantile",
        ]
        assert all(issubclass(c, Aggregator) for c in classes)

    @pytest.mark.parametrize(
        ("aggregator", "function_result", "spec"),
        [
            pytest.param(
                NumericMean(),
                numeric_mean(MIXED_RESULTS),
                AggregationSpec(),
                id="numeric_mean",
            ),
            pytest.param(
                WeightedMean(FIVE_WEIGHTS),
                weighted_mean(MIXED_RESULTS, FIVE_WEIGHTS),
                AggregationSpec(method="weighted_mean", weights=FIVE_WEIGHTS),
                id="weighted_mean",
            ),
            pytest.param(
                Median(),
                median(MIXED_RESULTS),
                AggregationSpec(method="median"),
                id="median",
            ),
            pytest.param(
                Quantile(0.25),
                quantile(MIXED_RESULTS, 0.25),
                AggregationSpec(method="quantile", quantile=0.25),
                id="quantile",
            ),
        ],
    )
    def test_a_class_gives_the_result_of_its_function_and_spec(
        self, aggregator, function_result, spec
    ):
        result = aggregate(MIXED_RESULTS, aggregator)

        assert result == function_result
        assert result == aggregate(MIXED_RESULTS, spec)
        assert result.method == aggregator.name
        assert result.status is EvaluationStatus.PARTIAL
        # The spec holds a built-in as its method and parameters.
        assert result.spec == spec
        assert result.spec.aggregator is None

    def test_the_scores_of_the_classes(self):
        scores = {
            name: aggregate(MIXED_RESULTS, aggregator).score
            for name, aggregator in (
                ("numeric_mean", NumericMean()),
                ("weighted_mean", WeightedMean(FIVE_WEIGHTS)),
                ("median", Median()),
                ("quantile", Quantile(0.25)),
            )
        }

        assert scores == pytest.approx(
            {
                "numeric_mean": 0.5,
                # (0.9 * 1 + 0.1 * 3 + 0.5 * 4) / (1 + 3 + 4)
                "weighted_mean": 3.2 / 8,
                "median": 0.5,
                # Sorted 0.1, 0.5, 0.9: position 0.5, halfway from 0.1 to 0.5.
                "quantile": 0.3,
            }
        )

    def test_weighted_mean_reports_the_weight_sum_of_the_completed_samples(self):
        result = aggregate(MIXED_RESULTS, WeightedMean(FIVE_WEIGHTS))

        assert result.denominator == 8.0
        assert isinstance(result.denominator, float)

    def test_a_built_in_instance_in_a_spec_becomes_its_method_and_parameters(self):
        spec = AggregationSpec(method="weighted_mean", aggregator=WeightedMean((1, 2)))

        assert spec == AggregationSpec(method="weighted_mean", weights=(1.0, 2.0))
        assert spec.aggregator is None
        assert all(isinstance(weight, float) for weight in spec.weights)
        assert AggregationSpec(
            method="quantile", aggregator=Quantile(0.25)
        ) == AggregationSpec(method="quantile", quantile=0.25)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            pytest.param(
                {"method": "quantile", "quantile": 0.5, "aggregator": Quantile(0.25)},
                "set the parameters of quantile on the aggregator or on the spec, "
                "not both",
                id="parameters-twice",
            ),
            pytest.param(
                {"method": "median", "aggregator": Quantile(0.5)},
                "method must be the aggregator name 'quantile', got 'median'",
                id="method-of-another-aggregator",
            ),
            pytest.param(
                {"aggregator": Quantile(0.5)},
                "method must be the aggregator name 'quantile', got 'numeric_mean'",
                id="method-left-out",
            ),
        ],
    )
    def test_spec_rejects_a_conflicting_built_in_instance(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            AggregationSpec(**kwargs)

    @pytest.mark.parametrize(
        ("build", "error", "message"),
        [
            (lambda: Quantile(1.5), ValueError, "quantile must be between 0.0 and 1.0"),
            (lambda: Quantile("0.5"), TypeError, "quantile must be a real number"),
            (lambda: WeightedMean([1.0]), TypeError, "weights must be a tuple"),
            (
                lambda: WeightedMean((1.0, 0.0)),
                ValueError,
                "weights must be strictly positive",
            ),
            (
                lambda: WeightedMean((math.inf,)),
                ValueError,
                "weights must be finite",
            ),
        ],
    )
    def test_a_class_checks_its_own_parameters(self, build, error, message):
        with pytest.raises(error, match=message):
            build()

    def test_weights_must_cover_every_sample(self):
        with pytest.raises(ValueError, match="weights must align one-for-one"):
            aggregate(MIXED_RESULTS, WeightedMean((1.0, 2.0)))

    def test_instances_compare_and_hash_by_their_parameters(self):
        assert Quantile(0.5) == Quantile(0.5)
        assert Quantile(0.5) != Quantile(0.6)
        assert len({Quantile(0.5), Quantile(0.5), Median(), Median()}) == 2
        assert NumericMean() != Median()

    def test_a_subclass_of_a_built_in_needs_its_own_name(self):
        class SameName(Median):
            pass

        class LowerMedian(Median):
            name = "lower_median"

        with pytest.raises(ValueError, match="'median' is a built-in aggregator"):
            aggregate(MIXED_RESULTS, SameName())

        # With its own name, a subclass is a custom aggregator that reuses the
        # built-in reduce.
        result = aggregate(MIXED_RESULTS, LowerMedian())
        assert result.method == "lower_median"
        assert result.score == median(MIXED_RESULTS).score
        assert result.spec.aggregator == LowerMedian()

    def test_a_renamed_subclass_of_weighted_mean_keeps_its_weights(self):
        class PriorityWeights(WeightedMean):
            name = "priority_weights"

        result = aggregate(MIXED_RESULTS, PriorityWeights(FIVE_WEIGHTS))

        built_in = weighted_mean(MIXED_RESULTS, FIVE_WEIGHTS)
        assert result.method == "priority_weights"
        assert result.score == built_in.score
        # The denominator is the weight sum of the completed samples, not 3.
        assert result.denominator == built_in.denominator == 8.0
        # The weights must cover every sample, as those of weighted_mean do.
        with pytest.raises(ValueError, match="weights must align one-for-one"):
            aggregate(MIXED_RESULTS, PriorityWeights((1.0, 2.0)))


class TestPrfAggregators:
    """Count per-class pairs over completed samples into precision, recall and F1."""

    def test_prf_averages_the_per_class_table_of_the_small_fixture(self):
        result = prf(SMALL_FIXTURE)
        values = result.values

        assert result.method == "prf"
        assert result.status is EvaluationStatus.COMPLETED
        assert values["threshold"] == 0.5
        assert values["precision"] == 0.5
        assert values["recall"] == 0.5
        assert values["f1"] == 0.5
        assert set(values) == {"threshold", "precision", "recall", "f1", "per_class"}
        assert list(values["per_class"]) == ["a", "b", "c", "d"]
        assert values["per_class"]["a"] == {
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "tp": 1,
            "fp": 0,
            "fn": 0,
            "tn": 2,
            "support": 1,
        }
        assert values["per_class"]["b"] == values["per_class"]["a"]
        assert values["per_class"]["c"] == {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "tp": 0,
            "fp": 1,
            "fn": 0,
            "tn": 2,
            "support": 0,
        }
        assert values["per_class"]["d"] == {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": 1,
            "tn": 2,
            "support": 1,
        }
        assert result.score == values["f1"]
        assert result.denominator == 3
        assert result.coverage == 1.0
        _assert_counts(result, total=3, succeeded=3, failed=0, skipped=0)

    def test_per_class_counts_add_up_to_the_completed_count(self):
        per_class = prf(SMALL_FIXTURE).values["per_class"]

        assert set(per_class) == {"a", "b", "c", "d"}
        for counts in per_class.values():
            assert counts["tp"] + counts["fp"] + counts["fn"] + counts["tn"] == 3
            assert counts["support"] == counts["tp"] + counts["fn"]

    def test_no_completed_sample_reports_the_numeric_mean_counts_without_values(
        self,
    ):
        samples = (_failed(0), _failed(1), _skipped(2))

        result = aggregate(samples, AggregationSpec(method="prf"))

        assert result.status is EvaluationStatus.FAILED
        assert result.score is None
        assert result.values is None
        baseline = numeric_mean(samples)
        _assert_counts(result, total=3, succeeded=0, failed=2, skipped=1)
        assert (result.succeeded_count, result.failed_count, result.skipped_count) == (
            baseline.succeeded_count,
            baseline.failed_count,
            baseline.skipped_count,
        )
        assert result.denominator == baseline.denominator
        assert result.coverage == baseline.coverage

    def test_only_the_completed_samples_count(self):
        samples = (
            _match_sample(0, 1.0, {"a": TP}),
            _failed(1),
            _match_sample(2, 0.0, {"c": FP, "d": FN}),
        )

        result = prf(samples)

        assert result.status is EvaluationStatus.PARTIAL
        per_class = result.values["per_class"]
        assert list(per_class) == ["a", "c", "d"]
        # The failed sample is neither a true negative nor any other count.
        assert [counts["tn"] for counts in per_class.values()] == [1, 1, 1]
        assert result.score == pytest.approx(1 / 3)
        _assert_counts(result, total=3, succeeded=2, failed=1, skipped=0)

    def test_completed_sample_without_matches_is_rejected(self):
        samples = (_completed(0, 1.0), _completed(1, 0.0))

        with pytest.raises(ValueError) as exc:
            prf(samples)

        assert str(exc.value) == "prf requires per-sample matches"

    def test_empty_matches_everywhere_are_rejected(self):
        samples = (_match_sample(0, 1.0, {}), _match_sample(1, 1.0, {}))

        with pytest.raises(ValueError) as exc:
            prf(samples)

        assert str(exc.value) == "no items in any prediction or reference"

    def test_two_thresholds_add_by_threshold_in_the_given_order(self):
        # One pair with the score 0.6: no pair at 0.8, one pair at 0.5.
        samples = (_match_sample(0, 1.0, {"car": Matches(((0.6,),), 1, 1)}),)

        result = prf(samples, thresholds=(0.8, 0.5))
        by_threshold = result.values["by_threshold"]
        top_level = {
            key: value for key, value in result.values.items() if key != "by_threshold"
        }

        assert [entry["threshold"] for entry in by_threshold] == [0.8, 0.5]
        assert [entry["f1"] for entry in by_threshold] == [0.0, 1.0]
        assert top_level == by_threshold[0]
        assert result.score == 0.0
        assert prf(samples, thresholds=(0.5,)).values == by_threshold[1]

    def test_tn_counts_only_the_samples_without_the_class(self):
        # Two predicted and two reference cars in the first sample, no item in
        # the second. One pair reaches 0.5, so tp + fp + fn (3) is more than
        # the sample count (2), and tn is the one sample without cars.
        cars = Matches(((0.9, 0.0), (0.0, 0.3)), 2, 2)
        samples = (_match_sample(0, 0.5, {"car": cars}), _match_sample(1, 1.0, {}))

        counts = prf(samples).values["per_class"]["car"]

        assert cars.pair_count(0.5) == 1
        assert (counts["tp"], counts["fp"], counts["fn"]) == (1, 1, 1)
        assert counts["tn"] == 1

    def test_metric_evaluation_result_accepts_a_matching_prf_aggregate(self):
        aggregate = prf(UNEVEN_FIXTURE)
        assert aggregate.values["precision"] == pytest.approx(1 / 6)
        assert aggregate.values["recall"] == 0.5
        assert aggregate.values["f1"] == pytest.approx(0.25)

        result = MetricEvaluationResult("m", UNEVEN_FIXTURE, aggregate)

        assert result.status is EvaluationStatus.COMPLETED
        assert result.score == aggregate.values["f1"]
        assert result.aggregate == aggregate

    def test_aggregation_result_rejects_a_score_that_differs_from_f1(self):
        aggregate = prf(SMALL_FIXTURE)

        with pytest.raises(ValueError, match=r"values\['f1'\] must equal score"):
            dataclasses.replace(aggregate, score=0.75)
