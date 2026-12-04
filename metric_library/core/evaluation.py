# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Engine functions: score every sample of one metric with retries and
aggregate the per-sample results. The registry calls ``evaluate_metric``.
The engine builds the Bedrock client when a metric first reads it.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from numbers import Real
from typing import Callable, Literal

from botocore.exceptions import (
    ClientError,
    ConnectionClosedError,
    ConnectTimeoutError,
    CredentialRetrievalError,
    EndpointConnectionError,
    NoCredentialsError,
    PartialCredentialsError,
    ProfileNotFound,
    ReadTimeoutError,
    SSOTokenLoadError,
    TokenRetrievalError,
    UnauthorizedSSOTokenError,
)

from .aggregation import (
    AggregationMethod,
    AggregationResult,
    AggregationSpec,
    Aggregator,
    EvaluationStatus,
    Matches,
    SampleOutput,
    SampleResult,
    SampleStatus,
    _aggregation_failure,
    aggregate as aggregate_samples,
)
from .base import Metric
from .bedrock_client import MAX_POOL_CONNECTIONS, BedrockClient
from .input_policy import InputPolicy
from .data import DataType, Modality
from .data.text_data import TextData
from .llm_metric import LLMBatchMetric, LLMMetric
from .matching import Matcher, WholeValue
from .multiplicity import Multiplicity

logger = logging.getLogger(__name__)


# Upper bounds keep ``multiplier ** (max_attempts - 1)`` far below float
# overflow (5 ** 9), so the backoff formula needs no special cases.
MAX_ATTEMPTS_LIMIT = 10
MULTIPLIER_LIMIT = 5.0

# How many samples of a thread-safe metric are scored at the same time, by
# default and at most. The limit is the connection pool of the client the
# workers share, so that every worker has a pooled connection.
DEFAULT_MAX_WORKERS = 4
MAX_WORKERS_LIMIT = MAX_POOL_CONNECTIONS

# The error category of a sample that Bedrock still throttled after its
# retries. Fewer workers send fewer requests a minute, so the advice for a
# metric that several workers scored is to lower max_workers.
THROTTLED_CATEGORY = "bedrock:ThrottlingException"

# How many lines about its failed samples and retried attempts one metric logs
# at WARNING; the later ones go to DEBUG.
SAMPLE_LOG_LIMIT = 10

# One ``compute_matrix`` call scores at most this many predicted items and
# this many reference items.
MATRIX_BLOCK_SIZE = 10


def _normalize_timing_value(field_name: str, value: Real) -> float:
    """Return one retry timing value as a finite float."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{field_name} must be a real number")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{field_name} must be finite")
    return normalized


def _as_items(value: object) -> tuple:
    """Normalize one role's value: ``None`` to ``()``, one item to a one-tuple."""
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return (value,)


@dataclass(frozen=True, init=False)
class EvaluationSample:
    """One aligned sample passed to ``Metric.compute``.

    Every role is stored as a tuple of ``DataType`` items: ``predictions``,
    ``references``, ``prompts`` and ``contexts``. A role may be supplied as
    ``None``, one item or a sequence of items and is normalized on
    construction, so one item and a one-tuple are the same sample; an omitted
    role is the empty tuple. How many items a role may carry is the metric's
    declaration (``Multiplicity``), enforced by its input validation.

    ``prediction``, ``reference`` and ``prompt`` read the one item of a role
    (``None`` when the role is empty), which is all a metric that scores one
    value per role ever needs. A metric that reads several items uses the
    plural tuples.
    """

    sample_id: str
    ordinal: int
    predictions: tuple[DataType, ...]
    references: tuple[DataType, ...]
    prompts: tuple[DataType, ...]
    contexts: tuple[DataType, ...]

    def __init__(
        self,
        sample_id: str,
        ordinal: int,
        prediction: object = None,
        reference: object = None,
        prompt: object = None,
        contexts: tuple[DataType, ...] = (),
    ) -> None:
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError("sample_id must be a non-empty string")
        if isinstance(ordinal, bool) or not isinstance(ordinal, int):
            raise TypeError("ordinal must be an integer")
        if ordinal < 0:
            raise ValueError("ordinal must be non-negative")
        if not isinstance(contexts, tuple):
            raise TypeError("contexts must be a tuple")
        object.__setattr__(self, "sample_id", sample_id)
        object.__setattr__(self, "ordinal", ordinal)
        object.__setattr__(self, "predictions", _as_items(prediction))
        object.__setattr__(self, "references", _as_items(reference))
        object.__setattr__(self, "prompts", _as_items(prompt))
        object.__setattr__(self, "contexts", contexts)

    @property
    def prediction(self) -> DataType | None:
        """The one prediction item; see ``predictions`` when there are several."""
        return self._single("prediction", self.predictions)

    @property
    def reference(self) -> DataType | None:
        """The one reference item, or ``None`` when the role is empty."""
        return self._single("reference", self.references)

    @property
    def prompt(self) -> DataType | None:
        """The one prompt item, or ``None`` when the role is empty."""
        return self._single("prompt", self.prompts)

    @staticmethod
    def _single(role: str, items: tuple[DataType, ...]) -> DataType | None:
        if len(items) > 1:
            raise ValueError(
                f"the sample carries {len(items)} {role} items; read sample.{role}s"
            )
        return items[0] if items else None


@dataclass(frozen=True)
class EvaluationConfiguration:
    """Caller overrides for one metric evaluation.

    ``max_attempts`` is how many times one sample may be scored before it is
    recorded as failed.

    ``on_sample_error`` sets what a failed sample does. With ``"continue"``,
    the default, the other samples are still scored, and the aggregate is
    PARTIAL with the score of the completed samples, whatever their
    share; it is FAILED only when no sample completed. The scoring stops
    early, and the samples it has not scored are SKIPPED, only when a sample
    fails with an error that every later sample would hit too, such as
    expired credentials, a model without access or a wrong model ID. With
    ``"stop"``, a sample that fails stops the evaluation: later samples are
    skipped, and the aggregate is PARTIAL with the score of the earlier
    samples, or FAILED when the first sample failed. In both modes the
    aggregate is COMPLETED only when every sample completed.

    Retries wait ``min(max_delay, initial_delay * multiplier ** (n - 1))``
    seconds after the ``n``-th failed attempt.

    ``aggregation_method`` is the name of a built-in aggregator or an
    ``Aggregator`` instance: a built-in one, such as ``Quantile(0.9)``, or a
    custom one. When it is set, construction validates it together with
    ``weights``, ``quantile`` and ``thresholds`` through ``AggregationSpec``;
    an instance holds its own parameters and takes none of these.
    ``resolve`` validates the weight count against the sample count, and
    validates parameters given without a method against the metric's default
    aggregator, which is a name or an instance too.

    ``matcher`` gives the items of each value to the metric. ``WholeValue``,
    the default, scores each sample as it is. ``LabelSet`` and ``ListItems``
    score each candidate pair of items and require the ``prf`` aggregator,
    whose ``thresholds`` set the lowest pair score of a true positive.

    ``max_workers`` is how many samples of a metric whose ``thread_safe`` is
    True are scored at the same time, each on its own thread; any other
    metric, or ``max_workers=1``, is scored one sample at a time on the
    calling thread. Samples are handed out in input order, and the results
    keep the input order. Once the scoring stops, no sample starts and no
    stopped sample makes another attempt, but a call in flight runs to its
    end. With ``"continue"``, the result of such a call is kept. With
    ``"stop"``, only later samples stop: the failure reported is the first in
    input order, and every later sample is skipped, also one that was already
    scored.
    """

    max_attempts: int = 3
    aggregation_method: AggregationMethod | Aggregator | None = None
    weights: tuple[float, ...] | None = None
    quantile: float | None = None
    initial_delay: float = 1.0
    multiplier: float = 2.0
    max_delay: float = 30.0
    thresholds: tuple[float, ...] | None = None
    matcher: Matcher = WholeValue()
    # Last, so that a configuration built positionally keeps its meaning.
    max_workers: int = DEFAULT_MAX_WORKERS
    on_sample_error: Literal["continue", "stop"] = "continue"

    def __post_init__(self) -> None:
        if isinstance(self.max_attempts, bool) or not isinstance(
            self.max_attempts, int
        ):
            raise TypeError("max_attempts must be an integer")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.max_attempts > MAX_ATTEMPTS_LIMIT:
            raise ValueError(f"max_attempts must be at most {MAX_ATTEMPTS_LIMIT}")

        if isinstance(self.max_workers, bool) or not isinstance(self.max_workers, int):
            raise TypeError("max_workers must be an integer")
        if self.max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        if self.max_workers > MAX_WORKERS_LIMIT:
            raise ValueError(f"max_workers must be at most {MAX_WORKERS_LIMIT}")

        if self.on_sample_error not in ("continue", "stop"):
            raise ValueError("on_sample_error must be 'continue' or 'stop'")

        initial_delay = _normalize_timing_value("initial_delay", self.initial_delay)
        multiplier = _normalize_timing_value("multiplier", self.multiplier)
        max_delay = _normalize_timing_value("max_delay", self.max_delay)

        if initial_delay < 0:
            raise ValueError("initial_delay must be non-negative")
        if multiplier < 1:
            raise ValueError("multiplier must be at least 1")
        if multiplier > MULTIPLIER_LIMIT:
            raise ValueError(f"multiplier must be at most {MULTIPLIER_LIMIT:g}")
        if max_delay < 0:
            raise ValueError("max_delay must be non-negative")
        if max_delay < initial_delay:
            raise ValueError("max_delay must be greater than or equal to initial_delay")

        object.__setattr__(self, "initial_delay", initial_delay)
        object.__setattr__(self, "multiplier", multiplier)
        object.__setattr__(self, "max_delay", max_delay)

        if not isinstance(self.matcher, Matcher):
            raise TypeError("matcher must be a Matcher")

        if self.aggregation_method is not None:
            self._spec_for(self.aggregation_method)

    def resolve(self, metric: Metric, total_count: int) -> AggregationSpec:
        """Resolve caller overrides and metric metadata into a validated spec."""
        method = self.aggregation_method
        if method is None:
            method = getattr(metric, "default_aggregation_method", None)
        if method is None:
            method = "numeric_mean"

        aggregation = self._spec_for(method)
        aggregation.validate_for(total_count)
        return aggregation

    def _spec_for(self, method: object) -> AggregationSpec:
        """The spec of a method name or an ``Aggregator``, with the parameters."""
        if isinstance(method, Aggregator) or (
            isinstance(method, type) and issubclass(method, Aggregator)
        ):
            # The spec checks the aggregator and its name, and refuses a class.
            return AggregationSpec(
                method=getattr(method, "name", None),
                weights=self.weights,
                quantile=self.quantile,
                thresholds=self.thresholds,
                aggregator=method,
            )
        return AggregationSpec(
            method=method,
            weights=self.weights,
            quantile=self.quantile,
            thresholds=self.thresholds,
        )


@dataclass(frozen=True)
class MetricEvaluationResult:
    """Ordered sample outcomes and their explicit aggregate.

    ``score`` is set only when the status is COMPLETED, so a score that leaves
    out samples never reads as a complete one; ``partial_score`` is set only
    when the status is PARTIAL. Each is a float, the F1 at the first threshold
    for a ``prf`` aggregate. ``values`` and ``partial_values`` follow the same
    rule for the precision, recall and F1 of a ``prf`` aggregate, and are
    None for any other aggregator. ``aggregate.score`` and
    ``aggregate.values`` hold them with either status.
    """

    metric_name: str
    samples: tuple[SampleResult, ...]
    aggregate: AggregationResult

    @property
    def status(self) -> EvaluationStatus:
        return self.aggregate.status

    @property
    def score(self) -> float | None:
        """The score over every sample, set only when the status is COMPLETED."""
        if self.aggregate.status is EvaluationStatus.COMPLETED:
            return self.aggregate.score
        return None

    @property
    def partial_score(self) -> float | None:
        """The score of the completed samples, set only when the status is PARTIAL."""
        if self.aggregate.status is EvaluationStatus.PARTIAL:
            return self.aggregate.score
        return None

    @property
    def values(self) -> dict | None:
        """The ``prf`` values over every sample, set only when the status is COMPLETED."""
        if self.aggregate.status is EvaluationStatus.COMPLETED:
            return self.aggregate.values
        return None

    @property
    def partial_values(self) -> dict | None:
        """The ``prf`` values of the completed samples, set only when the status is PARTIAL."""
        if self.aggregate.status is EvaluationStatus.PARTIAL:
            return self.aggregate.values
        return None

    def __post_init__(self) -> None:
        if not isinstance(self.metric_name, str) or not self.metric_name.strip():
            raise ValueError("metric_name must be a non-empty string")
        if not isinstance(self.samples, tuple):
            raise TypeError("samples must be a tuple")
        if len(self.samples) != self.aggregate.total_count:
            raise ValueError("sample count must match aggregate total_count")
        expected_ordinals = tuple(range(len(self.samples)))
        actual_ordinals = tuple(sample.ordinal for sample in self.samples)
        if actual_ordinals != expected_ordinals:
            raise ValueError("samples must be in contiguous ordinal order")
        sample_ids = tuple(sample.sample_id for sample in self.samples)
        if len(set(sample_ids)) != len(sample_ids):
            raise ValueError("sample IDs must be unique")

        succeeded_count = sum(
            sample.status is SampleStatus.COMPLETED for sample in self.samples
        )
        failed_count = sum(
            sample.status is SampleStatus.FAILED for sample in self.samples
        )
        skipped_count = sum(
            sample.status is SampleStatus.SKIPPED for sample in self.samples
        )
        if (
            succeeded_count != self.aggregate.succeeded_count
            or failed_count != self.aggregate.failed_count
            or skipped_count != self.aggregate.skipped_count
        ):
            raise ValueError("sample statuses must match aggregate counts")
        expected_coverage = succeeded_count / len(self.samples)
        if self.aggregate.coverage != expected_coverage:
            raise ValueError("aggregate coverage must match successful samples")


class _LazyClient:
    """Build the client when a metric first reads it.

    The factory runs at the first attribute read, and the engine keeps that
    client for the rest of the evaluation, so it builds at most one client. A
    lock makes workers that first read it at the same time wait for that one
    client. A metric that never reads the client never builds it. A factory
    error surfaces at that first read, so it fails the sample that made it. A
    lasting error, such as a missing profile, is raised again at every later
    read, so the factory runs once; a transient one is retried with its sample.
    """

    def __init__(self, factory: Callable[[], BedrockClient]):
        self._factory = factory
        self._client: BedrockClient | None = None
        self._error: Exception | None = None
        self._lock = threading.Lock()

    def __getattr__(self, name: str):
        with self._lock:
            if self._error is not None:
                raise self._error
            if self._client is None:
                try:
                    self._client = self._factory()
                except Exception as error:
                    if not _classify_failure(error)[0]:
                        self._error = error
                    raise
            client = self._client
        return getattr(client, name)


class _SampleSkipped(Exception):
    """A sample stopped because the scoring stopped: it is SKIPPED."""


class _Cutoff:
    """The ordinal after which samples stop, which every worker reads.

    Only the scheduler writes it: ``record`` keeps the earliest failed sample
    in stop mode, and ``stop_all`` stops every sample. ``check`` raises
    ``_SampleSkipped`` for a later sample, so a sample whose result would be
    SKIPPED makes no further Bedrock call.
    """

    def __init__(self) -> None:
        self.ordinal: int | None = None

    def record(self, ordinal: int) -> None:
        if self.ordinal is None or ordinal < self.ordinal:
            self.ordinal = ordinal

    def stop_all(self) -> None:
        self.ordinal = -1

    def check(self, sample: EvaluationSample) -> None:
        if self.ordinal is not None and sample.ordinal > self.ordinal:
            raise _SampleSkipped


class _SampleLog:
    """Log the lines of one metric's samples, the first ones at WARNING.

    Each failed sample and each retried attempt logs a line that names its
    record by its position from 1, as the runner numbers records without
    ``--sample-id-key``. After ``SAMPLE_LOG_LIMIT`` such lines, one more
    WARNING line says that the later ones go to DEBUG, so that a metric with
    many failed samples does not fill the log. Workers log their retries on
    their own threads, so a lock guards the count.
    """

    def __init__(self, metric_name: str) -> None:
        self.metric_name = metric_name
        self._count = 0
        self._lock = threading.Lock()

    def __call__(self, message: str, *args) -> None:
        with self._lock:
            self._count += 1
            count = self._count
        if count <= SAMPLE_LOG_LIMIT:
            logger.warning(message, *args)
            return
        if count == SAMPLE_LOG_LIMIT + 1:
            logger.warning(
                "%s: its later sample failures and retries are logged at DEBUG",
                self.metric_name,
            )
        logger.debug(message, *args)


class _SampleFailures:
    """Apply ``on_sample_error`` to the samples of one metric as they fail.

    Only the thread that runs the scoring calls it. In stop mode, a failure
    records its sample in ``cutoff``. In continue mode, only a failure whose
    error every later sample would hit too stops every sample.
    """

    def __init__(
        self,
        metric_name: str,
        configuration: EvaluationConfiguration,
        cutoff: _Cutoff,
        sample_log: _SampleLog,
    ) -> None:
        self._metric_name = metric_name
        self._configuration = configuration
        self._cutoff = cutoff
        self._sample_log = sample_log

    @property
    def stopped(self) -> bool:
        return self._cutoff.ordinal is not None

    def failed(self, sample: EvaluationSample, error: Exception) -> None:
        category = _classify_failure(error)[1]
        # The category, not the message: the message can quote dataset content.
        self._sample_log(
            "Record %d of %s failed with %s",
            sample.ordinal + 1,
            self._metric_name,
            category,
        )
        if self._configuration.on_sample_error == "stop":
            self._cutoff.record(sample.ordinal)
            return
        # A sample that was running when the scoring stopped changes nothing.
        if self.stopped or not _is_fatal(error):
            return
        logger.warning(
            "Stopping %s: %s would fail every later sample",
            self._metric_name,
            category,
        )
        self._cutoff.stop_all()


def _scoring_workers(
    metric: Metric | type[Metric], max_workers: int, sample_count: int
) -> int:
    """How many samples of ``metric`` the engine scores at the same time.

    Only a metric whose ``thread_safe`` is True gets several workers, and no
    more than it has samples. The runner passes the metric's class.
    """
    if metric.thread_safe is not True:
        return 1
    return max(1, min(max_workers, sample_count))


def evaluate_metric(
    metric: Metric,
    predictions: list[DataType],
    references: list[DataType],
    context: list[list[DataType]] | None = None,
    prompts: list[DataType] | None = None,
    *,
    configuration: EvaluationConfiguration | None = None,
    client_factory: Callable[[], BedrockClient] | None = None,
    sleeper: Callable[[float], None] | None = None,
) -> MetricEvaluationResult:
    """Score every sample of one metric with retries and aggregate the results.

    The client comes from ``client_factory`` (``BedrockClient`` by default)
    when the metric first reads it. Up to ``configuration.max_workers`` samples
    of a thread-safe metric are scored at the same time; the results keep the
    input order.
    """
    if sleeper is None:
        sleeper = time.sleep
    elif not callable(sleeper):
        raise TypeError("sleeper must be callable")

    metric_name = metric.name
    if not isinstance(metric_name, str) or not metric_name.strip():
        raise ValueError("metric.name must be a non-empty string")
    if not isinstance(metric.thread_safe, bool):
        raise TypeError(f"thread_safe must be True or False for {metric_name}")

    configuration = configuration or EvaluationConfiguration()
    matcher = configuration.matcher
    if isinstance(metric, LLMMetric) and not isinstance(matcher, WholeValue):
        # An empty value has no items on the item path: the LLM metric checks
        # its prompts and context, and _score_items checks each item.
        metric.validate_evaluation_inputs(
            predictions, references, context, prompts, whole_values=False
        )
    else:
        metric.validate_evaluation_inputs(predictions, references, context, prompts)
    if isinstance(matcher, WholeValue):
        # Multiplicity is for the whole path, and the matcher replaces it on
        # the item path: there the matcher reads the items of each role and
        # compute gets one item per role, so the item counts do not apply.
        metric._validate_item_counts(predictions, references)
    prediction_count = len(predictions)

    aggregation = configuration.resolve(metric, prediction_count)
    _check_matcher(metric, matcher, aggregation.method, predictions, references)

    def _omitted(role: str) -> bool:
        return getattr(metric, role, None) == InputPolicy.OMIT

    effective_references = [] if _omitted("reference_policy") else references
    effective_prompts = None if _omitted("prompt_policy") else prompts
    effective_context = None if _omitted("context_policy") else context
    samples = _build_samples(
        predictions,
        effective_references,
        effective_context,
        effective_prompts,
        prediction_count,
    )
    client = _LazyClient(client_factory or BedrockClient)
    cutoff = _Cutoff()
    sample_log = _SampleLog(metric_name)

    def score(sample: EvaluationSample) -> SampleResult:
        if isinstance(matcher, WholeValue):
            return _score_with_retries(
                metric, sample, client, configuration, sleeper, cutoff, sample_log
            )
        return _score_items(
            metric,
            sample,
            matcher,
            aggregation.thresholds[0],
            client,
            configuration,
            sleeper,
            cutoff,
            sample_log,
        )

    workers = _scoring_workers(metric, configuration.max_workers, len(samples))
    failures = _SampleFailures(metric_name, configuration, cutoff, sample_log)
    if workers > 1:
        outcomes = _score_concurrently(samples, score, workers, cutoff, failures)
    else:
        outcomes = _score_sequentially(samples, score, failures)

    if configuration.on_sample_error == "stop":
        sample_results = _fail_fast_results(samples, outcomes)
    else:
        _score_again(metric_name, samples, outcomes, score, failures)
        sample_results = _continued_results(samples, outcomes)
    # In both modes, the score comes from the completed samples, however few.
    aggregate = _aggregate_scored(metric_name, sample_results, aggregation)
    _log_failures(metric_name, sample_results, aggregate)
    return MetricEvaluationResult(
        metric_name=metric_name,
        samples=sample_results,
        aggregate=aggregate,
    )


def _score_sequentially(
    samples: tuple[EvaluationSample, ...],
    score: Callable[[EvaluationSample], SampleResult],
    failures: _SampleFailures,
) -> dict[int, SampleResult | Exception]:
    """Score the samples one after another on the calling thread.

    Returns the result or the error of each scored sample by ordinal; the
    scoring ends when ``failures`` stops it.
    """
    outcomes: dict[int, SampleResult | Exception] = {}
    for sample in samples:
        if failures.stopped:
            break
        try:
            outcomes[sample.ordinal] = score(sample)
        except Exception as error:
            outcomes[sample.ordinal] = error
            failures.failed(sample, error)
    return outcomes


def _score_concurrently(
    samples: tuple[EvaluationSample, ...],
    score: Callable[[EvaluationSample], SampleResult],
    workers: int,
    cutoff: _Cutoff,
    failures: _SampleFailures,
) -> dict[int, SampleResult | Exception]:
    """Score up to ``workers`` samples at the same time.

    Returns the result or the error of each scored sample by ordinal. Samples
    are submitted in input order, the next one as soon as a worker is free.
    Once ``failures`` sets ``cutoff``, no sample is submitted, and a sample
    after the cutoff stops before its next attempt, though a call in flight
    runs to its end, as a thread cannot be stopped. In stop mode, every sample
    before the first failure in input order was submitted earlier and has
    finished, so ``_fail_fast_results`` gives the results of scoring one
    sample after another.
    """
    outcomes: dict[int, SampleResult | Exception] = {}
    running: dict[Future, EvaluationSample] = {}
    upcoming = 0  # the ordinal of the next sample to submit
    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        while True:
            while (
                cutoff.ordinal is None
                and upcoming < len(samples)
                and len(running) < workers
            ):
                sample = samples[upcoming]
                running[executor.submit(score, sample)] = sample
                upcoming += 1
            if not running:
                break
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                sample = running.pop(future)
                try:
                    outcomes[sample.ordinal] = future.result()
                except _SampleSkipped:
                    pass  # the scoring stopped: this sample is SKIPPED
                except Exception as error:
                    # Only an Exception fails the sample. A BaseException,
                    # such as KeyboardInterrupt, propagates, as with one worker.
                    outcomes[sample.ordinal] = error
                    failures.failed(sample, error)
    except BaseException:
        # Return at once: start nothing more, stop every running sample before
        # its next attempt, and let the calls in flight end on their own.
        cutoff.stop_all()
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    executor.shutdown()
    return outcomes


def _score_again(
    metric_name: str,
    samples: tuple[EvaluationSample, ...],
    outcomes: dict[int, SampleResult | Exception],
    score: Callable[[EvaluationSample], SampleResult],
    failures: _SampleFailures,
) -> None:
    """Score again, one at a time, the samples that failed with a transient error.

    Several workers can exceed a quota that one sample at a time stays under,
    and the client does not slow down below 30 requests a minute, so a
    throttled metric can end with a few samples that one more try would score.
    In input order, each gets its full retries again, on the calling thread,
    and ``outcomes`` gets its new result or error. The pass ends at the first
    sample that fails again, so a quota that is still exhausted costs one
    more sample, and it does not run after a stop. Continue mode only.

    A sample whose call timed out on each attempt stays out of the pass: one
    sample at a time does not shorten a reply, so it would time out again, at
    up to the read timeout per attempt, and end the pass before the throttled
    samples behind it.
    """
    if failures.stopped:
        return
    again = []
    for sample in samples:
        outcome = outcomes.get(sample.ordinal)
        if not isinstance(outcome, Exception):
            continue
        transient, category = _classify_failure(outcome)
        if transient and category not in _TIMEOUT_CATEGORIES:
            again.append(sample)
    if not again:
        return
    logger.warning(
        "%s: scoring again, one at a time, %d %s that failed with a transient error",
        metric_name,
        len(again),
        "sample" if len(again) == 1 else "samples",
    )
    completed = 0
    for sample in again:
        try:
            outcomes[sample.ordinal] = score(sample)
        except Exception as error:
            outcomes[sample.ordinal] = error
            failures.failed(sample, error)
            break
        completed += 1
    logger.warning(
        "%s: %d of %d samples completed when scored again%s",
        metric_name,
        completed,
        len(again),
        "" if completed == len(again) else "; the pass ended at one that failed again",
    )


def _fail_fast_results(
    samples: tuple[EvaluationSample, ...],
    outcomes: dict[int, SampleResult | Exception],
) -> tuple[SampleResult, ...]:
    """Keep the results up to the first error in input order, then stop.

    That sample is FAILED and every later sample is SKIPPED, even one that
    completed on another worker, so the results, and the score of the earlier
    samples, are those of scoring one sample after another.
    """
    results: list[SampleResult] = []
    for index, sample in enumerate(samples):
        outcome = outcomes[sample.ordinal]
        if isinstance(outcome, SampleResult):
            results.append(outcome)
            continue
        results.append(_failed_result(sample, outcome))
        results.extend(_skipped_result(remaining) for remaining in samples[index + 1 :])
        break
    return tuple(results)


def _continued_results(
    samples: tuple[EvaluationSample, ...],
    outcomes: dict[int, SampleResult | Exception],
) -> tuple[SampleResult, ...]:
    """Keep the outcome of every sample, in input order.

    A sample without an outcome, because the scoring stopped first, is SKIPPED.
    """
    results: list[SampleResult] = []
    for sample in samples:
        outcome = outcomes.get(sample.ordinal)
        if isinstance(outcome, SampleResult):
            results.append(outcome)
        elif outcome is None:
            results.append(_skipped_result(sample))
        else:
            results.append(_failed_result(sample, outcome))
    return tuple(results)


def _failed_result(sample: EvaluationSample, error: Exception) -> SampleResult:
    return SampleResult(
        sample_id=sample.sample_id,
        ordinal=sample.ordinal,
        status=SampleStatus.FAILED,
        error=_safe_error(error),
        error_category=_classify_failure(error)[1],
    )


def _skipped_result(sample: EvaluationSample) -> SampleResult:
    return SampleResult(
        sample_id=sample.sample_id,
        ordinal=sample.ordinal,
        status=SampleStatus.SKIPPED,
    )


def _aggregate_scored(
    metric_name: str,
    results: tuple[SampleResult, ...],
    aggregation: AggregationSpec,
) -> AggregationResult:
    """Aggregate the scored samples, or record why their aggregation failed.

    By then every sample made its calls, so an error of the aggregation, such
    as one that a custom ``reduce`` raises, gives a FAILED aggregate with that
    error instead of an exception that would discard the sample results. The
    log line names the error category, not the message, which can quote data.
    """
    try:
        return aggregate_samples(results, aggregation)
    except Exception as error:
        category = _classify_failure(error)[1]
        logger.warning(
            "%s: the aggregation failed with %s; its %d sample results are kept",
            metric_name,
            category,
            len(results),
        )
        return _aggregation_failure(results, aggregation, _safe_error(error), category)


def _failure_categories(results: tuple[SampleResult, ...]) -> str:
    """The failed samples by error category, the most frequent first.

    For example ``bedrock:ThrottlingException 10, exception:ValueError 2``;
    empty when no sample failed.
    """
    categories = Counter(
        result.error_category
        for result in results
        if result.status is SampleStatus.FAILED
    )
    return ", ".join(
        f"{category} {count}" for category, count in categories.most_common()
    )


def _log_failures(
    metric_name: str,
    results: tuple[SampleResult, ...],
    aggregate: AggregationResult,
) -> None:
    """Log one line with the outcome of a metric that has failed samples.

    The line counts the completed samples, which alone give the score, the
    failed ones by error category and the skipped ones, and says whether the
    metric has a score or failed, because no sample completed or because the
    aggregation of the completed ones failed.
    """
    failed = sum(result.status is SampleStatus.FAILED for result in results)
    if not failed:
        return
    completed = sum(result.status is SampleStatus.COMPLETED for result in results)
    skipped = sum(result.status is SampleStatus.SKIPPED for result in results)
    logger.warning(
        "%s: %d of %d samples completed, %d failed (%s), %d skipped; %s",
        metric_name,
        completed,
        len(results),
        failed,
        _failure_categories(results),
        skipped,
        "the metric failed"
        if aggregate.status is EvaluationStatus.FAILED
        else "the score comes from the completed samples",
    )


def _check_matcher(
    metric: Metric,
    matcher: Matcher,
    method: str,
    predictions: list,
    references: list | None,
) -> None:
    """Fail before the first sample when the matcher does not fit the metric or the data."""
    if isinstance(matcher, WholeValue):
        if method == "prf":
            raise ValueError("prf requires the labels or list matcher")
        return
    if method != "prf":
        raise ValueError(
            "the labels and list matchers require the prf aggregation method"
        )
    if isinstance(metric, LLMMetric) and not isinstance(metric, LLMBatchMetric):
        raise ValueError(f"{metric.name} accepts only the whole matcher")
    if getattr(metric, "reference_policy", None) == InputPolicy.OMIT:
        raise ValueError("prf requires a metric that reads references")
    # The matcher replaces the multiplicity on the item path: it pairs the
    # items of each class by score and counts every unpaired item. A metric
    # whose items pair by position or are alternatives cannot keep that
    # reading there.
    rules = {
        "prediction": metric._validate_multiplicity(
            "prediction", metric.prediction_multiplicity
        ),
        "reference": metric._validate_multiplicity(
            "reference", metric.reference_multiplicity
        ),
    }
    if Multiplicity.ALIGNED in rules.values():
        raise ValueError(
            f"{metric.name} accepts only the whole matcher: it pairs prediction "
            "and reference items by position, and the labels and list matchers "
            "pair them by score"
        )
    for role, rule in rules.items():
        if rule is Multiplicity.ANY_ACCEPTABLE:
            raise ValueError(
                f"{metric.name} accepts only the whole matcher: it reads several "
                f"{role} items as alternatives, and the labels and list matchers "
                "read them as separate items"
            )
    # The matchers read text values. An image item would reach the metric,
    # and the judge, as the text of its bytes.
    for role, values in (("prediction", predictions), ("reference", references)):
        for index, value in enumerate(values or ()):
            for item in _as_items(value):
                if item is not None and item.modality is not Modality.TEXT:
                    raise ValueError(
                        "the labels and list matchers read only text, not "
                        f"{item.modality} data ({role} {index}); use the whole matcher"
                    )


def _score_with_retries(
    metric: Metric,
    sample: EvaluationSample,
    client: BedrockClient,
    configuration: EvaluationConfiguration,
    sleeper: Callable[[float], None],
    cutoff: _Cutoff,
    sample_log: _SampleLog,
) -> SampleResult:
    """Score one whole sample: the metric score is the sample score."""
    output = _call_with_retries(
        lambda: metric.compute(sample, client),
        sample,
        configuration,
        sleeper,
        cutoff,
        sample_log,
    )
    if isinstance(output, SampleOutput):
        return SampleResult(
            sample_id=sample.sample_id,
            ordinal=sample.ordinal,
            status=SampleStatus.COMPLETED,
            score=output.score,
            details=output.details,
        )
    return SampleResult(
        sample_id=sample.sample_id,
        ordinal=sample.ordinal,
        status=SampleStatus.COMPLETED,
        score=output,
    )


def _score_items(
    metric: Metric,
    sample: EvaluationSample,
    matcher: Matcher,
    threshold: float,
    client: BedrockClient,
    configuration: EvaluationConfiguration,
    sleeper: Callable[[float], None],
    cutoff: _Cutoff,
    sample_log: _SampleLog,
) -> SampleResult:
    """Score every candidate pair of items of each class and record the matches.

    An ``LLMBatchMetric`` scores a class with two or more items on one side with
    ``compute_matrix``; every other class gets one ``compute`` call per pair.
    The sample score is the F1 of the sample at ``threshold``:
    ``2 * pairs / (n_pred + n_ref)``, or 1.0 when no side has items.
    """
    predicted = _matcher_items(matcher, "prediction", sample.predictions)
    expected = _matcher_items(matcher, "reference", sample.references)
    if isinstance(metric, LLMMetric):
        # The empty-content check of an LLM metric, applied to each item: a
        # blank item fails the sample instead of reaching the judge.
        for role, entries in (("prediction", predicted), ("reference", expected)):
            for index, (_, item) in enumerate(entries):
                if not metric._has_usable_content(item):
                    raise ValueError(f"{role} item {index} is empty")
    matches = {}
    for item_class in sorted({c for c, _ in predicted} | {c for c, _ in expected}):
        rows = [item for c, item in predicted if c == item_class]
        columns = [item for c, item in expected if c == item_class]
        if isinstance(metric, LLMBatchMetric) and len(rows) * len(columns) > 1:
            scores = _matrix_scores(
                metric,
                sample,
                rows,
                columns,
                client,
                configuration,
                sleeper,
                cutoff,
                sample_log,
            )
        else:
            scores = []
            for prediction in rows:
                row = []
                for reference in columns:
                    pair = EvaluationSample(
                        sample_id=sample.sample_id,
                        ordinal=sample.ordinal,
                        prediction=prediction,
                        reference=reference,
                        prompt=sample.prompts,
                        contexts=sample.contexts,
                    )
                    output = _call_with_retries(
                        lambda: metric.compute(pair, client),
                        pair,
                        configuration,
                        sleeper,
                        cutoff,
                        sample_log,
                    )
                    row.append(
                        output.score if isinstance(output, SampleOutput) else output
                    )
                scores.append(tuple(row))
        matches[item_class] = Matches(
            scores=tuple(scores), n_pred=len(rows), n_ref=len(columns)
        )

    item_count = sum(record.n_pred + record.n_ref for record in matches.values())
    pairs = sum(record.pair_count(threshold) for record in matches.values())
    return SampleResult(
        sample_id=sample.sample_id,
        ordinal=sample.ordinal,
        status=SampleStatus.COMPLETED,
        score=2 * pairs / item_count if item_count else 1.0,
        matches=matches,
    )


def _matcher_items(
    matcher: Matcher, role: str, items: tuple[DataType, ...]
) -> list[tuple[str, DataType]]:
    """Return the matcher items of one role; an item error names the role.

    Several items in a role are one value, read by the rule of
    ``Metric._raw_value``: the matcher gets the list of their raw values, as
    it gets one list-valued item.
    """
    if len(items) > 1:
        value = TextData(Metric._raw_value(items))
    else:
        value = items[0] if items else None
    try:
        return matcher.items(value)
    except ValueError as error:
        raise ValueError(f"{role} {error}") from error


def _matrix_scores(
    metric: LLMBatchMetric,
    sample: EvaluationSample,
    rows: list[DataType],
    columns: list[DataType],
    client: BedrockClient,
    configuration: EvaluationConfiguration,
    sleeper: Callable[[float], None],
    cutoff: _Cutoff,
    sample_log: _SampleLog,
) -> list[list[float]]:
    """Score one class with one ``compute_matrix`` call for each block of items."""
    scores = [[] for _ in rows]
    for top in range(0, len(rows), MATRIX_BLOCK_SIZE):
        block_rows = rows[top : top + MATRIX_BLOCK_SIZE]
        for left in range(0, len(columns), MATRIX_BLOCK_SIZE):
            block_columns = columns[left : left + MATRIX_BLOCK_SIZE]
            block = _call_with_retries(
                lambda: metric.compute_matrix(
                    sample, block_rows, block_columns, client
                ),
                sample,
                configuration,
                sleeper,
                cutoff,
                sample_log,
            )
            if not (
                isinstance(block, list)
                and len(block) == len(block_rows)
                and all(
                    isinstance(row, list) and len(row) == len(block_columns)
                    for row in block
                )
            ):
                raise ValueError(
                    f"judge matrix must have {len(block_rows)} rows and "
                    f"{len(block_columns)} columns"
                )
            for offset, row in enumerate(block):
                scores[top + offset].extend(row)
    return scores


def _call_with_retries(
    call: Callable[[], object],
    sample: EvaluationSample,
    configuration: EvaluationConfiguration,
    sleeper: Callable[[float], None],
    cutoff: _Cutoff,
    sample_log: _SampleLog,
):
    """Run one metric call for ``sample`` and retry only eligible transient failures.

    Before each attempt and each wait, ``cutoff`` stops a sample that an
    earlier failed sample has made SKIPPED. Each retry logs a line through
    ``sample_log``.
    """
    for failed_attempt in range(1, configuration.max_attempts + 1):
        cutoff.check(sample)
        try:
            return call()
        except Exception as error:
            is_transient, category = _classify_failure(error)
            if not is_transient or failed_attempt == configuration.max_attempts:
                raise
            cutoff.check(sample)

            delay = min(
                configuration.max_delay,
                configuration.initial_delay
                * configuration.multiplier ** (failed_attempt - 1),
            )
            # The category, not the message: the message can quote dataset
            # content, and the envelope reports it if the sample fails.
            sample_log(
                "Record %d of %s: attempt %d/%d failed with %s; retrying in %s seconds",
                sample.ordinal + 1,
                sample_log.metric_name,
                failed_attempt,
                configuration.max_attempts,
                category,
                delay,
            )
            sleeper(delay)

    raise AssertionError("retry loop exited without a result")


def _build_samples(
    predictions: list[DataType],
    references: list[DataType],
    context: list[list[DataType]] | None,
    prompts: list[DataType] | None,
    prediction_count: int,
) -> tuple[EvaluationSample, ...]:
    context_sources = context or []
    return tuple(
        EvaluationSample(
            sample_id=str(index),
            ordinal=index,
            prediction=predictions[index],
            reference=references[index] if references else None,
            prompt=prompts[index] if prompts else None,
            contexts=tuple(
                item for source in context_sources for item in _as_items(source[index])
            ),
        )
        for index in range(prediction_count)
    )


_TRANSIENT_CLIENT_ERROR_CODES = frozenset(
    {
        "ThrottlingException",
        "ModelTimeoutException",
        "ServiceUnavailableException",
        "InternalServerException",
        "ModelNotReadyException",
    }
)
_TRANSIENT_TRANSPORT_EXCEPTIONS = (
    EndpointConnectionError,
    ConnectTimeoutError,
    ReadTimeoutError,
    ConnectionClosedError,
)
# The transient categories of a call whose reply took too long: the model's
# own timeout, and the client's read timeout. The engine retries them, but
# ``_score_again`` leaves a sample that failed with one out of its pass.
_TIMEOUT_CATEGORIES = frozenset(
    {"bedrock:ModelTimeoutException", "transport:ReadTimeoutError"}
)


# Errors that every later sample of the metric would hit too: the credentials,
# the access to the model or the model itself is wrong, which no retry and no
# other sample fixes. With on_sample_error="continue", the first one stops the
# metric. A ValidationException is not here, as one sample can cause it, such
# as one longer than the model's context window; only the messages that
# _FATAL_VALIDATION_MESSAGES match make it fatal.
_FATAL_CLIENT_ERROR_CODES = frozenset(
    {
        "ExpiredTokenException",
        "UnrecognizedClientException",
        "InvalidClientTokenId",
        "InvalidSignatureException",
        "IncompleteSignature",
        "RequestExpired",
        "AccessDeniedException",
        "NotAuthorized",
        "OptInRequired",
        "FTUFormNotFilled",
        "MPAgreementBeingCreated",
        "ResourceNotFoundException",
    }
)
_FATAL_EXCEPTIONS = (
    NoCredentialsError,
    PartialCredentialsError,
    CredentialRetrievalError,
    ProfileNotFound,
    UnauthorizedSSOTokenError,
    SSOTokenLoadError,
    TokenRetrievalError,
)
# The ValidationException messages that the model ID causes, so that every
# later sample gets them too: an ID that names no model or inference profile,
# and the ID of a base model that only an inference profile can call. A
# pattern matches the whole message, from its start, so that a message that
# only quotes one, such as an error that repeats the text of a sample, fails
# only its own sample. Bedrock writes the apostrophe of "isn't" as ’ and its
# documentation as '. The match ignores case and surrounding spaces.
_FATAL_VALIDATION_MESSAGES = (
    re.compile(r"the provided model identifier is invalid\.?"),
    re.compile(
        r"invocation of model id \S+ with on-demand throughput isn[’']t supported\b.*",
        re.DOTALL,
    ),
)


def _is_fatal(error: Exception) -> bool:
    """Return whether every later sample would fail with ``error`` too."""
    if not isinstance(error, ClientError):
        return isinstance(error, _FATAL_EXCEPTIONS)
    code = _safe_client_error_code(error)
    if code == "ValidationException":
        # Only matched, never logged: a message can quote dataset content.
        message = (_safe_client_error_field(error, "Message") or "").strip().casefold()
        return any(pattern.fullmatch(message) for pattern in _FATAL_VALIDATION_MESSAGES)
    return code in _FATAL_CLIENT_ERROR_CODES


def _safe_type_name(error: BaseException) -> str:
    """Return a non-empty exception type name without invoking the instance."""
    try:
        type_name = type(error).__name__
        if isinstance(type_name, str):
            type_name = type_name.strip()
            if type_name:
                return type_name
    except Exception:
        pass
    return "Exception"


def _safe_client_error_code(error: ClientError) -> str | None:
    """Extract plain dictionary-shaped ClientError metadata conservatively."""
    return _safe_client_error_field(error, "Code")


def _safe_client_error_field(error: ClientError, key: str) -> str | None:
    """Return the string ``key`` of a ClientError's ``Error`` metadata, else None."""
    try:
        response = error.response
        if not isinstance(response, dict):
            return None
        error_metadata = response.get("Error")
        if not isinstance(error_metadata, dict):
            return None
        value = error_metadata.get(key)
        if type(value) is not str:
            return None
        return value
    except Exception:
        return None


def _classify_failure(error: Exception) -> tuple[bool, str]:
    """Return whether a failure is explicitly transient and its safe category."""
    if isinstance(error, ClientError):
        code = _safe_client_error_code(error)
        if code is None:
            return False, "bedrock:ClientError"
        return code in _TRANSIENT_CLIENT_ERROR_CODES, f"bedrock:{code}"

    if isinstance(error, _TRANSIENT_TRANSPORT_EXCEPTIONS):
        return True, f"transport:{_safe_type_name(error)}"

    return False, f"exception:{_safe_type_name(error)}"


# The longest error message a result or envelope carries. A message can quote
# a dataset value or a request of any size.
MAX_ERROR_LENGTH = 500


def _safe_error(error: Exception) -> str:
    """Render a caught failure without allowing diagnostics to mask it.

    The text is the stripped ``str(error)``, else the type name. A text longer
    than ``MAX_ERROR_LENGTH`` keeps its start and ends with `` [truncated]``,
    in ``MAX_ERROR_LENGTH`` characters.
    """
    try:
        message = str(error)
        if isinstance(message, str):
            message = message.strip()
            if message:
                if len(message) > MAX_ERROR_LENGTH:
                    marker = " [truncated]"
                    message = message[: MAX_ERROR_LENGTH - len(marker)] + marker
                return message
    except Exception:
        pass
    return _safe_type_name(error)


__all__ = [
    "EvaluationConfiguration",
    "EvaluationSample",
    "MetricEvaluationResult",
]
