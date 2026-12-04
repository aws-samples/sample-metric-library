# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""
Custom metrics and custom aggregators for evaluation.

The runner loads this file when it is given its path, as in
``python -m metric_library.run_metrics --custom-metrics-path custom_metrics.py
...``; it loads no custom metrics without that option. As shipped, the file
defines nothing; add your classes after this docstring. Use it for one of
three cases:

1. A custom metric only. The metric scores each sample in a way that no
   built-in metric does, and a built-in aggregator gives its final score.
   See Example 1.
2. A custom aggregator only. A built-in metric scores each sample, and the
   aggregator gives a final score that no built-in aggregator gives, such
   as the share of the samples that score 0.9 or more. The runner's
   ``--aggregation-methods`` takes only the built-in names
   (``--aggregation-methods pass_rate`` fails with ``unknown aggregation
   method 'pass_rate'``), so the file also registers a subclass of that
   built-in metric, under a name of its own, whose only change is its
   ``default_aggregation_method``. See Example 2.
3. Both. A custom metric sets a custom aggregator as its default, such as
   one that pools the counts that the metric keeps in each sample's
   details. See Example 3.

A custom aggregator is optional. Without one, a metric's final score comes
from a built-in aggregator: ``numeric_mean`` (the mean, and the default),
``weighted_mean``, ``median``, ``quantile`` or ``prf``, which the metric's
``default_aggregation_method`` or the runner's ``--aggregation-methods``
selects. Write one only when none of them gives the final score you need.

Custom metrics
--------------

Each metric class inherits from ``Metric`` and is decorated with
``@MetricRegistry.register``.

A deterministic metric subclasses ``Metric`` and implements
``compute(self, sample, client) -> float | SampleOutput``. The engine
calls ``compute`` once per sample and aggregates the returned scores into
the metric's final score. ``compute`` may return a
``SampleOutput(score, details)`` to keep per-sample details with the score. A
deterministic metric ignores ``client``. The ``sample`` carries
``sample.prediction``, ``sample.reference``, ``sample.prompt`` and
``sample.contexts``.

A metric judged by an LLM subclasses ``LLMMetric``
(``metric_library.core.llm_metric``) instead and implements ``rubric()``,
the evaluation criteria; it does not override ``compute``. ``LLMMetric``
builds the judge request from the sample's prompt, context, candidate and
ground truth, as text or as image blocks, and validates the returned
score. The subclass declares which inputs it reads (``reference_policy``,
``prompt_policy``, ``context_policy``) and may add ``modality_guidance``
for judging images. See "LLM-Based Metric" in the README.

Rules for metric authors:

- ``compute`` returns a finite real or a ``SampleOutput``. Any other
  value makes the sample FAILED.
- Validation and the input policies are inherited from Metric: references
  are required, prompts and context are dropped. Set ``prompt_policy`` or
  ``context_policy`` only when the metric reads ``sample.prompt`` or
  ``sample.contexts``.
- ``compute`` takes one sample, not the dataset. A metric written for the
  old ``compute(predictions, references, *args)`` signature instantiates
  but fails its first sample with ``'EvaluationSample' object is not
  iterable``.
- ``thread_safe = True`` lets the engine score up to ``max_workers``
  samples at the same time (4 by default; ``--max-workers`` on the runner),
  calling ``compute`` of one instance from several threads. Set it only when
  ``compute`` keeps per-sample values in local variables, guards any change
  to shared state, such as a counter or a cache, with a lock, and gives each
  sample a score that does not depend on the other samples. Without it the
  metric is scored one sample at a time. Threads help only when
  ``compute`` waits on Bedrock or on code that releases the GIL, such as
  image decoding; for pure-Python ``compute`` they only add overhead. A
  subclass of ``LLMMetric`` inherits ``True``, except one that defines
  ``compute`` or ``compute_matrix`` without setting ``thread_safe`` in the
  same class: it gets ``False``, and its class definition emits a
  ``UserWarning``.
- With the ``labels`` or ``list`` matcher and the ``prf`` aggregator, the
  engine calls ``compute`` once for each candidate pair of items:
  ``sample.prediction`` and ``sample.reference`` each hold one item, and the
  score must be from 0.0 to 1.0, where 1.0 is a full match. Each item is
  text: an image prediction or reference stops the metric before any sample
  is scored.
- Optional class attributes: ``supported_data_types`` restricts the accepted
  modalities (the default is all of them); an item of another modality in
  a role the metric reads fails validation before any sample is scored;
  ``default_aggregation_method``
  names the aggregator the engine uses when the caller sets none (the
  default is ``numeric_mean``): a built-in name, or an ``Aggregator``
  instance, built-in or custom (see "Custom aggregators" below).
- A record field that is a non-empty JSON array of scalars gives the
  sample several items in that role. With the ``whole`` matcher, a metric
  accepts exactly one item per role unless it declares
  ``prediction_multiplicity`` / ``reference_multiplicity``
  (``metric_library.core.multiplicity``); validation rejects more items
  before any sample is scored. A metric that reads several items uses
  ``sample.predictions`` and ``sample.references``. Multiplicity is for the
  whole path, and the matcher replaces it on the item path: with ``labels``
  or ``list``, the matcher reads the items and ``compute`` gets one item per
  role. A metric that declares ``ALIGNED`` (items paired by position) or
  ``ANY_ACCEPTABLE`` (alternatives) accepts only the ``whole`` matcher.
- This file can define any number of metrics, and ``--metrics`` names any
  of them. The runner loads one file per run: given
  ``--custom-metrics-path`` more than once, it loads only the last file. To
  keep metrics in several files, make them a package and pass the path of
  its ``__init__.py``, which imports the other files with relative imports
  (``from . import text_metrics``). A plain ``import helper_metrics`` of a
  file next to this one works only when that folder is on ``PYTHONPATH``.
- Metric names are unique after normalization, which keeps only letters
  and digits and ignores case: ``MetricA`` and ``Metric_A`` are one name,
  and the class registered later replaces the other, with a warning that
  names both. The built-in metrics register after this file, so a metric
  named like a built-in one is replaced by the built-in one, unless this
  file imports ``metric_library.metrics`` before it defines the metric.

Custom aggregators (optional)
-----------------------------

A custom aggregator subclasses ``Aggregator`` (``from metric_library import
Aggregator``), sets ``name`` and implements ``reduce(self, completed) ->
float``. It is not registered: a metric selects it by setting an instance
as its ``default_aggregation_method``, as in ``PooledRecall()`` of Example
3, the same way as a built-in instance, such as ``Quantile(0.9)``. See
"Custom Aggregators" in the README for more.

Rules for aggregator authors:

- ``reduce`` gets the completed samples, a tuple of ``SampleResult`` in
  input order, and returns a finite real. The engine counts the failed and
  skipped samples itself and calls ``reduce`` only when at least one
  sample completed, so the metric is PARTIAL or FAILED as with a built-in
  aggregator. Each sample has ``score``, and ``details``: the mapping of
  the ``SampleOutput`` that ``compute`` returned, or ``None`` when it
  returned a bare float. The tuple leaves out the samples that did not
  complete, so read per-record data that the aggregator holds, such as
  one weight per record, at ``sample.ordinal``, as ``WeightedMean`` does.
- ``name`` has lowercase letters, digits and underscores and starts with a
  letter. Only the built-in classes use the built-in names, so a subclass
  of ``Median`` needs a name of its own. The result reports the name as
  its ``method``, and ``--list-metrics`` and ``meta.metrics`` show it.
- Set an instance, not the class: the class stops the metric before its
  first sample with ``not the class PooledRecall; use PooledRecall()``.
  The instance holds its own parameters, as in ``PassRate(0.9)`` of
  Example 2; ``--quantile``, ``--weight-key`` and ``--thresholds`` serve
  only the built-in aggregators.
- One instance serves every evaluation of the metric, so ``reduce`` keeps
  no state between calls and reads the samples it gets, not values that
  ``compute`` kept on the metric.
- A frozen dataclass fits: its fields are the parameters, two instances
  with the same parameters compare equal, and ``meta.metrics`` records the
  fields under ``aggregator_parameters``, except a field declared with
  ``field(repr=False)``. Each field goes to the output file in full, so
  declare a large or secret field with ``field(repr=False)``.
- A custom aggregator works with the ``whole`` matcher only; ``labels``
  and ``list`` need ``prf``.
- On the runner, a metric uses its custom default when its entry in
  ``--aggregation-methods`` is empty or the option is omitted; a built-in
  name in its entry replaces the default for that run and logs a
  WARNING; one entry applies to every metric. In the library,
  ``EvaluationConfiguration(aggregation_method=PassRate(0.9))`` applies a
  custom aggregator to any metric, without a subclass.
- When ``reduce`` raises, or returns something other than a finite real,
  the metric fails with ``aggregation failed with <category>: <message>``
  and keeps its sample results in ``data.samples``, with their details.
  ``sample_results`` from ``metric_library.run_metrics`` rebuilds them
  from the output file for ``aggregate`` from
  ``metric_library.core.aggregation``, so the fixed aggregator reruns
  with no new metric call.

Examples
--------

Example 1, a custom metric only::

    from metric_library.core.aggregation import SampleOutput
    from metric_library.core.base import Metric
    from metric_library.core.bedrock_client import BedrockClient
    from metric_library.core.data import Modality
    from metric_library.core.evaluation import EvaluationSample
    from metric_library.core.registry import MetricRegistry

    @MetricRegistry.register
    class MyMetric(Metric):
        # 1.0 when the prediction equals its reference as a whole value, else 0.0.

        # Optional: restrict the accepted modalities (the default is all of them).
        supported_data_types = [Modality.TEXT]

        # Optional: the aggregator the engine uses when the caller sets none
        # (the default is numeric_mean): a built-in name, or an Aggregator
        # instance such as Quantile(0.9) or a custom one (Examples 2 and 3).
        # default_aggregation_method = "median"

        def compute(self, sample: EvaluationSample, client: BedrockClient) -> float:
            # A deterministic metric ignores the client.
            return 1.0 if sample.prediction.get_raw_data() == sample.reference.get_raw_data() else 0.0

Example 2, a custom aggregator only, for the built-in ``TextFuzzyMatch``::

    from dataclasses import dataclass

    from metric_library import Aggregator
    from metric_library.core.registry import MetricRegistry
    from metric_library.metrics.match import TextFuzzyMatch

    @dataclass(frozen=True)
    class PassRate(Aggregator):
        # The share of the completed samples that score threshold or more.

        threshold: float
        name = "pass_rate"

        def reduce(self, completed):
            passed = sum(sample.score >= self.threshold for sample in completed)
            return passed / len(completed)

    @MetricRegistry.register
    class TextFuzzyPassRate(TextFuzzyMatch):
        # TextFuzzyMatch, reported as the share of the samples whose
        # prediction is at least 0.9 similar to its reference.

        default_aggregation_method = PassRate(0.9)

With ``--metrics TextFuzzyPassRate``, the run reports that share, and
``--metrics TextFuzzyMatch`` still reports the mean similarity. A subclass of
an LLM metric, such as ``LLMCorrectness`` from
``metric_library.metrics.llm_correctness``, reports the share of the samples
that the judge scores 0.9 or more in the same way.

Example 3, a custom metric with a custom aggregator::

    from dataclasses import dataclass

    from metric_library import Aggregator, SampleOutput
    from metric_library.core.base import Metric
    from metric_library.core.registry import MetricRegistry

    @dataclass(frozen=True)
    class PooledRecall(Aggregator):
        # The reference words found over all reference words, pooled over
        # the samples.

        name = "pooled_recall"

        def reduce(self, completed):
            found = sum(sample.details["found"] for sample in completed)
            words = sum(sample.details["words"] for sample in completed)
            return found / words if words else 1.0

    @MetricRegistry.register
    class WordRecall(Metric):
        # The share of the reference words that the prediction contains.

        default_aggregation_method = PooledRecall()

        def compute(self, sample, client):
            reference = str(sample.reference.get_raw_data()).split()
            prediction = set(str(sample.prediction.get_raw_data()).split())
            found = sum(word in prediction for word in reference)
            return SampleOutput(
                score=found / len(reference) if reference else 1.0,
                details={"found": found, "words": len(reference)},
            )

``WordRecall`` pools the word counts, so a sample with more reference words
counts more. With the predictions ``the cat sat`` and ``a dog`` against the
references ``the cat sat on the mat`` and ``a dog``, it reports 0.75, 6 of 8
words, where the mean of the sample scores is 0.833.
"""
