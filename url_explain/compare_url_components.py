"""Measure logistic regression with full URLs, hosts alone, and paths alone."""

import argparse
import warnings
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from .compare_deep_link_refits import operating_point, predict_benign, prepare_deep_link_splits
from .compare_fresh_models import CATALOGS, catalog_deep_links, deep_link_weights
from .data import SEED, domain_group, write_json
from .experiment_warn_only import scores_for, threshold_for
from .model import load_model
from .rebuild_dataset import describe
from .validate_training_data import BUDGET, by_source_scores, prepare_legitphish


def hosts(urls):
    return [urlsplit(url).hostname for url in urls]


def paths(urls):
    return [urlsplit(url).path or "/" for url in urls]


def clustered_interval(flags, domains):
    if flags.all() or not flags.any():
        return None
    count = Counter(domains)
    alerted = Counter(domain for domain, flag in zip(domains, flags) if flag)
    sizes = np.array(list(count.values()))
    warnings = np.array([alerted[domain] for domain in count])
    rng = np.random.default_rng(SEED)
    rates = []
    for _ in range(1000):
        selected = rng.integers(len(sizes), size=len(sizes))
        rates.append(warnings[selected].sum() / sizes[selected].sum())
    return np.quantile(rates, [0.025, 0.975]).tolist()


def run(args):
    parts, sources, _, reserved = prepare_deep_link_splits(args)
    baseline = load_model(args.baseline)
    train = parts["train"]
    urls = [row[0] for row in train]
    labels = [row[1] for row in train]
    weights = deep_link_weights(train)
    fitted = {}
    for name, transform in (("full_url", None), ("host_only", hosts), ("path_only", paths)):
        print(f"Fitting {name} on {len(train):,} URLs", flush=True)
        pipeline = clone(baseline.pipeline)
        if transform is not None:
            pipeline.steps.insert(0, ("url_component", FunctionTransformer(transform)))
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            pipeline.fit(urls, labels, classifier__sample_weight=weights)
        classifier = pipeline.named_steps["classifier"]
        if np.max(classifier.n_iter_) >= classifier.max_iter:
            raise ValueError(f"{name} hit the logistic-regression iteration cap")
        validation = by_source_scores(pipeline, parts["validation"])
        threshold = threshold_for({key: pair for key, pair in validation.items() if 0 in pair[1]}, BUDGET)
        fitted[name] = (pipeline, validation, threshold, int(np.max(classifier.n_iter_)))
    print("Thresholds frozen; scoring comparison sets", flush=True)

    catalog_urls = {name: catalog_deep_links(getattr(args, name), name, reserved)[0] for name in CATALOGS}
    catalog_domains = {key: [domain_group(url) for url in links] for key, links in catalog_urls.items()}
    phish_rows, phish_audit = prepare_legitphish(args.legitphish, reserved)
    dataset = [(url, label, group) for url, label, group, _ in phish_rows]
    phish_domains = [group for _, label, group in dataset if label == 1]
    results = {}
    for name, (model, validation, threshold, iterations) in fitted.items():
        development = by_source_scores(model, parts["development_test"])
        catalogs = {key: predict_benign(model, links) for key, links in catalog_urls.items()}
        scores, external_labels = scores_for(model, dataset)
        result = operating_point(threshold, validation, development, catalogs, (phish_rows, phish_audit, scores, external_labels))
        if not result["validation_passes_each_source"]:
            raise ValueError(f"{name} exceeds the validation budget")
        result["solver_iterations"] = iterations
        result["legitphish"]["domain_bootstrap_recall_95_interval"] = clustered_interval(scores[external_labels == 1] >= threshold, phish_domains)
        for key, values in catalogs.items():
            result["benign_catalogs"][key]["domain_bootstrap_false_warning_rate_95_interval"] = clustered_interval(values >= threshold, catalog_domains[key])
        results[name] = result
        print(f"Evaluated {name}", flush=True)
    return {
        "scikit_learn_version": sklearn.__version__,
        "sources": sources,
        "partitions": {name: describe(data) for name, data in parts.items()},
        "validation_false_warning_budget_per_source": BUDGET,
        "scope": "Domain-disjoint development splits and repeated external cohorts. Historical source collection dates are unverified, so temporal generalization remains unmeasured.",
        "intervals": "Percentile bootstrap with 1,000 replicates by domain. Null marks all-zero or all-one observations where resampling is degenerate.",
        "models": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "ebbu2017", "phishtank_common_crawl", "phishing", "benign", "benign_deep_links",
        "deep_link_audit", "awesome_selfhosted", "dmoz_directory", "legitphish", "baseline", "report",
    ):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        write_json(args.report, run(args))
