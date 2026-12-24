"""Training-only search spaces and timing for nested comparisons."""

import json
import sys
import time
from contextlib import contextmanager
from itertools import product
from typing import Sequence

import numpy as np

from ._ml_estimators import optional
from ._native_common import clean_json


def _defaults(name, backend, task):
    if backend == "rust":
        return {
            "LR": {"lambda": [0.01, 0.1, 1.0]},
            "Ridge": {"lambda": [0.01, 0.1, 1.0]},
            "KNN": {"k": [3, 5, 7]},
            "RandomForest": {"max_depth": [3, 6, None]},
            "GaussianNB": {"var_smoothing": [1e-8, 1e-6, 1e-4]},
        }.get(name, {})
    if name in ("RandomForest", "ExtraTrees", "DecisionTree"):
        return {"max_depth": [3, 6, None]}
    if name in ("LR", "SVM") or name == "ElasticNet" and task != "regression":
        return {"C": [0.1, 1.0, 10.0]}
    if name in ("ElasticNet", "Ridge"):
        return {"alpha": [0.01, 0.1, 1.0]}
    if name in ("XGBoost", "CatBoost", "LightGBM", "GradientBoosting", "AdaBoost"):
        return {"learning_rate": [0.03, 0.1, 0.3]}
    return {
        "GaussianNB": {"var_smoothing": [1e-8, 1e-6, 1e-4]},
        "KNN": {"n_neighbors": [3, 5, 7]},
        "QDA": {"reg_param": [0.1, 0.5, 1.0]},
        "LDA": {"shrinkage": ["auto", 0.1, 0.5]},
        "MLP": {"alpha": [0.0001, 0.001, 0.01]},
    }.get(name, {})


def candidates(name, config, model_params, param_grid) -> list[dict[str, object]]:
    defaults = model_params.get(name, {})
    if not isinstance(defaults, dict):
        raise ValueError("Supply a dictionary of fixed parameters per model.")
    if config["tuning"] is None:
        return [defaults]
    grid = param_grid.get(name)
    if grid is None:
        grid = _defaults(name, config["backends"][name], config["task"]) if not param_grid else {}
    choices: Sequence[dict[str, object]]
    if isinstance(grid, dict):
        if any(not isinstance(v, (tuple, list)) or not v for v in grid.values()):
            raise ValueError("Each parameter grid field must provide a nonempty list of values.")
        choices = [dict(zip(grid, values)) for values in product(*grid.values())]
    elif isinstance(grid, (list, tuple)) and grid and all(isinstance(p, dict) for p in grid):
        choices = grid
    else:
        raise ValueError("Use a parameter grid dictionary or a list of candidate dictionaries.")
    return [{**defaults, **choice} for choice in choices]


def _bayesian_indices(space, count, seed, scores):
    """TPE over a finite, explicit domain. Repeated suggestions reuse the inner scores."""
    optuna = optional("optuna", "optimize")
    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=min(5, max(1, count // 3)))
    study = optuna.create_study(direction="maximize", sampler=sampler)
    keys = sorted(space[0])
    # Rectangular grids can learn a posterior by parameter. A list of
    # conditional settings is itself a single categorical hyperparameter.
    rows = (
        [tuple(json.dumps(clean_json(row[key]), sort_keys=True) for key in keys) for row in space]
        if all(sorted(row) == keys for row in space)
        else []
    )
    values = [list(dict.fromkeys(v)) for v in zip(*rows)]
    size = 1
    for field in values:
        size *= len(field)
    independent = bool(rows) and len(set(rows)) == size == len(space)
    lookup = {row: i for i, row in enumerate(rows)}
    rng = np.random.default_rng(seed)
    for _ in range(count):
        trial = study.ask()
        if independent:
            key = tuple(trial.suggest_categorical(k, choices) for k, choices in zip(keys, values))
            index = lookup[key]
        else:
            index = trial.suggest_categorical("candidate", range(len(space)))
        if index in scores:
            study.tell(trial, scores[index])
            index = int(rng.choice([i for i in range(len(space)) if i not in scores]))
            assignment = dict(zip(keys, rows[index])) if independent else {"candidate": index}
            study.enqueue_trial(assignment)
            trial = study.ask()
            if independent:
                for k, choices in zip(keys, values):
                    trial.suggest_categorical(k, choices)
            else:
                trial.suggest_categorical("candidate", range(len(space)))
        yield index
        study.tell(trial, scores[index])


def search(space, config, seed, evaluate):
    """Return the best specification and all inner validation results."""
    if len(space) == 1:
        return space[0], []
    count = min(len(space), config["n_trials"])
    scores: dict[int, float] = {}
    if config["tuning"] == "random":
        indices = np.random.default_rng(seed).choice(len(space), size=count, replace=False).tolist()
    elif config["tuning"] in ("bayesian", "optuna"):
        indices = _bayesian_indices(space, count, seed, scores)
    else:
        indices = range(len(space))
    audit = []
    for trial, index in enumerate(indices, 1):
        fold_scores = evaluate(space[index])
        mean = float(np.mean(fold_scores))
        scores[index] = -mean if config["task"] == "regression" else mean
        audit.append(
            dict(
                trial=trial,
                candidate=index,
                params=json.dumps(clean_json(space[index]), ensure_ascii=False, sort_keys=True),
                mean_score=mean,
                fold_scores=json.dumps(fold_scores),
            )
        )
    winner = max(scores, key=lambda i: (scores[i], -i))
    for row in audit:
        row["selected"] = row["candidate"] == winner
    return space[winner], audit


class Resources:
    """Measure wall/CPU time per stage and process RSS when available."""

    def __init__(self):
        self.rows = []
        try:
            from psutil import Process
        except ImportError:
            self.process = None
        else:
            self.process = Process()

    @contextmanager
    def measure(self, stage, model, repeat, fold, fraction):
        start = time.perf_counter()
        cpu = time.process_time()
        yield
        elapsed = time.perf_counter() - start
        used = time.process_time() - cpu
        rss = peak = None
        if self.process is not None:
            memory = self.process.memory_info()
            rss = memory.rss / (1024**2)
            if hasattr(memory, "peak_wset"):
                peak = memory.peak_wset / (1024**2)
        if peak is None and sys.platform != "win32":
            try:
                import resource
            except ImportError:
                pass
            else:
                denominator = 1024**2 if sys.platform == "darwin" else 1024
                peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / denominator
        self.rows.append(
            dict(
                stage=stage,
                model=model,
                repeat=repeat,
                fold=fold,
                fraction=fraction,
                wall_seconds=elapsed,
                cpu_seconds=used,
                rss_mb=rss,
                peak_rss_mb=peak,
            )
        )
