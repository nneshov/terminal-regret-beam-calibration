"""Shared, storage-independent paid beam-query benchmark primitives."""
from .primitives import (
    SEED, SHRINKAGE_GRID, DELTA_GRID, ALPHA_GRID, STOP_Q_GRID,
    GaussianPowerModel, PathTrace, fit_gaussian, generate_paths,
    evaluate_paths, replay_static, train_optimal_subsets,
    metric_values, grid_metrics, select_validation,
)
