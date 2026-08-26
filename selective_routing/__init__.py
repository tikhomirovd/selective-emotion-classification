"""Cost-aware selective routing for closed-label emotion classification.

An encoder classifies every example and scores its own confidence; only
low-confidence examples may be forwarded to an optional verifier. The package
is organised around that pipeline:

    data_utils    dataset loading and Ekman-7 label alignment
    agents        the encoder, the confidence estimator, and verifier slots
    graph         the router and the classify-then-verify graph
    calibration   temperature scaling and split-conformal wrappers
    search        NSGA-II over confidence methods, thresholds and verifier slots
    evaluation    selective-prediction metrics and cost accounting
    stats         paired tests used for the slice comparisons
    paths         where cached predictions live

The reproduction entry points live in ``scripts/``; see the repository README.
"""

__version__ = "1.0.0"
