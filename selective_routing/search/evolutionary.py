"""
AutoMAS-lite: Evolutionary search over graph configurations.

Algorithm:
  1. Initialise population (random + optional seed from manual cascade)
  2. Evaluate each config on the validation set
  3. Select via NSGA-II Pareto dominance (or weighted scalar for ablations)
  4. Produce next generation via mutation and crossover
  5. Repeat for budget evaluations
  6. Return Pareto front of configs

Evaluation of each config is intentionally lightweight:
  - Load fast classifier from checkpoint (frozen weights)
  - Run inference on validation set
  - Compute fitness metrics

The search finds the best *structure*; full training happens after search.
"""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from selective_routing.search.config_space import ConfigSpace, GraphConfig
from selective_routing.search.fitness import FitnessResult, non_dominated_sort

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Individual in the population
# ---------------------------------------------------------------------------
@dataclass
class Individual:
    config: GraphConfig
    fitness: Optional[FitnessResult] = None
    eval_time: float = 0.0

    def is_evaluated(self) -> bool:
        return self.fitness is not None


# ---------------------------------------------------------------------------
# Evolutionary search
# ---------------------------------------------------------------------------
@dataclass
class SearchResult:
    """Returned by EvolutionarySearch.run()."""
    pareto_front: List[Individual]            # non-dominated configs
    all_individuals: List[Individual]         # every evaluated individual
    best_scalar: Individual                   # best by weighted scalar
    history: List[Dict[str, Any]] = field(default_factory=list)


class EvolutionarySearch:
    """
    AutoMAS-lite evolutionary search.

    Args:
        config_space: defines valid configurations and mutation operators
        eval_fn: callable(GraphConfig) → FitnessResult
            This is the user-provided evaluation function that runs the graph
            on the validation set and returns fitness metrics.
        population_size: number of individuals per generation
        n_generations: number of generations (budget = pop_size × n_gen)
        mutation_rate: probability of mutating a child
        crossover_rate: probability of crossover vs pure mutation
        seed_configs: optional list of GraphConfig to include in gen 0
        log_dir: directory to save search logs (None = no logging)
        use_pareto: if True, NSGA-II selection; if False, scalar selection
        random_seed: RNG seed for reproducibility
    """

    def __init__(
        self,
        config_space: ConfigSpace,
        eval_fn: Callable[[GraphConfig], FitnessResult],
        population_size: int = 20,
        n_generations: int = 10,
        mutation_rate: float = 0.8,
        crossover_rate: float = 0.3,
        seed_configs: Optional[List[GraphConfig]] = None,
        log_dir: Optional[str] = None,
        use_pareto: bool = True,
        random_seed: int = 42,
    ):
        self.space = config_space
        self.eval_fn = eval_fn
        self.pop_size = population_size
        self.n_generations = n_generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.seed_configs = seed_configs or []
        self.log_dir = Path(log_dir) if log_dir else None
        self.use_pareto = use_pareto

        random.seed(random_seed)
        np.random.seed(random_seed)

    # ------------------------------------------------------------------
    def run(self) -> SearchResult:
        all_individuals: List[Individual] = []
        history: List[Dict[str, Any]] = []

        # --- Generation 0: initialise population ---
        population = self._init_population()
        population = self._evaluate_population(population, all_individuals)

        for gen in range(self.n_generations):
            logger.info(f"Generation {gen + 1}/{self.n_generations} | "
                        f"pop_size={len(population)}")

            # Selection
            parents = self._select(population)

            # Reproduction
            offspring = self._reproduce(parents)

            # Evaluate offspring
            offspring = self._evaluate_population(offspring, all_individuals)

            # Combine and truncate
            combined = population + offspring
            population = self._truncate(combined)

            # Log generation summary
            best = max(population, key=lambda ind: ind.fitness.scalar
                       if ind.fitness else -1e9)
            gen_log = {
                "generation": gen + 1,
                "best_scalar": best.fitness.scalar if best.fitness else None,
                "best_f1": best.fitness.macro_f1_accepted if best.fitness else None,
                "best_cost": best.fitness.avg_cost if best.fitness else None,
                "best_config": best.config.to_dict(),
            }
            history.append(gen_log)
            logger.info(f"  Best scalar={gen_log['best_scalar']:.4f} | "
                        f"F1={gen_log['best_f1']:.4f} | "
                        f"cost={gen_log['best_cost']:.2f}")

            if self.log_dir:
                self._save_log(history)

        # --- Build results ---
        evaluated = [ind for ind in all_individuals if ind.is_evaluated()]
        fitness_list = [ind.fitness for ind in evaluated]
        front_indices = non_dominated_sort(fitness_list)[0] if self.use_pareto else []
        pareto_front = [evaluated[i] for i in front_indices]

        best_scalar = max(evaluated, key=lambda ind: ind.fitness.scalar)

        return SearchResult(
            pareto_front=pareto_front,
            all_individuals=evaluated,
            best_scalar=best_scalar,
            history=history,
        )

    # ------------------------------------------------------------------
    def _init_population(self) -> List[Individual]:
        population = [Individual(cfg) for cfg in self.seed_configs]
        while len(population) < self.pop_size:
            population.append(Individual(self.space.sample()))
        return population[: self.pop_size]

    # ------------------------------------------------------------------
    def _evaluate_population(
        self,
        population: List[Individual],
        all_individuals: List[Individual],
    ) -> List[Individual]:
        for ind in population:
            if not ind.is_evaluated():
                t0 = time.time()
                try:
                    ind.fitness = self.eval_fn(ind.config)
                except Exception as e:
                    logger.warning(f"Evaluation failed for config "
                                   f"{ind.config.to_dict()}: {e}")
                    # Assign worst possible fitness
                    from selective_routing.search.fitness import FitnessResult
                    ind.fitness = FitnessResult(
                        macro_f1_all=0.0, macro_f1_accepted=0.0,
                        coverage_at_5pct_risk=0.0, coverage_at_10pct_risk=0.0,
                        avg_cost=999.0, verifier_call_rate=1.0, scalar=-999.0,
                    )
                ind.eval_time = time.time() - t0
                all_individuals.append(ind)
        return population

    # ------------------------------------------------------------------
    def _select(self, population: List[Individual]) -> List[Individual]:
        """Tournament selection (size 2) — works for both Pareto and scalar."""
        parents: List[Individual] = []
        while len(parents) < self.pop_size:
            a, b = random.sample(population, 2)
            if a.fitness and b.fitness:
                if self.use_pareto and a.fitness.dominates(b.fitness):
                    parents.append(a)
                elif self.use_pareto and b.fitness.dominates(a.fitness):
                    parents.append(b)
                else:
                    # Fallback: scalar comparison
                    winner = a if (a.fitness.scalar >= b.fitness.scalar) else b
                    parents.append(winner)
        return parents

    # ------------------------------------------------------------------
    def _reproduce(self, parents: List[Individual]) -> List[Individual]:
        offspring: List[Individual] = []
        random.shuffle(parents)
        for i in range(0, len(parents) - 1, 2):
            p1, p2 = parents[i], parents[i + 1]
            if random.random() < self.crossover_rate:
                child_cfg = self.space.crossover(p1.config, p2.config)
            else:
                child_cfg = p1.config
            if random.random() < self.mutation_rate:
                child_cfg = self.space.mutate(child_cfg)
            offspring.append(Individual(child_cfg))
        return offspring

    # ------------------------------------------------------------------
    def _truncate(self, combined: List[Individual]) -> List[Individual]:
        """Keep top pop_size by scalar (simple elitism)."""
        evaluated = [ind for ind in combined if ind.is_evaluated()]
        evaluated.sort(key=lambda ind: ind.fitness.scalar, reverse=True)
        return evaluated[: self.pop_size]

    # ------------------------------------------------------------------
    def _save_log(self, history: List[Dict[str, Any]]) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / "search_history.json"
        with open(log_path, "w") as f:
            json.dump(history, f, indent=2)
