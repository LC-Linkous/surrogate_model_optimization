#! /usr/bin/python3

##--------------------------------------------------------------------\
#   surrogate_model_optimization
#   './surrogate_model_optimization/tests/test_state_machine.py'
#   Checks of the optimizer state machines and of the surrogate model
#   loop, run by the CI (.github/workflows/tests.yml) and locally with:
#
#       pip install numpy pandas pytest pytest-timeout
#       pytest
#
#   These tests do NOT check how well an optimizer searches, or whether a
#   surrogate model helps. They check the rules that every run has to
#   follow, whatever the objective function:
#       * the run always ends
#       * 'iter' is the number of calls of the REAL objective function
#       * the reported best is a location that was really evaluated with
#         the real objective function, and it is the best one that was.
#         A value predicted by the surrogate model is never a result
#       * nothing outside the bounds or the constraints is evaluated
#       * a failed evaluation (noError=False) counts, and is never scored
#
#   Three groups:
#       1. every optimizer in src/optimizers on its own (no surrogate model)
#       2. every base optimizer with a surrogate model, for several models
#       3. every optimizer as the INNER optimizer that searches the model
#
#   Every run uses a fixed seed, so a failure can be repeated.
##--------------------------------------------------------------------\

import contextlib
import os
import sys

import numpy as np
import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, 'src')
sys.path.insert(0, SRC)

from optimizers.surrogate_pso_python import swarm as pso_p_swarm                # noqa: E402
from optimizers.surrogate_pso_basic import swarm as pso_b_swarm                 # noqa: E402
from optimizers.surrogate_pso_quantum import swarm as pso_q_swarm               # noqa: E402
from optimizers.surrogate_cat_swarm import swarm as catswarm                    # noqa: E402
from optimizers.surrogate_sand_cat import swarm as sand_cat_swarm               # noqa: E402
from optimizers.surrogate_cat_quantum import swarm as cat_q_swarm               # noqa: E402
from optimizers.surrogate_chicken_swarm import swarm as chicken_swarm           # noqa: E402
from optimizers.surrogate_chicken_2015_improved import swarm as chicken_i15_swarm   # noqa: E402
from optimizers.surrogate_chicken_quantum import swarm as chicken_q_swarm       # noqa: E402
from optimizers.surrogate_chicken_2022_improved import swarm as chicken_i22_swarm   # noqa: E402
from optimizers.surrogate_qea import qea                                        # noqa: E402
from optimizers.surrogate_ga import GeneticAlgorithm                            # noqa: E402
from optimizers.surrogate_de import de                                          # noqa: E402
from optimizers.surrogate_direct import direct                                  # noqa: E402
from optimizers.surrogate_glods import glods                                    # noqa: E402
from optimizers.multi_glods.surrogate_multi_glods import multi_glods            # noqa: E402
from optimizers.surrogate_bayesian import BayesianOptimization                  # noqa: E402

from surrogate_model.RBF_network import RBFNetwork                              # noqa: E402
from surrogate_model.gaussian_process import GaussianProcess                    # noqa: E402
from surrogate_model.kriging_regression import Kriging                          # noqa: E402
from surrogate_model.polynomial_regression import PolynomialRegression          # noqa: E402
from surrogate_model.polynomial_chaos_expansion import PolynomialChaosExpansion  # noqa: E402
from surrogate_model.KNN_regression import KNNRegression                        # noqa: E402
from surrogate_model.decision_tree_regression import DecisionTreeRegression     # noqa: E402
from surrogate_model.matern_process import MaternProcess                        # noqa: E402
from surrogate_model.lagrangian_linear_regression import LagrangianLinearRegression            # noqa: E402
from surrogate_model.lagrangian_polynomial_regression import LagrangianPolynomialRegression    # noqa: E402

# ------------------------------------------------------- what is tested
# The settings are the ones in src/development_test.py, with smaller swarms where
# noted so that a short run still has several surrogate rounds.
CHICKENS = {'RN': 10, 'HN': 20, 'MN': 15, 'CN': 20, 'G': 70}


def bayes_settings(n=None):
    # a new model for every optimizer, because the optimizer trains it.
    # NUM_RESTARTS is 25 in development_test.py; 5 keeps the tests fast
    return {'XI': 0.01, 'NUM_RESTARTS': 5, 'INIT_PTS': 1, 'SM_MODEL': PolynomialRegression(degree=5)}


# name: (class, settings, evaluations in a test run, can be the BASE optimizer of a surrogate model)
OPTIMIZERS = {
    'pso_python':      (pso_p_swarm, lambda n: {'NO_OF_PARTICLES': 12, 'T_MOD': 0.65, 'BOUNDARY': 1, 'WEIGHTS': [[0.7, 1.5, 0.5]], 'VLIM': 0.5}, 200, True),
    'pso_basic':       (pso_b_swarm, lambda n: {'NO_OF_PARTICLES': 12, 'BOUNDARY': 1, 'WEIGHTS': [[0.7, 1.5, 0.5]], 'VLIM': 0.5}, 200, True),
    'pso_quantum':     (pso_q_swarm, lambda n: {'NO_OF_PARTICLES': 12, 'BOUNDARY': 1, 'WEIGHTS': [[0.7, 1.5, 0.5]], 'BETA': 0.5}, 200, True),
    'cat_swarm':       (catswarm, lambda n: {'NO_OF_PARTICLES': 8, 'BOUNDARY': 1, 'WEIGHTS': [2], 'VLIM': 1.5, 'MR': 0.02, 'SMP': 5, 'SRD': 0.45, 'CDC': 2, 'SPC': True}, 200, True),
    'sand_cat':        (sand_cat_swarm, lambda n: {'NO_OF_PARTICLES': 8, 'BOUNDARY': 1}, 200, True),
    'cat_quantum':     (cat_q_swarm, lambda n: {'NO_OF_PARTICLES': 8, 'BOUNDARY': 1, 'WEIGHTS': [2], 'MR': 0.02, 'SMP': 5, 'SRD': 0.45, 'CDC': 2, 'SPC': True, 'BETA': 0.5}, 200, True),
    'chicken_swarm':   (chicken_swarm, lambda n: dict(CHICKENS, BOUNDARY=1), 260, True),
    'chicken_2015':    (chicken_i15_swarm, lambda n: dict(CHICKENS, BOUNDARY=1, MIN_WEIGHT=0.4, MAX_WEIGHT=0.9, LEARNING_CONSTANT=0.4), 260, True),
    'chicken_quantum': (chicken_q_swarm, lambda n: dict(CHICKENS, BOUNDARY=1, BETA=0.5, QUANTUM_ROOSTERS=True), 260, True),
    'chicken_2022':    (chicken_i22_swarm, lambda n: {'BOUNDARY': 1, 'RN': 15, 'HN': 35, 'MN': 35, 'CN': 15, 'G': 10, 'MIN_WEIGHT': 0.4, 'MAX_WEIGHT': 0.9, 'C1': 2, 'C2': 2, 'PED': 0.25}, 320, True),
    'qea':             (qea, lambda n: {'NO_OF_REGISTERS': 11, 'BOUNDARY': 1, 'BITS_PER_VAR': 16, 'DELTA_THETA': 0.08}, 200, True),
    # one gene with one feature per input, so that every individual is a location
    'ga':              (GeneticAlgorithm, lambda n: {'POPULATION_SIZE': 30, 'NUM_GENES': 1, 'MAX_GENES': 1, 'NUM_FEATURES': n, 'MUTATION_RATE': 0.03, 'SCALE_FACTOR': 0.25,
                                                     'SPAWN_CHANCE': 0.2, 'REMOVE_CHANCE': 0.03, 'MUTATE_ATTEMPTS': 1, 'CROSS_RATE': 0.7, 'VARIABLE_LENGTH': False}, 240, True),
    'de':              (de, lambda n: {'POPULATION_SIZE': 20, 'BOUNDARY': 1, 'MUTATION_F': 0.7, 'CROSS_RATE': 0.8, 'STRATEGY': 1}, 200, True),
    'direct':          (direct, lambda n: {'EPS': 1e-4}, 200, True),
    'glods':           (glods, lambda n: {'BP': 0.5, 'GP': 1, 'SF': 2, 'R_TOL': 1e-6}, 200, True),
    # these two cannot be the base optimizer of a surrogate model (see development_test.py).
    # they run on their own, and as the inner optimizer
    'multi_glods':     (multi_glods, lambda n: {'BP': 0.5, 'GP': 1, 'SF': 1, 'R_TOL': 1e-6}, 200, False),
    'bayesian':        (BayesianOptimization, bayes_settings, 30, False),
}
BASES = [name for name, o in OPTIMIZERS.items() if o[3]]
ENDS_EARLY = {'multi_glods', 'glods'}       # can finish by themselves before maxit
# DIRECT cannot move a sample, so a sample that violates a constraint is given a penalty
# and counted as an iteration without calling the objective function
COUNTS_SKIPPED_SAMPLES = {'direct'}
BOUNDARY_TYPES = [1, 2, 3, 4]      # 1 = random, 2 = reflecting, 3 = absorbing, 4 = invisible

# the surrogate models, with the settings in development_test.py
MODELS = {
    'RBF':                   lambda: RBFNetwork(kernel='gaussian', epsilon=1.0),
    'gaussian_process':      lambda: GaussianProcess(length_scale=1.0, noise=1e-10),
    'kriging':               lambda: Kriging(length_scale=1.0, noise=1e-10),
    'polynomial_regression': lambda: PolynomialRegression(degree=5),
    'polynomial_chaos':      lambda: PolynomialChaosExpansion(degree=5),
    'KNN':                   lambda: KNNRegression(n_neighbors=3, weights='uniform'),
    'decision_tree':         lambda: DecisionTreeRegression(max_depth=5),
    'matern':                lambda: MaternProcess(length_scale=1.1, noise=1e-10, nu=3/2),
    'lagrangian_linear':     lambda: LagrangianLinearRegression(noise=1e-10, constraint_degree=1),
    'lagrangian_polynomial': lambda: LagrangianPolynomialRegression(degree=5, noise=1e-10, constraint_degree=3),
}
SM_MAXIT = 60          # steps of the inner optimizer on the model, per surrogate round
SM_MAXIT_BAYESIAN = 8  # the Bayesian optimizer refits its own model on every step
# ----------------------------------------------------------------------

SEEDS = [0, 1]
MAX_PASSES = 20000    # passes of the control loop without a new evaluation = a hang
SEEDED_MODULES = sorted({o[0].__module__ for o in OPTIMIZERS.values()} | {'optimizers.multi_glods.multiglods_ctl'})


# ------------------------------------------------------ test problems
def himmelblau(x):
    return [(x[0]**2 + x[1] - 11)**2 + (x[0] + x[1]**2 - 7)**2]


def two_outputs(x):
    # 3 inputs, 2 outputs
    return [(x[0] - 0.5)**2, (x[1] - 0.3)**2 + x[2]]


def sphere(*center):
    return lambda x: [float(sum((a - b)**2 for a, b in zip(x, center)))]


@contextlib.contextmanager
def seeded(seed):
    """Run with seeded random generators.
    Each optimizer makes its own unseeded generator and draws the starting locations
    with it, so setting 'opt.rng' afterwards is too late for a repeatable run. This
    swaps the generators the optimizer modules imported for seeded ones. The inner
    optimizer is created again in every surrogate round, so this is also used while
    a run is stepped."""
    saved = []
    for name in SEEDED_MODULES:
        module = sys.modules[name]
        for attr in ('MT19937', 'default_rng'):
            if hasattr(module, attr):
                original = getattr(module, attr)
                saved.append((module, attr, original))
                setattr(module, attr, lambda *args, _original=original: _original(seed))
    try:
        yield
    finally:
        for module, attr, original in saved:
            setattr(module, attr, original)


class Parent:
    """The part of development_test.py that the optimizers call: it owns the surrogate
    model, and creates the inner optimizer that searches the model."""

    def __init__(self, run, model, inner):
        self.run = run
        self.sm_approx = MODELS[model]() if model else None
        self.inner = inner
        self.sm_tol = 1e-4
        self.sm_maxit = SM_MAXIT_BAYESIAN if inner == 'bayesian' else SM_MAXIT
        self.rounds = 0             # surrogate rounds: the model was fitted and searched
        self.predictions = 0        # calls of the model in place of the objective function

    def fit_model(self, x, y):
        self.sm_approx.fit(x, y)

    def model_predict(self, x, output_size=None):
        self.predictions += 1
        return self.sm_approx.predict(x, len(self.run.targets) if output_size is None else output_size)

    def model_get_variance(self):
        return self.sm_approx.calculate_variance()

    def fit_and_create_surogate(self, opt_M, opt_F_Pb, surrogateOptimizer):
        self.fit_model(opt_M, opt_F_Pb)
        self.rounds += 1
        settings = OPTIMIZERS[self.inner][1](len(self.run.lb))
        return surrogateOptimizer([list(self.run.lb)], [list(self.run.ub)], np.zeros(len(self.run.targets)).tolist(),
                                  self.sm_tol, self.sm_maxit,
                                  obj_func=self.model_predict, constr_func=self.run.constr_func,
                                  opt_df=pd.DataFrame({k: [v] for k, v in settings.items()}),
                                  parent=self)

    def get_surrogate_model_settings(self):
        settings = OPTIMIZERS[self.inner][1](len(self.run.lb))
        return pd.DataFrame({k: [v] for k, v in settings.items()}), self.sm_tol, self.sm_maxit

    def debug_message_printout(self, txt):
        pass

    def record_params(self):
        pass


class Run:
    """One optimizer and a record of every call of the REAL objective function."""

    def __init__(self, name, func=himmelblau, lb=(-5, -5), ub=(5, 5), targets=(0,), maxit=None,
                 tol=1e-12, seed=0, constraint=None, fails=None, threshold=None, settings=None,
                 model=None, inner='pso_basic'):
        cls, make_settings, default_maxit, _ = OPTIMIZERS[name]
        self.name = name
        self.func = func
        self.lb, self.ub = np.array(lb, float), np.array(ub, float)
        self.targets = np.array(targets, float)
        self.threshold = None if threshold is None else np.array(threshold)
        self.constraint = constraint or (lambda x: True)
        self.fails = fails or (lambda n, x: False)   # fails(call number, x) -> True to fail
        self.calls = []       # (x, succeeded) for every real objective function call
        self.best = np.inf    # best distance from the targets over the successful calls
        self.best_x = None
        self.maxit = default_maxit if maxit is None else maxit
        self.seed = seed
        self.parent = Parent(self, model, inner)
        p = make_settings(len(lb))
        p.update(settings or {})
        np.random.seed(seed)                        # for any use of the global numpy generator
        with seeded(seed):
            self.opt = cls([list(lb)], [list(ub)], list(targets), tol, self.maxit,
                           self.objective, self.constr_func,
                           pd.DataFrame({k: [v] for k, v in p.items()}),
                           parent=self.parent,
                           evaluate_threshold=threshold is not None,
                           obj_threshold=threshold,
                           useSurrogateModel=model is not None,
                           surrogateOptimizer=OPTIMIZERS[inner][0] if model is not None else None)
        self.global_state = np.random.get_state()   # so that runs do not share the global generator

    @staticmethod
    def flat(X):
        return np.array(X, dtype=float).ravel()

    def constr_func(self, X):
        return bool(self.constraint(self.flat(X)))

    def distance(self, outputs):
        """Distance from the targets, by the rules in the README (target or threshold)."""
        out = np.array(outputs, float).ravel()
        d = np.abs(self.targets - out)
        if self.threshold is not None:
            eps = np.finfo(float).eps
            d = np.where((self.threshold == 1) & (out <= self.targets), eps, d)
            d = np.where((self.threshold == 2) & (out >= self.targets), eps, d)
        return float(np.linalg.norm(d))

    def objective(self, X, NO_OF_OUTS=1):
        x = self.flat(X)
        if self.fails(len(self.calls), x):
            self.calls.append((x.copy(), False))
            return [0.0] * len(self.targets), False
        self.calls.append((x.copy(), True))
        out = self.func(x)
        d = self.distance(out)
        if d < self.best:
            self.best, self.best_x = d, x.copy()
        return list(out), True

    def loop(self, passes=None):
        """The control loop from the README. Fails the test if the run hangs."""
        idle = done = 0
        np.random.set_state(self.global_state)
        with seeded(self.seed):
            while not self.opt.complete() and (passes is None or done < passes):
                n = len(self.calls)
                self.opt.step(True)
                self.opt.call_objective(True)
                done += 1
                idle = 0 if len(self.calls) != n else idle + 1
                assert idle < MAX_PASSES, \
                    f'HANG: {MAX_PASSES} passes without an evaluation, iter={self.iter}, complete() never True'
        self.global_state = np.random.get_state()
        return self

    @property
    def iter(self):
        return int(self.opt.get_convergence_data()[0])

    @property
    def reported(self):
        return float(self.opt.get_convergence_data()[1])

    @property
    def solution(self):
        return self.flat(self.opt.get_optimized_soln())

    @property
    def points(self):
        return np.array([x for x, ok in self.calls])

    def check_result(self):
        """The reported best is the best location the REAL objective evaluated, with its own score."""
        assert self.best_x is not None, 'no successful evaluation in this run'
        assert self.reported == pytest.approx(self.best, rel=1e-9, abs=1e-12), \
            f'reported best {self.reported:.6g}, best really evaluated {self.best:.6g}'
        sol = self.solution
        assert any(ok and np.allclose(x, sol, rtol=0, atol=1e-12) for x, ok in self.calls), \
            f'the reported solution {sol} was never evaluated with the real objective function'
        assert self.distance(self.func(sol)) == pytest.approx(self.reported, rel=1e-9, abs=1e-12), \
            'the reported solution does not give the reported score'
        assert self.constraint(sol), 'the reported solution does not meet the constraints'

    def check_counts(self):
        if self.name in COUNTS_SKIPPED_SAMPLES:
            assert self.iter >= len(self.calls), f'iter={self.iter} after {len(self.calls)} real objective function calls'
        else:
            assert self.iter == len(self.calls), f'iter={self.iter} after {len(self.calls)} real objective function calls'
        if self.name not in ENDS_EARLY and self.opt.complete():
            boundary = int(self.opt.boundary) if hasattr(self.opt, 'boundary') else 0
            if boundary != 4:
                assert self.iter >= self.maxit or self.reported < 1e-12, f'the run ended at iter={self.iter}, before maxit={self.maxit}'
        assert self.iter <= self.maxit

    def check_bounds(self):
        low = (self.points < self.lb - 1e-12).any(axis=1)
        high = (self.points > self.ub + 1e-12).any(axis=1)
        assert not (low | high).any(), f'{int((low | high).sum())} of {len(self.points)} real evaluations were out of bounds'
        bad = [x for x, ok in self.calls if not self.constraint(x)]
        assert not bad, f'{len(bad)} of {len(self.calls)} real evaluations broke the constraint'

    def check_all(self):
        assert self.opt.complete()
        self.check_counts()
        self.check_bounds()
        self.check_result()
        return self


def identical(a, b):
    """Two runs evaluated the same locations and report the same result."""
    assert a.iter == b.iter
    assert np.array_equal(a.points, b.points), 'the two runs evaluated different locations'
    assert np.array_equal(a.solution, b.solution)
    assert a.reported == b.reported


# =====================================================================
# 1. every optimizer on its own (useSurrogateModel=False)
# =====================================================================
@pytest.mark.parametrize('seed', SEEDS)
@pytest.mark.parametrize('name', list(OPTIMIZERS))
def test_alone_run_ends_and_reports_the_best_evaluated_point(name, seed):
    r = Run(name, seed=seed).loop().check_all()
    assert r.parent.rounds == 0 and r.parent.predictions == 0, 'the surrogate model was used without being asked for'


@pytest.mark.parametrize('boundary', BOUNDARY_TYPES[1:])
@pytest.mark.parametrize('name', BASES)
def test_alone_boundary_types(name, boundary):
    Run(name, sphere(4.9, -4.9), settings={'BOUNDARY': boundary}).loop().check_all()


@pytest.mark.parametrize('name', list(OPTIMIZERS))
def test_alone_three_inputs_two_outputs(name):
    Run(name, two_outputs, (0.21, 0, 0.1), (1, 1, 0.5), (0, 0)).loop().check_all()


@pytest.mark.parametrize('name', list(OPTIMIZERS))
def test_alone_constraint(name):
    Run(name, constraint=lambda x: x[0] + x[1] < 1).loop().check_all()


@pytest.mark.parametrize('name', list(OPTIMIZERS))
def test_alone_failed_evaluations_count_and_are_never_scored(name):
    coin = np.random.default_rng(99)
    r = Run(name, fails=lambda n, x: coin.random() < 0.3).loop()
    assert any(not ok for x, ok in r.calls), 'the test did not produce failures'
    r.check_all()


@pytest.mark.parametrize('name', list(OPTIMIZERS))
def test_alone_same_seed_gives_the_same_run(name):
    identical(Run(name, seed=3).loop(), Run(name, seed=3).loop())


@pytest.mark.parametrize('name', list(OPTIMIZERS))
def test_alone_maxit_of_one(name):
    r = Run(name, maxit=1).loop()
    assert len(r.calls) == 1
    r.check_result()


# =====================================================================
# 2. every base optimizer with a surrogate model
# =====================================================================
def surrogate_run(name, model, may_end_early=False, **kwargs):
    r = Run(name, model=model, **kwargs).loop().check_all()
    if may_end_early and r.iter < r.maxit:
        return r        # the target was met before the first surrogate round
    assert r.parent.rounds > 0, 'the surrogate model was never fitted, so this test checked nothing'
    assert r.parent.predictions > 0, 'the inner optimizer never searched the surrogate model'
    return r


@pytest.mark.parametrize('model', list(MODELS))
@pytest.mark.parametrize('name', BASES)
def test_surrogate_result_is_a_real_evaluation(name, model):
    # the main check of this repo: a value predicted by the model must never be
    # reported as a result, and every model call must stay out of the iteration count
    surrogate_run(name, model)


@pytest.mark.parametrize('seed', SEEDS)
@pytest.mark.parametrize('name', BASES)
def test_surrogate_same_seed_gives_the_same_run(name, seed):
    identical(Run(name, model='gaussian_process', seed=seed).loop(), Run(name, model='gaussian_process', seed=seed).loop())


@pytest.mark.parametrize('boundary', BOUNDARY_TYPES[1:])
@pytest.mark.parametrize('name', BASES)
def test_surrogate_boundary_types(name, boundary):
    # with the invisible boundary a run can end before the first surrogate round
    r = Run(name, sphere(4.9, -4.9), model='gaussian_process', settings={'BOUNDARY': boundary}).loop().check_all()
    assert boundary == 4 or r.parent.rounds > 0


@pytest.mark.parametrize('name', BASES)
def test_surrogate_three_inputs_two_outputs(name):
    surrogate_run(name, 'gaussian_process', func=two_outputs, lb=(0.21, 0, 0.1), ub=(1, 1, 0.5), targets=(0, 0))


@pytest.mark.parametrize('name', BASES)
def test_surrogate_target_that_is_not_zero(name):
    # the target must be applied once: by the base optimizer, not again by the model search
    surrogate_run(name, 'gaussian_process', targets=(50,))


@pytest.mark.parametrize('threshold', [1, 2])
@pytest.mark.parametrize('name', BASES)
def test_surrogate_threshold_modes(name, threshold):
    # 1 = less than or equal to the target, 2 = greater than or equal.
    # the targets are hard to meet, so that the run lasts long enough to use the model
    target = 0.001 if threshold == 1 else 889
    surrogate_run(name, 'gaussian_process', may_end_early=True, targets=(target,), threshold=[threshold])


@pytest.mark.parametrize('name', BASES)
def test_surrogate_constraint(name):
    # proposals of the model must meet the constraints before they are evaluated
    surrogate_run(name, 'gaussian_process', constraint=lambda x: x[0] > 1 and x[1] < -1)


@pytest.mark.parametrize('name', BASES)
def test_surrogate_failed_evaluations(name):
    coin = np.random.default_rng(99)
    r = Run(name, model='gaussian_process', fails=lambda n, x: coin.random() < 0.25).loop()
    assert any(not ok for x, ok in r.calls), 'the test did not produce failures'
    r.check_all()
    assert r.parent.rounds > 0


@pytest.mark.parametrize('name', BASES)
def test_surrogate_every_evaluation_fails(name):
    r = Run(name, model='gaussian_process', fails=lambda n, x: True, maxit=60).loop()
    assert r.iter == len(r.calls)
    assert r.best_x is None
    assert r.reported > 1e6, f'no evaluation succeeded, but a best of {r.reported} is reported'


# =====================================================================
# 3. every optimizer as the inner optimizer that searches the model
# =====================================================================
@pytest.mark.parametrize('model', ['gaussian_process', 'polynomial_regression'])
@pytest.mark.parametrize('inner', list(OPTIMIZERS))
def test_inner_optimizer(inner, model):
    surrogate_run('pso_basic', model, inner=inner)


@pytest.mark.parametrize('inner', list(OPTIMIZERS))
def test_inner_optimizer_three_inputs_two_outputs(inner):
    surrogate_run('pso_basic', 'gaussian_process', inner=inner, func=two_outputs, lb=(0.21, 0, 0.1), ub=(1, 1, 0.5), targets=(0, 0))


# =====================================================================
def test_optimizers_do_not_change_numpy_error_settings():
    before = np.geterr()
    Run('pso_basic', model='gaussian_process', maxit=60).loop()
    assert np.geterr() == before, 'an optimizer changed np.seterr() for the whole program'
