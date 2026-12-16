"""One-sided GP features for the exploratory follow-up, using TensorFlow and SciPy.

This implements the two likelihoods used in the archived 2021 experiment.
Only the returns through the signal date enter an optimization.
"""

import os
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from multiprocessing import get_context

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


@cache
def _objective(n, change):
    import tensorflow as tf

    vector = tf.TensorSpec([7 if change else 3], tf.float64)
    column = tf.TensorSpec([n, 1], tf.float64)

    @tf.function(input_signature=[vector, column, column])
    def loss(z, x, y):
        with tf.GradientTape() as tape:
            tape.watch(z)
            p = tf.nn.softplus(z)
            squared = (
                tf.square(x) + tf.transpose(tf.square(x)) - 2 * tf.matmul(x, x, transpose_b=True)
            )
            squared = tf.maximum(squared, tf.constant(1e-36, tf.float64))

            def matern32(i):
                d = tf.sqrt(squared) * np.sqrt(3.0) / p[i]
                return p[i + 1] * (1.0 + d) * tf.exp(-d)

            if change:
                location = x[0, 0] + float(n - 1) * tf.sigmoid(z[0])
                h = tf.sigmoid(p[1] * (x - location))
                kernel = matern32(2) * ((1.0 - h) * tf.transpose(1.0 - h))
                kernel += matern32(4) * (h * tf.transpose(h))
            else:
                kernel = matern32(0)
            diag = tf.linalg.diag_part(kernel) + p[-1] + 1e-6
            chol = tf.linalg.cholesky(tf.linalg.set_diag(kernel, diag))
            v = tf.linalg.triangular_solve(chol, y)
            value = (
                tf.reduce_sum(tf.math.log(tf.linalg.diag_part(chol)))
                + 0.5 * tf.reduce_sum(tf.square(v))
                + 0.5 * n * np.log(2 * np.pi)
            )
        return value, tape.gradient(value, z)

    return loss


def fit_window(job):
    """Fit the stationary model, then initialize the two regimes from its kernel."""
    import tensorflow as tf
    from sklearn.preprocessing import StandardScaler

    returns, pos, iterations = job
    n = len(returns)
    x = tf.constant(np.arange(pos - n + 1, pos + 1, dtype=np.float64)[:, None])
    y = tf.constant(StandardScaler().fit_transform(returns.reshape(-1, 1)))

    def optimize(change, start):
        objective = _objective(n, change)

        def value_and_gradient(params):
            value, gradient = objective(params, x, y)
            return value.numpy(), gradient.numpy()

        result = minimize(
            value_and_gradient, start, jac=True, method="L-BFGS-B", options={"maxiter": iterations}
        )
        if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
            raise ValueError(f"Non-finite GP fit at position {pos}.")
        return result

    unit = np.log(np.expm1(1.0))
    noise = np.log(np.expm1(1.0 - 1e-6))
    base = optimize(False, [unit, unit, noise])
    change = optimize(True, [0.0, unit, *base.x[:2], *base.x[:2], noise])
    # The original experiment retained finite estimates at the iteration limit.
    return expit(base.fun - change.fun), 1.0 - expit(change.x[0]), base.status, change.status


def evaluate(jobs, workers):
    """Keep TF out of the quick rebuild and isolate CPU fits from model inference."""
    if workers < 1:
        raise ValueError("At least one GP worker is required.")
    for key in (
        "TF_NUM_INTRAOP_THREADS",
        "TF_NUM_INTEROP_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        results = []
        for result in pool.map(fit_window, jobs, chunksize=4):
            results.append(result)
            if len(results) % 100 == 0 or len(results) == len(jobs):
                print(f"GP windows processed: {len(results)}/{len(jobs)}", flush=True)
        return results
