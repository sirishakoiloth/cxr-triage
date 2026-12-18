"""Worklist simulation: does sorting by model score get pneumonia cases read sooner?

The test split is about 62% pneumonia, far above what a real emergency reading
queue looks like, and at that prevalence any ordering looks fine. So each trial
draws a worklist at a more realistic prevalence, then compares where the positive
cases land when the queue is read in arrival order vs. sorted by model score.
"""

import numpy as np


def simulate(y: np.ndarray, p: np.ndarray, prevalence: float = 0.15, queue_size: int = 100,
             trials: int = 500, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    n_pos = max(1, round(queue_size * prevalence))
    n_neg = queue_size - n_pos
    if len(neg) < n_neg or len(pos) < n_pos:
        n_neg = min(n_neg, len(neg))
        n_pos = min(n_pos, len(pos))

    fifo_wait, model_wait, fifo_first_quarter, model_first_quarter = [], [], [], []
    for _ in range(trials):
        idx = np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)])
        rng.shuffle(idx)  # arrival order
        is_pos = y[idx] == 1
        q = len(idx)
        fifo_rank = np.arange(q)[is_pos]
        model_rank = np.argsort(np.argsort(-p[idx]))[is_pos]
        fifo_wait.append(fifo_rank.mean() / q)
        model_wait.append(model_rank.mean() / q)
        fifo_first_quarter.append((fifo_rank < q / 4).mean())
        model_first_quarter.append((model_rank < q / 4).mean())

    return {
        "prevalence": n_pos / (n_pos + n_neg), "queue_size": int(n_pos + n_neg), "trials": trials,
        # Mean position of pneumonia cases in the queue, as a fraction of queue length (0 = read first).
        "fifo_mean_position": float(np.mean(fifo_wait)),
        "model_mean_position": float(np.mean(model_wait)),
        # Share of pneumonia cases read in the first quarter of the queue.
        "fifo_read_in_first_quarter": float(np.mean(fifo_first_quarter)),
        "model_read_in_first_quarter": float(np.mean(model_first_quarter)),
    }
