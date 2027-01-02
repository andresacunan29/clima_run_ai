"""Two small sequence models that read the runner's past runs one by one.

`gru` reads them in order. `attention` lets the planned run look up the most useful
past runs, the core idea of a Transformer. Both start from the same personal line
as the tree models, so the comparison is about how history is used.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax

LENGTH, WIDTH = 100, 32


def sequences(runs, table, target):
    """Plan inputs, and past runs as pace, duration, heart rate against the personal line, and age."""
    past = np.zeros((len(table), LENGTH, 4), np.float32)
    mask = np.zeros((len(table), LENGTH), np.float32)
    names = table["runner"].to_numpy()
    for name, own in runs[runs["runner"].isin(names)].groupby("runner"):
        own = own.sort_values("start")
        position = {index: i for i, index in enumerate(own.index)}
        day = (own["start"] - own["start"].iloc[0]).dt.total_seconds().to_numpy() / 86400
        end = day + own["minutes"].to_numpy() / 1440
        pace, length, heart = (own[c].to_numpy() for c in ("pace", "log_minutes", target))
        places = np.flatnonzero(names == name)
        block = table.iloc[places]
        for row, index, size, line in zip(places, block.index, block["n_history"], block["bayes_hr"]):
            i = position[index]
            use = np.arange(i - int(size), i)
            use = use[end[use] <= day[i]]
            if len(use):
                past[row, -len(use):] = np.column_stack([
                    pace[use] - pace[i], (length[use] - length[i]) * 2, (heart[use] - line) / 10,
                    np.log1p(day[i] - end[use]) / 3])
                mask[row, -len(use):] = 1
    plan = np.column_stack([
        (table["pace"] - 8.7) / 1.5, (table["log_minutes"] - np.log(60)) * 2, table["summer"],
        table["local_hour_sin"], table["local_hour_cos"], np.log1p(table["n_history"]) / 4.6]).astype(np.float32)
    return plan, past, mask


def _dense(key, inputs, outputs):
    return {"w": jax.random.normal(key, (inputs, outputs)) / np.sqrt(inputs), "b": jnp.zeros(outputs)}


def _apply(layer, x):
    return x @ layer["w"] + layer["b"]


def _init(key, kind):
    keys = jax.random.split(key, 8)
    weights = {"plan": _dense(keys[0], 6, WIDTH), "past": _dense(keys[1], 4, WIDTH),
               "mix": _dense(keys[2], 2 * WIDTH, WIDTH), "out": _dense(keys[3], WIDTH, 1)}
    if kind == "gru":
        weights |= {"gate": _dense(keys[4], 2 * WIDTH, 2 * WIDTH), "new": _dense(keys[5], 2 * WIDTH, WIDTH)}
    else:
        weights |= {"key": _dense(keys[4], WIDTH, WIDTH), "query": _dense(keys[5], WIDTH, WIDTH),
                    "value": _dense(keys[6], WIDTH, WIDTH)}
    return weights


def _forward(kind, weights, plan, past, mask):
    start = jax.nn.gelu(_apply(weights["plan"], plan))
    steps = jax.nn.gelu(_apply(weights["past"], past))
    if kind == "gru":
        def step(state, item):
            x, on = item
            both = jnp.concatenate([state, x], axis=-1)
            update, reset = jnp.split(jax.nn.sigmoid(_apply(weights["gate"], both)), 2, axis=-1)
            new = jnp.tanh(_apply(weights["new"], jnp.concatenate([reset * state, x], axis=-1)))
            return state + on[:, None] * update * (new - state), None
        summary, _ = jax.lax.scan(step, jnp.zeros_like(start), (steps.swapaxes(0, 1), mask.T))
    else:
        heads = 4
        split = lambda x: x.reshape(*x.shape[:-1], heads, WIDTH // heads)  # noqa: E731
        score = jnp.einsum("bhd,bthd->bht", split(_apply(weights["query"], start)), split(_apply(weights["key"], steps)))
        score = jnp.where(mask[:, None] > 0, score / np.sqrt(WIDTH // heads), -1e9)
        share = jax.nn.softmax(score, axis=-1) * (mask.sum(1) > 0)[:, None, None]
        summary = jnp.einsum("bht,bthd->bhd", share, split(_apply(weights["value"], steps))).reshape(-1, WIDTH)
    joined = jax.nn.gelu(_apply(weights["mix"], jnp.concatenate([start, summary], axis=-1)))
    return 10 * _apply(weights["out"], joined)[:, 0]


class SequenceModel:
    def __init__(self, kind, target, epochs=8, batch=512, seed=0):
        self.kind, self.target, self.epochs, self.batch, self.seed = kind, target, epochs, batch, seed

    def fit(self, runs, table):
        data = (*sequences(runs, table, self.target),
                (table[self.target] - table["bayes_hr"]).to_numpy(np.float32))
        rng = np.random.default_rng(self.seed)
        weights = _init(jax.random.PRNGKey(self.seed), self.kind)
        total = self.epochs * (len(table) // self.batch)
        optimizer = optax.chain(optax.clip_by_global_norm(1.0),
                                optax.adamw(optax.cosine_decay_schedule(3e-3, total), weight_decay=1e-3))
        state = optimizer.init(weights)

        def loss(weights, plan, past, mask, gap):
            return optax.huber_loss(_forward(self.kind, weights, plan, past, mask), gap, delta=8.0).mean()

        @jax.jit
        def update(weights, state, *batch):
            change, state = optimizer.update(jax.grad(loss)(weights, *batch), state, weights)
            return optax.apply_updates(weights, change), state

        for _ in range(self.epochs):
            order = rng.permutation(len(table))
            for i in range(0, len(order) - self.batch + 1, self.batch):
                weights, state = update(weights, state, *(part[order[i:i + self.batch]] for part in data))
        self.weights = weights
        self.forward = jax.jit(partial(_forward, self.kind))
        return self

    def predict(self, runs, table):
        parts = sequences(runs, table, self.target)
        gaps = [self.forward(self.weights, *(part[i:i + 2048] for part in parts)) for i in range(0, len(table), 2048)]
        return table["bayes_hr"].to_numpy() + np.concatenate(gaps)
