"""Small genetic-programming symbolic regression (no Julia, no gplearn).

Evolves formulas f(features) whose sign predicts the label. Fitness is the
rank correlation of f with the label on the TRAINING rows, minus a
parsimony penalty per node, so short formulas win ties. Each run is
deterministic for a given seed. The best formula is reported as text so a
human can read and re-implement it; out-of-sample checks happen in the
caller with the training rows excluded.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

BIN = {"add": np.add, "sub": np.subtract, "mul": np.multiply,
       "div": lambda a, b: np.divide(a, np.where(np.abs(b) < 1e-9, 1e-9, b)),
       "max": np.maximum, "min": np.minimum}
UN = {"neg": np.negative, "abs": np.abs, "tanh": np.tanh, "sign": np.sign}


@dataclass
class Node:
    op: str
    kids: tuple = ()
    var: int = -1
    const: float = 0.0

    def size(self) -> int:
        return 1 + sum(k.size() for k in self.kids)

    def eval(self, X: np.ndarray) -> np.ndarray:
        if self.op == "var":
            return X[:, self.var]
        if self.op == "const":
            return np.full(len(X), self.const)
        a = [k.eval(X) for k in self.kids]
        with np.errstate(all="ignore"):
            r = BIN[self.op](*a) if self.op in BIN else UN[self.op](a[0])
        return np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)

    def text(self, names: list[str]) -> str:
        if self.op == "var":
            return names[self.var]
        if self.op == "const":
            return f"{self.const:.3g}"
        if self.op in BIN:
            return f"{self.op}({self.kids[0].text(names)}, {self.kids[1].text(names)})"
        return f"{self.op}({self.kids[0].text(names)})"


def _rand_tree(rng, n_vars: int, depth: int) -> Node:
    if depth <= 0 or rng.random() < 0.3:
        if rng.random() < 0.8:
            return Node("var", var=int(rng.integers(n_vars)))
        return Node("const", const=float(rng.normal(0, 1)))
    if rng.random() < 0.7:
        op = str(rng.choice(list(BIN)))
        return Node(op, (_rand_tree(rng, n_vars, depth - 1), _rand_tree(rng, n_vars, depth - 1)))
    op = str(rng.choice(list(UN)))
    return Node(op, (_rand_tree(rng, n_vars, depth - 1),))


def _nodes(t: Node, path=()):
    yield path, t
    for i, k in enumerate(t.kids):
        yield from _nodes(k, path + (i,))


def _replace(t: Node, path, new: Node) -> Node:
    if not path:
        return new
    kids = list(t.kids)
    kids[path[0]] = _replace(kids[path[0]], path[1:], new)
    return Node(t.op, tuple(kids), t.var, t.const)


def fitness(t: Node, X, y, parsimony: float) -> float:
    f = t.eval(X)
    if np.std(f) < 1e-12:
        return -1.0
    rho = spearmanr(f, y).statistic
    return (0.0 if np.isnan(rho) else float(rho)) - parsimony * t.size()


def evolve(X: np.ndarray, y: np.ndarray, names: list[str], pop: int = 300, gens: int = 30, depth: int = 4,
           parsimony: float = 0.002, seed: int = 0, max_size: int = 25) -> dict:
    rng = np.random.default_rng(seed)
    P = [_rand_tree(rng, X.shape[1], depth) for _ in range(pop)]
    fit = np.array([fitness(t, X, y, parsimony) for t in P])
    history = []
    for g in range(gens):
        new = [P[int(np.argmax(fit))]]  # elitism
        while len(new) < pop:
            i, j = rng.integers(pop, size=2)
            a = P[i] if fit[i] > fit[j] else P[j]
            r = rng.random()
            if r < 0.6:
                k, l = rng.integers(pop, size=2)
                b = P[k] if fit[k] > fit[l] else P[l]
                pa = list(_nodes(a)); pb = list(_nodes(b))
                child = _replace(a, pa[rng.integers(len(pa))][0], pb[rng.integers(len(pb))][1])
            elif r < 0.9:
                pa = list(_nodes(a))
                child = _replace(a, pa[rng.integers(len(pa))][0], _rand_tree(rng, X.shape[1], 2))
            else:
                child = a
            new.append(child if child.size() <= max_size else a)
        P = new
        fit = np.array([fitness(t, X, y, parsimony) for t in P])
        history.append(float(fit.max()))
    best = P[int(np.argmax(fit))]
    return {"tree": best, "formula": best.text(names), "fitness": float(fit.max()), "size": best.size(), "history": history}
