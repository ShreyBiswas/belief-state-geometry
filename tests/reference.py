"""Beliefs by summing over every state path. Shares no code with the beliefs module."""

import functools
import itertools

import numpy as np


@functools.cache
def _paths(states, length):
    return np.array(list(itertools.product(range(states), repeat=length + 1)), dtype=np.int64)


def _weights(process, string, conditioned):
    """Every state path s_0..s_T and its probability jointly with the conditioned symbols."""
    emit_and_move = np.asarray(process.emit_and_move)
    paths = _paths(process.states, len(string))
    weights = np.asarray(process.start)[paths[:, 0]]
    for j, symbol in enumerate(string):
        step = emit_and_move[symbol] if conditioned[j] else emit_and_move.sum(axis=0)
        weights = weights * step[paths[:, j], paths[:, j + 1]]
    return paths, weights


def probability(process, string, conditioned):
    return float(_weights(process, string, conditioned)[1].sum())


def state_posterior(process, string, conditioned, row):
    paths, weights = _weights(process, string, conditioned)
    mass = np.bincount(paths[:, row], weights=weights, minlength=process.states)
    return mass / mass.sum()


def symbol_posterior(process, string, conditioned, position):
    mass = []
    for symbol in range(process.symbols):
        trial = np.array(string)
        trial[position] = symbol
        given = np.array(conditioned, dtype=bool)
        given[position] = True
        mass.append(probability(process, trial, given))
    return np.array(mass) / sum(mass)
