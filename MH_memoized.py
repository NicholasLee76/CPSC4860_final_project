# script which generates terms of modified Hamiltonian at a certain order
# checks the conjecture up to arbitrarily high order
# assumes 1D, unfortunately

import time
import cProfile
import pstats
from functools import lru_cache

from sympy import (
    symbols, Function, diff, expand, simplify, factorial,
    init_printing,
)
from sympy.abc import p, q
import numpy as np
from sympy.utilities.iterables import multiset_permutations, ordered_partitions
from sympy.functions.combinatorial.numbers import bernoulli

init_printing(use_unicode=True)

f, g = symbols('f g', cls=Function)
eta = symbols('eta', positive=True)


# define Poisson bracket (appropriately scaled by eta)
def P_bracket(eta, first, second):
    return eta * (diff(first, q) * diff(second, p) - diff(first, p) * diff(second, q))


# return the modified Hamiltonian term at order (m - 1) using memoized recursive formula.
# We use `expand` inside the recursion to merge redundant terms -- without any
# canonicalization at all, unsimplified sympy Add nodes accumulate duplicate terms
# and expression sizes blow up super-exponentially (observed: m=8 at 2.5M chars
# with no canonicalization vs 2.7k chars with `cancel`, vs ~10k with `expand`).
# `expand` is the sweet spot: merges like terms via distribution without the
# gcd_terms / walk cost of `cancel` or `simplify`.
@lru_cache(maxsize=None)
def H_m(m, eta, F, G):
    if m == 1:
        return F + G
    func = P_bracket(eta, H_m(m - 1, eta, F, G), G - F) / 2
    for ell in range(1, (m - 1) // 2 + 1):
        adZ2p = 0
        for part in ordered_partitions(m - 1, 2 * ell):
            for perm in multiset_permutations(part):
                bracket = F + G
                for i in perm:
                    bracket = P_bracket(eta, bracket, H_m(i, eta, F, G))
                adZ2p += bracket
        func += bernoulli(2 * ell) * adZ2p / factorial(2 * ell)
    return expand(func / m)


# return the modified Hamiltonian term at order k without the eta ** k.
# Memoized so that the diagonal-sum loop reuses the same H_k value across
# multiple C_kn calls instead of rebuilding it each time.
@lru_cache(maxsize=None)
def H_k(k, eta, F, G):
    return expand(H_m(k + 1, eta, F, G) / eta ** k)


# returns operator exponential of Poisson bracket
# n is how far to take the exponential expansion inside
# func is arbitrary function
@lru_cache(maxsize=None)
def op_exp(eta, n, F, G):
    inner_operator = F
    for i in (np.arange(n) + 1):
        bracket = F
        for _ in np.arange(i):
            bracket = P_bracket(eta, bracket, G)
        inner_operator += bracket / factorial(i)
    return inner_operator


def inner_operation(eta, n, F, G, func):
    return eta * (
        -diff(G, q) * diff(func, p)
        + diff(op_exp(eta, n + 1, F, G), p) * diff(func, q)
    )


# function which is then to be evaluated on H_k to generate C_kn
def nested_op(eta, n, F, G, func):
    series = 0
    outer_i = -eta * diff(G, q)
    outer_j = eta * diff(op_exp(eta, n, F, G), p)
    for i in np.arange(n + 1):
        for j in np.arange(n - i + 1):
            series += (
                outer_i ** int(i)
                * outer_j ** int(j)
                * diff(diff(func, p, int(i)), q, int(j))
                / (factorial(int(i)) * factorial(int(j)))
            )
    return series


# compute C_{kn} coefficient (see equation 14).
#
# Mathematically this is (1/n!) * d^n/d(eta)^n [nested_op(...)] | eta=0,
# which is the same as the coefficient of eta^n in the Taylor expansion
# of nested_op in eta. We compute it via .coeff(eta, n) rather than
# repeated differentiation, which avoids the product-rule cascade that
# was dominating the runtime in the baseline version.
def C_kn(eta, k, n, F, G):
    expr = nested_op(eta, int(n), F, G, H_k(k, eta, f(p), g(q)))
    return expr.expand().coeff(eta, int(n))


def run_verification(N, profile_order=None):
    """
    Verify that diagonal sums vanish for orders 1..N.
    If `profile_order` is set, run cProfile around that diagonal and dump stats.
    """
    end_time = time.time()
    for i in (np.arange(N) + 1):
        start_time = end_time
        print(f"Diagonal {i}:")

        do_profile = (profile_order is not None and int(i) == int(profile_order))
        if do_profile:
            profiler = cProfile.Profile()
            profiler.enable()

        total = 0
        for k in np.arange(i):
            res = C_kn(eta, int(k), int(i - k), f(p), g(q))
            total += res
        total = simplify(total)

        if do_profile:
            profiler.disable()
            print(f"\n--- cProfile stats for diagonal {i} (top 25 by cumulative time) ---")
            stats = pstats.Stats(profiler).sort_stats("cumulative")
            stats.print_stats(25)
            print("--- end profile ---\n")

        end_time = time.time()
        time_diff = end_time - start_time
        print(f"sum: {total}, time taken: {time_diff:.2f}s")

        # Expression-size diagnostic.
        try:
            cached_sizes = []
            for mm in range(1, int(i) + 2):
                val = H_m(mm, eta, f(p), g(q))
                cached_sizes.append((mm, len(str(val))))
            print(f"H_m cached expression sizes (m, len(str)): {cached_sizes}")
        except Exception as e:
            print(f"(size diagnostic skipped: {e})")

        print(f"H_m.cache_info(): {H_m.cache_info()}")
        print(f"H_k.cache_info(): {H_k.cache_info()}")
        print(f"op_exp.cache_info(): {op_exp.cache_info()}")
        print()


if __name__ == "__main__":
    N = 10  # check Nth order in eta
    # Set profile_order=<i> to get a cProfile dump of that diagonal.
    # Set to None to skip profiling.
    run_verification(N, profile_order=10)