"""
Modular-arithmetic refactor of MH_test.py.

Checks the diagonal-sum identity (Lemma 19) for the modified Hamiltonian of
symplectic Euler, in 1D, by computing everything as polynomial dicts over F_p.

Representation:
    A "monomial" is a product of derivatives of f and g. Each factor is
    identified by a triple (func, a, b) where func in {0, 1} selects f or g
    and (a, b) records ∂_p^a ∂_q^b. A monomial is stored as a sorted tuple
    of ((func, a, b), exponent) pairs with positive exponents.

    An "expression" is a dict mapping monomial -> coefficient mod p. Zero
    coefficients are not stored.

    An "eta-series" is a dict mapping nonnegative int (the power of eta) to
    expression. This replaces carrying eta as a symbolic variable: the whole
    computation is graded by eta-order, and a Poisson bracket multiplies
    that order by eta, so it shifts the grading by one.
"""

import time
from functools import lru_cache

# Prime for modular arithmetic. 2^61 - 1 is a Mersenne prime and fits in 64 bits.
P_PRIME = 2**61 - 1


# ---------------------------------------------------------------------------
# Monomial operations
# ---------------------------------------------------------------------------

def mono_one():
    """The empty monomial representing the constant 1."""
    return ()


def mono_atom(func, a, b):
    """Monomial consisting of a single factor ∂_p^a ∂_q^b of f (func=0) or g (func=1)."""
    return (((func, a, b), 1),)


def mono_mul(m1, m2):
    """Merge two sorted factor lists, summing exponents of matching factors."""
    i, j = 0, 0
    out = []
    while i < len(m1) and j < len(m2):
        k1, e1 = m1[i]
        k2, e2 = m2[j]
        if k1 < k2:
            out.append((k1, e1))
            i += 1
        elif k2 < k1:
            out.append((k2, e2))
            j += 1
        else:
            out.append((k1, e1 + e2))
            i += 1
            j += 1
    if i < len(m1):
        out.extend(m1[i:])
    if j < len(m2):
        out.extend(m2[j:])
    return tuple(out)


# ---------------------------------------------------------------------------
# Expression operations (dict: monomial -> coefficient mod p)
# ---------------------------------------------------------------------------

def expr_zero():
    return {}


def expr_from_mono(mono, coeff=1):
    coeff = coeff % P_PRIME
    if coeff == 0:
        return {}
    return {mono: coeff}


def expr_add(e1, e2):
    """Sum two expressions. Non-mutating."""
    if not e1:
        return dict(e2)
    if not e2:
        return dict(e1)
    out = dict(e1)
    for mono, c in e2.items():
        new_c = (out.get(mono, 0) + c) % P_PRIME
        if new_c == 0:
            out.pop(mono, None)
        else:
            out[mono] = new_c
    return out


def expr_sub(e1, e2):
    out = dict(e1)
    for mono, c in e2.items():
        new_c = (out.get(mono, 0) - c) % P_PRIME
        if new_c == 0:
            out.pop(mono, None)
        else:
            out[mono] = new_c
    return out


def expr_scalar_mul(e, c):
    c = c % P_PRIME
    if c == 0:
        return {}
    if c == 1:
        return dict(e)
    return {mono: (coeff * c) % P_PRIME for mono, coeff in e.items()}


def expr_mul(e1, e2):
    """Multiply two expressions."""
    if not e1 or not e2:
        return {}
    out = {}
    for m1, c1 in e1.items():
        for m2, c2 in e2.items():
            m = mono_mul(m1, m2)
            c = (c1 * c2) % P_PRIME
            new_c = (out.get(m, 0) + c) % P_PRIME
            if new_c == 0:
                out.pop(m, None)
            else:
                out[m] = new_c
    return out


# ---------------------------------------------------------------------------
# Differentiation
# ---------------------------------------------------------------------------

def expr_diff(e, axis):
    """
    Differentiate an expression with respect to p (axis=0) or q (axis=1).

    For each monomial factor ∂_p^a ∂_q^b <func> raised to power e_i, the product
    rule gives e_i * (rest of monomial) * (that factor with exponent reduced by 1)
    * (new factor ∂_p^(a+1) ∂_q^b <func> or ∂_p^a ∂_q^(b+1) <func>).

    f is a function of p only and g is a function of q only, so:
      - differentiating f by q gives 0
      - differentiating g by p gives 0
    """
    out = {}
    for mono, coeff in e.items():
        # For each factor in the monomial, apply the product rule.
        for factor_idx in range(len(mono)):
            (func, a, b), exp = mono[factor_idx]

            # Enforce f(p), g(q): f's q-derivative is zero and g's p-derivative is zero.
            if func == 0 and axis == 1:
                continue  # ∂_q f = 0
            if func == 1 and axis == 0:
                continue  # ∂_p g = 0

            # Build the differentiated monomial:
            # reduce the factor's exponent by 1 (remove if exp == 1), then
            # multiply by the new derivative factor.
            new_mono_list = []
            for i, (k, e_i) in enumerate(mono):
                if i == factor_idx:
                    if e_i > 1:
                        new_mono_list.append((k, e_i - 1))
                else:
                    new_mono_list.append((k, e_i))
            # Create the new factor key
            if axis == 0:
                new_key = (func, a + 1, b)
            else:
                new_key = (func, a, b + 1)
            # Insert new_key into new_mono_list (keeping sorted order).
            # Find the right spot.
            inserted = False
            final_list = []
            for k, e_i in new_mono_list:
                if not inserted and new_key < k:
                    final_list.append((new_key, 1))
                    inserted = True
                if k == new_key and not inserted:
                    final_list.append((k, e_i + 1))
                    inserted = True
                else:
                    final_list.append((k, e_i))
            if not inserted:
                final_list.append((new_key, 1))
            new_mono = tuple(final_list)
            new_coeff = (coeff * exp) % P_PRIME
            if new_coeff:
                out[new_mono] = (out.get(new_mono, 0) + new_coeff) % P_PRIME
                if out[new_mono] == 0:
                    del out[new_mono]
    return out


# ---------------------------------------------------------------------------
# Poisson bracket
# ---------------------------------------------------------------------------
# {A, B} = (∂_q A)(∂_p B) - (∂_p A)(∂_q B)
#
# Since the original P_bracket included an extra factor of eta, we return
# an eta-series that represents eta * {A, B}.

def poisson_bracket(A, B):
    """Return {A, B} as a plain expression (no eta factor)."""
    term1 = expr_mul(expr_diff(A, 1), expr_diff(B, 0))  # (∂_q A)(∂_p B)
    term2 = expr_mul(expr_diff(A, 0), expr_diff(B, 1))  # (∂_p A)(∂_q B)
    return expr_sub(term1, term2)


# ---------------------------------------------------------------------------
# Eta-series: dict mapping eta-order -> expression
# ---------------------------------------------------------------------------
# We carry eta implicitly as a grading. A Poisson bracket in the original code
# always came with a factor of eta, so when we bracket two eta-series we shift
# the resulting grading by +1.

def series_zero():
    return {}


def series_from_expr(e, order=0):
    if not e:
        return {}
    return {order: dict(e)}


def series_add(s1, s2):
    out = {}
    for order, e in s1.items():
        out[order] = dict(e)
    for order, e in s2.items():
        if order in out:
            merged = expr_add(out[order], e)
            if merged:
                out[order] = merged
            else:
                del out[order]
        else:
            out[order] = dict(e)
    return out


def series_scalar_mul(s, c):
    c = c % P_PRIME
    if c == 0:
        return {}
    out = {}
    for order, e in s.items():
        new_e = expr_scalar_mul(e, c)
        if new_e:
            out[order] = new_e
    return out


def series_mul(s1, s2):
    """Multiply two eta-series (ordinary polynomial-in-eta multiplication)."""
    out = {}
    for o1, e1 in s1.items():
        for o2, e2 in s2.items():
            o = o1 + o2
            prod = expr_mul(e1, e2)
            if prod:
                if o in out:
                    merged = expr_add(out[o], prod)
                    if merged:
                        out[o] = merged
                    else:
                        del out[o]
                else:
                    out[o] = prod
    return out


def series_poisson(s1, s2):
    """
    Return eta * {s1, s2}: for each pair of orders, take the bracket of the
    underlying expressions and place the result at order (o1 + o2 + 1).
    This implements the eta-scaled Poisson bracket from the original code.
    """
    out = {}
    for o1, e1 in s1.items():
        for o2, e2 in s2.items():
            o = o1 + o2 + 1
            br = poisson_bracket(e1, e2)
            if br:
                if o in out:
                    merged = expr_add(out[o], br)
                    if merged:
                        out[o] = merged
                    else:
                        del out[o]
                else:
                    out[o] = br
    return out


# ---------------------------------------------------------------------------
# Rationals over F_p
# ---------------------------------------------------------------------------

def rational_mod_p(num, den):
    num = num % P_PRIME
    inv = pow(den % P_PRIME, -1, P_PRIME)
    return (num * inv) % P_PRIME


# @lru_cache(maxsize=None)
def bernoulli_mod_p(n):
    """Return B_n mod p, computed via the recursive formula from scratch.

    Uses the identity sum_{k=0}^{n} C(n+1, k) * B_k = 0 for n >= 1 with B_0 = 1.
    So B_n = -1/(n+1) * sum_{k=0}^{n-1} C(n+1, k) * B_k.
    """
    if n == 0:
        return 1
    if n == 1:
        # Convention: B_1 = -1/2 (doesn't matter here since we only use even indices)
        return rational_mod_p(-1, 2)
    if n % 2 == 1:
        return 0
    # Recursion
    from math import comb
    total = 0
    for k in range(n):
        total = (total + comb(n + 1, k) * bernoulli_mod_p(k)) % P_PRIME
    result = (-total) % P_PRIME
    result = (result * pow(n + 1, -1, P_PRIME)) % P_PRIME
    return result


# @lru_cache(maxsize=None)
def factorial_mod_p(n):
    result = 1
    for i in range(2, n + 1):
        result = (result * i) % P_PRIME
    return result


# ---------------------------------------------------------------------------
# Modified Hamiltonian terms H_m
# ---------------------------------------------------------------------------
# H_m(m) is the order-(m-1) term of the modified Hamiltonian as an eta-series.
# H_m(1) = F + G (at eta-order 0).

from sympy.utilities.iterables import multiset_permutations, ordered_partitions


F_atom = expr_from_mono(mono_atom(0, 0, 0))  # f
G_atom = expr_from_mono(mono_atom(1, 0, 0))  # g
FG_series = {0: expr_add(F_atom, G_atom)}
GminusF_series = {0: expr_sub(G_atom, F_atom)}


# @lru_cache(maxsize=None)
def H_m(m):
    """Return the modified Hamiltonian eta-series for order (m - 1) in eta."""
    if m == 1:
        return {0: expr_add(F_atom, G_atom)}

    # First term: (1/2) * {H_m(m-1), G - F} * eta
    # (The bracket operation already multiplies by eta via series_poisson.)
    func = series_scalar_mul(
        series_poisson(H_m(m - 1), GminusF_series),
        rational_mod_p(1, 2),
    )

    for ell in range(1, (m - 1) // 2 + 1):
        adZ2p = series_zero()
        for part in ordered_partitions(m - 1, 2 * ell):
            for perm in multiset_permutations(part):
                bracket = FG_series  # start with F + G
                for i in perm:
                    bracket = series_poisson(bracket, H_m(i))
                adZ2p = series_add(adZ2p, bracket)
        b = bernoulli_mod_p(2 * ell)
        finv = pow(factorial_mod_p(2 * ell), -1, P_PRIME)
        scalar = (b * finv) % P_PRIME
        func = series_add(func, series_scalar_mul(adZ2p, scalar))

    # Divide by m
    minv = pow(m, -1, P_PRIME)
    return series_scalar_mul(func, minv)


# ---------------------------------------------------------------------------
# H_k: strip the eta^k prefactor so we get a grading-normalized series
# ---------------------------------------------------------------------------
# The original H_k(k, ...) = H_m(k+1, ...) / eta^k. In our eta-series
# representation, H_m(k+1) has all its grading shifted by k. Dividing by eta^k
# subtracts k from every eta-order.

# @lru_cache(maxsize=None)
def H_k(k):
    raw = H_m(k + 1)
    out = {}
    for order, e in raw.items():
        new_order = order - k
        if new_order < 0:
            # Should not happen if H_m(k+1) has minimum order k, which is the
            # case for BCH by construction. But check anyway.
            raise ValueError(f"Negative order after dividing by eta^{k}: got {new_order}")
        out[new_order] = dict(e)
    return out


# ---------------------------------------------------------------------------
# op_exp and nested_op
# ---------------------------------------------------------------------------
# op_exp(n): truncated exponential sum_{i=0}^{n} (1/i!) * ad_G^i(F) * eta^i
# where ad_G(X) = {X, G}.
#
# In the original code, F and G there are f(p) and g(q) literals, not the
# arguments of H_m. In this modular version, the "F" and "G" inside op_exp
# are the atoms expressions f (which depends only on p) and g (which depends
# only on q). This matches the semantics of the original op_exp, which used
# the symbols f, g.

# @lru_cache(maxsize=None)
def op_exp(n):
    """Return sum_{i=0}^{n} (1/i!) * eta^i * ad_G^i(F) as an eta-series."""
    inner = {0: dict(F_atom)}  # start with F at eta-order 0
    bracket = {0: dict(F_atom)}
    for i in range(1, n + 1):
        # bracket = eta * {bracket, G_atom_series}
        G_series = {0: dict(G_atom)}
        bracket = series_poisson(bracket, G_series)
        # Add (1/i!) * bracket to inner
        inv_fact = pow(factorial_mod_p(i), -1, P_PRIME)
        inner = series_add(inner, series_scalar_mul(bracket, inv_fact))
    return inner


def nested_op(n, func_series):
    """
    Compute the analog of nested_op(eta, n, f, g, func) but as an eta-series.

    Original formula:
        sum_{i+j<=n} (-eta * ∂_q g)^i * (eta * ∂_p op_exp(n))^j *
                     ∂_p^i ∂_q^j func / (i! j!)
    """
    op_exp_deriv_p = apply_expr_diff_to_series(op_exp(n), 0)  # ∂_p op_exp(n)
    G_deriv_q = {0: expr_diff(G_atom, 1)}  # ∂_q g as a series at order 0

    out = series_zero()

    for i in range(n + 1):
        for j in range(n - i + 1):
            # (-eta * ∂_q g)^i: this is (-1)^i * eta^i * (∂_q g)^i
            # Since ∂_q g is at eta-order 0, multiplying by eta i times shifts by i.
            sign = (-1) ** i % P_PRIME
            term_i = series_pow(G_deriv_q, i)  # (∂_q g)^i at eta-order 0
            term_i = series_shift(term_i, i)  # multiply by eta^i
            term_i = series_scalar_mul(term_i, sign)

            # (eta * ∂_p op_exp(n))^j
            term_j = series_pow(op_exp_deriv_p, j)
            term_j = series_shift(term_j, j)  # multiply by eta^j

            # ∂_p^i ∂_q^j func
            func_deriv = apply_nested_deriv_to_series(func_series, i, j)

            # Divide by i! j!
            inv_fact = pow(
                (factorial_mod_p(i) * factorial_mod_p(j)) % P_PRIME,
                -1,
                P_PRIME,
            )

            term = series_mul(term_i, term_j)
            term = series_mul(term, func_deriv)
            term = series_scalar_mul(term, inv_fact)
            out = series_add(out, term)

    return out


def apply_expr_diff_to_series(s, axis):
    """Differentiate every expression in a series. Does not change eta-ordering."""
    out = {}
    for order, e in s.items():
        de = expr_diff(e, axis)
        if de:
            out[order] = de
    return out


def apply_nested_deriv_to_series(s, i, j):
    """Apply ∂_p^i ∂_q^j to every expression in a series."""
    out = s
    for _ in range(i):
        out = apply_expr_diff_to_series(out, 0)
    for _ in range(j):
        out = apply_expr_diff_to_series(out, 1)
    return out


def series_shift(s, k):
    """Multiply a series by eta^k (shift all grades up by k)."""
    if k == 0:
        return dict(s)
    return {order + k: dict(e) for order, e in s.items()}


def series_pow(s, k):
    """Raise a series to the k-th power."""
    if k == 0:
        return {0: {mono_one(): 1}}
    out = s
    for _ in range(k - 1):
        out = series_mul(out, s)
    return out


# ---------------------------------------------------------------------------
# C_{k,n}: coefficient of eta^n in nested_op(n) applied to H_k(k)
# ---------------------------------------------------------------------------

def C_kn(k, n):
    result = nested_op(n, H_k(k))
    return result.get(n, {})


# ---------------------------------------------------------------------------
# Main verification loop
# ---------------------------------------------------------------------------

def run_verification(N):
    prev = time.time()
    for i in range(1, N + 1):
        total = expr_zero()
        for k in range(i):
            c = C_kn(k, i - k)
            total = expr_add(total, c)
        now = time.time()
        elapsed = now - prev
        prev = now
        if total:
            print(f"Diagonal {i}: NONZERO, time {elapsed:.3f}s")
            print(f"  {len(total)} monomials in residual")
            # Print a few
            for idx, (m, c) in enumerate(list(total.items())[:5]):
                print(f"    {m}: {c}")
        else:
            print(f"Diagonal {i}: 0, time {elapsed:.3f}s")


if __name__ == "__main__":
    run_verification(13)