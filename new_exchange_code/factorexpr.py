#  This file is part of vlx-twoe-ints.
#
#  SPDX-License-Identifier: BSD-3-Clause
#
#  Copyright 2024-2025 Xin Li
#
#  Redistribution and use in source and binary forms, with or without modification,
#  are permitted provided that the following conditions are met:
#
#  1. Redistributions of source code must retain the above copyright notice, this
#     list of conditions and the following disclaimer.
#  2. Redistributions in binary form must reproduce the above copyright notice,
#     this list of conditions and the following disclaimer in the documentation
#     and/or other materials provided with the distribution.
#  3. Neither the name of the copyright holder nor the names of its contributors
#     may be used to endorse or promote products derived from this software without
#     specific prior written permission.
#
#  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
#  ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
#  WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
#  DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
#  FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
#  DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
#  SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
#  HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
#  LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
#  OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

from itertools import combinations
from collections import Counter
import sympy as sp

from sympy import count_ops, factor_list
from sympy import Mul


def factor_expr(expr):
    """
    Find optimal factoring.
    """

    expr_3 = factor_expr_3(expr)
    expr_2 = factor_expr_2(expr)
    expr_1 = factor_expr_1(expr)

    count_op_3 = count_ops(expr_3)
    count_op_2 = count_ops(expr_2)
    count_op_1 = count_ops(expr_1)
    count_op_0 = count_ops(expr)

    count_op_min = min(count_op_0, count_op_1, count_op_2, count_op_3)

    if count_op_2 <= count_op_min:
        return expr_2
    elif count_op_3 <= count_op_min:
        return expr_3
    elif count_op_1 <= count_op_min:
        return expr_1
    else:
        return expr


def factor_expr_1(expr):
    """
    Factors an expression, using factor_list.
    """

    coeff, factors = factor_list(expr)
    factored_full = coeff * Mul(*[f**e for f, e in factors])

    return factored_full


def factor_expr_2(expr):
    """
    Factors an expression, using repeated regrouping and CSE.
    """

    expr = sp.expand(expr)

    counter = get_subexpressions_counter(expr)

    # candidate subexpressions
    candidates = [p for p, c in counter.items() if c > 1]

    # sort candidate subexpression by size and occurrence
    candidates.sort(key=lambda x: (-len(sp.Mul.make_args(x)), -counter[x]))

    # repeated regrouping
    for c in candidates:
        regrouped = sp.collect(expr, c, evaluate=False)
        expr = sum(sp.Mul(k, v) if k != 1 else v for k, v in regrouped.items())

    # apply CSE
    replacements, reduced_expr = sp.cse(expr)
    result = reduced_expr[0]
    for symbol, subexpr in reversed(replacements):
        result = result.subs(symbol, subexpr)

    return result


def factor_expr_3(expr, max_iter=99):
    """
    Factors an expression, using expr.replace(...).
    """

    expr = sp.expand(expr)

    for iter_idx in range(max_iter):
        old = expr

        # top level factoring
        expr = factor_once(expr)

        # traverse expression tree and factor
        # https://docs.sympy.org/latest/modules/core.html#sympy.core.basic.Basic.replace
        expr = expr.replace(lambda x: isinstance(x, sp.Add),
                            lambda x: factor_once(x))

        # cleanup
        expr = sp.factor_terms(expr)
        expr = sp.together(expr)

        if expr == old:
            break

    # apply CSE
    replacements, reduced_expr = sp.cse(expr)
    result = reduced_expr[0]
    for symbol, subexpr in reversed(replacements):
        result = result.subs(symbol, subexpr)

    return result


def factor_once(expr):
    """
    Factors an expression using regrouping.
    """

    if not isinstance(expr, sp.Add):
        return expr

    counter = get_subexpressions_counter(expr)

    # candidate subexpressions
    candidates = [p for p, c in counter.items() if c > 1]
    if not candidates:
        return expr

    # find best candidate subexpression by size and occurrence
    best = max(candidates, key=lambda p: (len(sp.Mul.make_args(p)), counter[p]))

    # regroup by best candidate subexpression
    grouped = sp.collect(expr, best, evaluate=False)
    return sum(v if k == 1 else k * v for k, v in grouped.items())


def get_subexpressions_counter(expr):
    """
    Gets subexpressions counter.
    """

    terms = sp.Add.make_args(expr)
    term_factors = [tuple(sp.Mul.make_args(t)) for t in terms]

    # count subexpressions
    counter = Counter()
    for factors in term_factors:
        for r in range(1, len(factors) + 1):
            for comb in combinations(factors, r):
                counter[sp.Mul(*comb)] += 1

    return counter
