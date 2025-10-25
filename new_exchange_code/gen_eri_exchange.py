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

import numpy as np
from sympy import cse, collect, factor, parse_expr, count_ops
from sympy import factor_list
from sympy import Mul

from erisplitcounter import count_split_twoe_ints
from exchangefockwriter import write_exchange_fock_code
from exchangefocksplitter import split_exchange_fock_code


def factor_expr(expr):

    coeff, factors = factor_list(expr)
    factored_full = coeff * Mul(*[f**e for f, e in factors])

    return factored_full


vlxpath = '../'

angmoms = 'spd'

ac_list = []
for i, a in enumerate(angmoms):
    for c in angmoms[i:]:
        ac_list.append(a + c)

bd_list = []
for b in angmoms:
    for d in angmoms:
        bd_list.append(b + d)

fh = open('test_exchange.cu', 'w')

for a, c in ac_list:

    if a + c == 'dd':
        new_bd_list = ['ss', 'sp', 'sd', 'ps', 'pp', 'ds', 'pd', 'dp', 'dd']
    else:
        new_bd_list = bd_list

    for b, d in new_bd_list:
        eri_name = a + b + c + d
        count = count_split_twoe_ints(vlxpath, 'exchange', eri_name)

        code = write_exchange_fock_code(eri_name)
        if len(count) == 1:
            fh.write('\n'.join(code) + '\n')
        else:
            new_code = split_exchange_fock_code(eri_name, code, count)
            #fh.write('\n'.join(new_code) + '\n')

            kernel_name = None
            term_name = None
            code_dict = {}

            for line in new_code:

                if eri_name.upper() in line:
                    kernel_name = line.strip().split('(')[0]
                    assert kernel_name not in code_dict
                    code_dict[kernel_name] = {}
                    continue

                if kernel_name is not None:
                    if line.lstrip().startswith('+ F'):
                        assert line.index('+') == 24
                        term_name = line.strip()
                        assert term_name not in code_dict[kernel_name]
                        code_dict[kernel_name][term_name] = []
                        continue

                    if term_name is not None:
                        if line.strip() == ')':
                            term_name = None
                            continue

                    if term_name is not None:
                        code_dict[kernel_name][term_name].append(line.strip())

            factored_code = {}
            for kernel_name in code_dict:

                kernel_flop_count_original = 0
                kernel_flop_count_factored = 0

                factored_code[kernel_name] = {}

                for term_name in code_dict[kernel_name]:
                    length_dict = {}
                    for line in code_dict[kernel_name][term_name]:
                        if line[:2] != '+ ':
                            line = '+ ' + line
                        len_line = len(line)
                        if len_line not in length_dict:
                            length_dict[len_line] = []
                        length_dict[len_line].append(line)
                    print(length_dict.keys())

                    factored_code[kernel_name][term_name] = []

                    for len_line in length_dict:
                        #print(f'  {len_line}:', len(length_dict[len_line]))
                        raw_expr = ' '.join([x.strip() for x in length_dict[len_line]])
                        for int_i in range(20):
                            raw_expr = raw_expr.replace(f'(-{int_i}.0)', f'Integer(-{int_i})')
                        raw_expr = raw_expr.replace('[', '_prefix_')
                        raw_expr = raw_expr.replace(']', '_suffix_')
                        #print(raw_expr)

                        # sympy
                        expr = parse_expr(raw_expr)
                        #print("Original ops:", count_ops(expr))
                        new_expr = factor_expr(expr)
                        #if count_ops(new_expr) > count_ops(expr):
                        #    new_expr = factor_expr(new_expr)
                        if count_ops(new_expr) > count_ops(expr):
                            new_expr = expr
                        #print("Factored ops:", count_ops(new_expr))

                        kernel_flop_count_original += count_ops(expr)
                        kernel_flop_count_factored += count_ops(new_expr)

                        final_expr = str(new_expr)
                        final_expr = final_expr.replace('_prefix_', '[')
                        final_expr = final_expr.replace('_suffix_', ']')
                        #print(' ' * 24 + final_expr)

                        if not final_expr.startswith('-'):
                            final_expr = '+' + final_expr

                        factored_code[kernel_name][term_name].append(final_expr)

                print()
                print(f'{kernel_name}:  before  {kernel_flop_count_original},  after  {kernel_flop_count_factored}')
                print()

            print()

            kernel_name = None
            term_name = None

            for line in new_code:

                if eri_name.upper() in line:
                    kernel_name = line.strip().split('(')[0]
                    fh.write(line + '\n')
                    continue

                if kernel_name is not None:
                    if line.lstrip().startswith('+ F'):
                        assert line.index('+') == 24
                        term_name = line.strip()
                        fh.write(line + '\n')
                        fh.write('\n')
                        for factored_line in factored_code[kernel_name][term_name]:
                            fh.write(' ' * 28 + factored_line + '\n')
                            fh.write('\n')
                        fh.write(' ' * 28 + ')' + '\n')
                        continue

                    if term_name is not None:
                        if line.strip() == ')':
                            term_name = None
                            continue

                    if term_name is not None:
                        pass
                    else:
                        fh.write(line + '\n')
                else:
                    fh.write(line + '\n')

fh.close()
