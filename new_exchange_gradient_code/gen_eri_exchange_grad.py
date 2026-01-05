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

from mpi4py import MPI
from itertools import combinations
from collections import Counter
import math
import sympy as sp
import numpy as np
import sys

from sympy import cse, collect, factor, parse_expr, count_ops
from sympy import factor_list
from sympy import Mul

from erigradsplitcounter import count_split_twoe_ints_grad
from exchangegradwriter import write_exchange_gradient_code
from exchangegradsplitter import split_exchange_gradient_code
from factorexpr import factor_expr


comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nnodes = comm.Get_size()

vlxpath = '../../VeloxChem.gpu'

angmoms = 'spd'

ac_list = []
for i, a in enumerate(angmoms):
    for c in angmoms[i:]:
        ac_list.append(a + c)

bd_list = []
for b in angmoms:
    for d in angmoms:
        bd_list.append(b + d)

args_list = []
header_only = False
for a in sys.argv[1:]:
    if a == 'header':
        header_only = True
    elif len(a) == 2:
        args_list.append(a.lower())

assert len(args_list) == 2

a, c = args_list[0]
b, d = args_list[1]

if rank == 0:
    fh = open(f'mpi_test_exchange_grad_{a}{b}{c}{d}.cu', 'w')

assert a in angmoms
assert c in angmoms
ac_list = [a + c]

for a, c in ac_list:

    b, d = args_list[1]

    if b + d == 'xx':
        new_bd_list = bd_list
    elif b == 's' and d == 'x':
        new_bd_list = ['ss', 'sp', 'sd']
    elif b == 'p' and d == 'x':
        new_bd_list = ['ps', 'pp', 'pd']
    elif b == 'd' and d == 'x':
        new_bd_list = ['ds', 'dp', 'dd']
    else:
        assert b in angmoms
        assert d in angmoms
        new_bd_list = [b + d]

    for b, d in new_bd_list:
        eri_name = a + b + c + d

        for grad_atom in ['i', 'k']:

            count = count_split_twoe_ints_grad(vlxpath, 'exchange', eri_name, grad_atom=grad_atom)

            if rank == 0:
                print('count:',count)
                print('len_count:',len(count))
                sys.stdout.flush()

            code = write_exchange_gradient_code(eri_name, header_only=False, grad_atom=grad_atom)

            if len(count) == 1:

                #code = write_exchange_gradient_code(eri_name, header_only=header_only, grad_atom=grad_atom)

                # find out the lines of code that need factoring

                # start and end index pairs for the lines of code that need to be factored
                start_end_index_pairs = []

                kernel_name = None
                term_name = None
                subterm_name = None

                for line_idx, line in enumerate(code):

                    if eri_name.upper() in line:
                        kernel_name = line.strip().split('(')[0]
                        continue

                    if kernel_name is not None:
                        if line.lstrip().startswith('+ F'):
                            assert line.index('+') == 20
                            term_name = line.strip()
                            continue

                        if term_name is not None:
                            if line.rstrip() == ' ' * 20 + ')':
                                term_name = None
                                continue

                        if term_name is not None:
                            if line[:24] == ' ' * 24 and len(line) > 24 and line[24:28] != ' ' * 4 and line.strip() != ')':
                                subterm_name = line.strip()
                                start_idx = line_idx + 1

                            if subterm_name is not None:
                                if line.rstrip() == ' ' * 24 + ')':
                                    subterm_name = None
                                    end_idx = line_idx
                                    assert end_idx > start_idx
                                    start_end_index_pairs.append((start_idx, end_idx))
                                    continue

                total_flop_count_original = 0
                total_flop_count_factored = 0

                for code_line_idx, code_line in enumerate(code):
                    need_factoring = False

                    for start, end in start_end_index_pairs:
                        if code_line_idx == start:
                            need_factoring = True

                            # grouping

                            length_dict = {}
                            for line in code[start:end]:
                                if not line.strip():
                                    continue
                                #if line[:2] != '+ ':
                                #    line = '+ ' + line
                                len_line = len(line)
                                if len_line not in length_dict:
                                    length_dict[len_line] = []
                                length_dict[len_line].append(line)
                            if rank == 0:
                                print(length_dict.keys())
                                sys.stdout.flush()

                            # factoring

                            factored_code = []

                            for len_line in length_dict:
                                raw_expr = ' '.join([x.strip() for x in length_dict[len_line]])
                                for int_i in range(20):
                                    raw_expr = raw_expr.replace(f'(-{int_i}.0)', f'Integer(-{int_i})')
                                raw_expr = raw_expr.replace('[', '_prefix_')
                                raw_expr = raw_expr.replace(']', '_suffix_')

                                # sympy
                                expr = parse_expr(raw_expr)
                                new_expr = factor_expr(expr)
                                if count_ops(new_expr) > count_ops(expr):
                                    new_expr = expr

                                total_flop_count_original += count_ops(expr)
                                total_flop_count_factored += count_ops(new_expr)

                                final_expr = str(new_expr)
                                final_expr = final_expr.replace('_prefix_', '[')
                                final_expr = final_expr.replace('_suffix_', ']')

                                if not final_expr.startswith('-'):
                                    final_expr = '+' + final_expr

                                factored_code.append(final_expr)

                            factored_lines = [
                                (' ' * 28 + factored_line + '\n')
                                for factored_line in factored_code]

                            if rank == 0:
                                fh.write('\n'.join(factored_lines))
                                fh.flush()

                            break

                        elif start < code_line_idx and code_line_idx < end:
                            need_factoring = True
                            break

                    if not need_factoring:
                        if rank == 0:
                            fh.write(code_line + '\n')
                            fh.flush()

                if rank == 0:
                    print()
                    print(f'{kernel_name}:  before  {total_flop_count_original},  after  {total_flop_count_factored}')
                    print()
                    sys.stdout.flush()

            else:
                new_code = split_exchange_gradient_code(eri_name, code, count, grad_atom=grad_atom)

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

                tasks = []

                kernel_names = list(code_dict.keys())

                for kernel_name in kernel_names:

                    #kernel_flop_count_original = 0
                    #kernel_flop_count_factored = 0

                    for term_name in code_dict[kernel_name]:
                        length_dict = {}
                        for line in code_dict[kernel_name][term_name]:
                            if line[:2] != '+ ':
                                line = '+ ' + line
                            len_line = len(line)
                            if len_line not in length_dict:
                                length_dict[len_line] = []
                            length_dict[len_line].append(line)
                        print(length_dict.keys(), f'(rank {rank})')
                        sys.stdout.flush()

                        for len_line in length_dict:
                            raw_expr = ' '.join([x.strip() for x in length_dict[len_line]])

                            tasks.append((kernel_name, term_name, raw_expr))

                tasks = comm.bcast(tasks, root=0)

                local_results = []

                for task in tasks[rank::nnodes]:
                    kernel_name, term_name, raw_expr = task

                    print()
                    print(f'{kernel_name} {term_name[:10]}... started on rank {rank}')
                    print()
                    sys.stdout.flush()

                    for int_i in range(20):
                        raw_expr = raw_expr.replace(f'(-{int_i}.0)', f'Integer(-{int_i})')
                    raw_expr = raw_expr.replace('[', '_prefix_')
                    raw_expr = raw_expr.replace(']', '_suffix_')

                    # sympy
                    expr = parse_expr(raw_expr)
                    new_expr = factor_expr(expr)
                    if count_ops(new_expr) > count_ops(expr):
                        new_expr = expr

                    #kernel_flop_count_original += count_ops(expr)
                    #kernel_flop_count_factored += count_ops(new_expr)
                    kernel_flop_count_original = count_ops(expr)
                    kernel_flop_count_factored = count_ops(new_expr)

                    final_expr = str(new_expr)
                    final_expr = final_expr.replace('_prefix_', '[')
                    final_expr = final_expr.replace('_suffix_', ']')

                    if not final_expr.startswith('-'):
                        final_expr = '+' + final_expr

                    local_results.append((kernel_name, term_name, final_expr))

                    print()
                    print(f'{kernel_name} {term_name[:10]}:  before  {kernel_flop_count_original},  after  {kernel_flop_count_factored}')
                    print()
                    sys.stdout.flush()

                gathered_results = comm.gather(local_results, root=0)

                if rank == 0:
                    factored_code = {}
                    max_length = max([len(r) for r in gathered_results])
                    for idx in range(max_length):
                        for p in range(nnodes):
                            if idx < len(gathered_results[p]):
                                kernel_name, term_name, final_expr = gathered_results[p][idx]
                                if kernel_name not in factored_code:
                                    factored_code[kernel_name] = {}
                                if term_name not in factored_code[kernel_name]:
                                    factored_code[kernel_name][term_name] = []
                                factored_code[kernel_name][term_name].append(final_expr)

                if rank == 0:
                    print()
                    sys.stdout.flush()

                kernel_name = None
                term_name = None

                for line in new_code:

                    if eri_name.upper() in line:
                        kernel_name = line.strip().split('(')[0]
                        if rank == 0:
                            fh.write(line + '\n')
                            fh.flush()
                        continue

                    if kernel_name is not None:
                        if line.lstrip().startswith('+ F'):
                            assert line.index('+') == 24
                            term_name = line.strip()
                            if rank == 0:
                                fh.write(line + '\n')
                                fh.write('\n')
                                for factored_line in factored_code[kernel_name][term_name]:
                                    fh.write(' ' * 28 + factored_line + '\n')
                                    fh.write('\n')
                                fh.write(' ' * 24 + ')' + '\n')
                                fh.flush()
                            continue

                        if term_name is not None:
                            if line.strip() == ')':
                                term_name = None
                                continue

                        if term_name is not None:
                            pass
                        else:
                            if rank == 0:
                                fh.write(line + '\n')
                                fh.flush()
                    else:
                        if rank == 0:
                            fh.write(line + '\n')
                            fh.flush()

if rank == 0:
    fh.close()
