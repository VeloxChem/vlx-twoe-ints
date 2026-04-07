import re
from itertools import combinations
from collections import Counter
import math
import sympy as sp
import numpy as np

from sympy import cse, collect, factor, parse_expr, count_ops
from sympy import factor_list
from sympy import Mul

from erisplitcounter import count_split_twoe_ints
from coulombfockwriter import write_coulomb_fock_code
from coulombfockddwriter import write_coulomb_fock_dd_code
from coulombfocksplitter import split_coulomb_fock_code
from factorexpr import factor_expr

# ======== Patched logic: automatically translate to the FP64 version ========
def generate_fp64_code(base_lines, kernel_token):
    out = []
    kernel_upper = kernel_token.upper()
    
    for line in base_lines:
        if f'computeCoulombFock{kernel_upper}(' in line:
            line = line.replace(f'computeCoulombFock{kernel_upper}(', f'computeCoulombFock{kernel_upper}_FP64(')
        
        # Use a generic match and remove both ss_mat_Q and pp_mat_Q variants
        if '_mat_Q_local' in line and 'const double*' in line: continue
        if '_mat_Q,' in line and 'const double*' in line: continue
            
        if 'const double    eri_threshold)' in line:
            line = line.replace('const double    eri_threshold)', 'const uint32_t* prec_cut_ij_tile)')
            
        if 'const uint32_t ij = blockDim.x' in line:
            out.append(line)
            out.append('    const uint32_t ij_tile = blockIdx.x;')
            out.append('    const uint32_t prec_cut = prec_cut_ij_tile[ij_tile];')
            continue
            
        if 'for (uint32_t m = 0; m <' in line and 'TILE_DIM' in line:
            line = '    for (uint32_t m = 0; m < prec_cut; m++)'
            
        if 'fabs(' in line and '_mat_Q_local' in line and '<= eri_threshold' in line:
            # Find the "|| (fabs" segment, truncate safely, and close the parenthesis
            idx = line.find('|| (fabs')
            if idx != -1:
                line = line[:idx].rstrip() + ')'

        out.append(line)
    return out


def generate_fp64_code_dd(base_lines, kernel_token):
    out = []
    kernel_upper = kernel_token.upper()

    for line in base_lines:
        if f'computeCoulombFock{kernel_upper}(' in line:
            line = line.replace(f'computeCoulombFock{kernel_upper}(', f'computeCoulombFock{kernel_upper}_FP64(')

        if '_mat_Q_local' in line and 'const double*' in line:
            continue
        if '_mat_Q,' in line and 'const double*' in line:
            continue

        if 'const double    eri_threshold)' in line:
            line = line.replace('const double    eri_threshold)', 'const uint32_t* prec_cut_ij_tile)')

        if 'const uint32_t ij = blockDim.x' in line:
            out.append(line)
            out.append('    const uint32_t ij_tile = blockIdx.x;')
            out.append('    const uint32_t prec_cut = prec_cut_ij_tile[ij_tile];')
            continue

        if 'for (uint32_t m = 0; m <' in line and 'TILE_DIM_LARGE' in line:
            line = '    for (uint32_t m = 0; m < prec_cut; m++)'

        if 'fabs(' in line and '_mat_Q_local' in line and '<= eri_threshold' in line:
            idx = line.find('|| (fabs')
            if idx != -1:
                line = line[:idx].rstrip() + ')'

        out.append(line)

    return out

# ======== Patched logic: automatically translate to the FP32 version ========
def generate_fp32_code(base_lines, kernel_token):
    out = []
    kernel_upper = kernel_token.upper()
    
    # Define all local variable names that must be forced to use the _f suffix
    vars_to_f = [
        'a_i', 'a_j', 'r_i', 'r_j', 'S_ij_00', 'S1', 'inv_S1', 'PA_0', 'PA_1', 'PB_0', 'PB_1',
        'a_k', 'a_l', 'r_k', 'r_l', 'S_kl_00', 'S2', 'inv_S2', 'inv_S4', 'PQ',
        'r2_PQ', 'Lambda', 'QC_0', 'QC_1', 'QD_0', 'QD_1', 'delta', 'eri_ijkl'
    ]
    
    for line in base_lines:
        # Rename the function
        if f'computeCoulombFock{kernel_upper}(' in line:
            line = line.replace(f'computeCoulombFock{kernel_upper}(', f'computeCoulombFock{kernel_upper}_FP32(')
            out.append(line)
            continue
            
        if '_mat_Q_local' in line and 'const double*' in line: continue
        if '_mat_Q,' in line and 'const double*' in line: continue
        
        # Convert signature parameter types and dynamically append _f via regex
        if 'const double*' in line and 'mat_J' not in line:
            line = line.replace('const double*', 'const float* ')
            line = re.sub(r'([a-z]_prim_info)', r'\1_f', line)
            line = re.sub(r'([a-z]{2}_mat_D)', r'\1_f', line)
            line = re.sub(r'([a-z]{2}_pair_data_local)\b', r'\1_f', line)
            line = re.sub(r'([a-z]{2}_pair_data)(?!_local)\b', r'\1_f', line)
            line = re.sub(r'(boys_func_table)', r'\1_f', line)
            line = re.sub(r'(boys_func_ft)', r'\1_f', line)
            
        if 'const double    eri_threshold)' in line:
            line = '                       const uint32_t* prec_cut_ij_tile,\n                       const uint32_t* screen_cut_ij_tile)'
            
        # Convert core definitions to float
        line = line.replace('__shared__ double   delta', '__shared__ float   delta_f')
        line = line.replace('double a_i, a_j, r_i[3], r_j[3], S_ij_00, S1, inv_S1;', 'float a_i_f, a_j_f, r_i_f[3], r_j_f[3], S_ij_00_f, S1_f, inv_S1_f;')
        line = line.replace('double PA_0, PA_1;', 'float PA_0_f, PA_1_f;')
        line = line.replace('double PA_0, PB_0;', 'float PA_0_f, PB_0_f;')
        line = line.replace('double PA_0, PB_0, PB_1;', 'float PA_0_f, PB_0_f, PB_1_f;')
        line = line.replace('double PB_0, PB_1;', 'float PB_0_f, PB_1_f;')
        line = line.replace('double PB_0;', 'float PB_0_f;')
        line = line.replace('const double r_k[3]', 'const float r_k_f[3]')
        line = line.replace('const double r_l[3]', 'const float r_l_f[3]')
        line = line.replace('const double PQ[3]', 'const float PQ_f[3]')
        line = line.replace('const double eri_ijkl', 'const float eri_ijkl_f')
        line = re.sub(r'double\s+(F\d+_t)\[', r'float \1_f[', line) # Dynamically match F0_t, F4_t, etc.
        
        # Replace local variables one by one
        for v in vars_to_f:
            line = re.sub(rf'\b{v}\b', f'{v}_f', line)
            
        line = re.sub(r'\b(F\d+_t)\b', r'\1_f', line)

        # Convert math and helper function calls
        line = line.replace('MATH_CONST_INV_PI', 'MATH_CONST_INV_PI_F')
        line = line.replace('sqrt(', 'sqrtf(')
        line = line.replace('gpu::computeBoysFunction(', 'gpu::computeBoysFunction_f(')
        
        # Dynamically redirect global-array accesses to the _f versions
        line = re.sub(r'([a-z]_prim_info)\[', r'\1_f[', line)
        line = re.sub(r'([a-z]{2}_pair_data_local)\[', r'\1_f[', line)
        line = re.sub(r'([a-z]{2}_pair_data)\[', r'\1_f[', line)
        line = re.sub(r'([a-z]{2}_mat_D)\[', r'\1_f[', line)
        line = line.replace('boys_func_table,', 'boys_func_table_f,')
        line = line.replace('boys_func_ft)', 'boys_func_ft_f)')

        # Insert cut handling
        if 'const uint32_t ij = blockDim.x' in line:
            out.append(line)
            out.append('    const uint32_t ij_tile = blockIdx.x;')
            out.append('    const uint32_t prec_cut = prec_cut_ij_tile[ij_tile];')
            out.append('    const uint32_t screen_cut = screen_cut_ij_tile[ij_tile];')
            continue

        if 'for (uint32_t m = 0; m <' in line and 'TILE_DIM' in line:
            line = '    for (uint32_t m = prec_cut; m < screen_cut; m++)'

        if 'fabs(' in line and '_mat_Q_local' in line and '<= eri_threshold' in line:
            idx = line.find('|| (fabs')
            if idx != -1:
                line = line[:idx].rstrip() + ')'

        # Safely handle the reciprocal of S1_f
        if 'inv_S1_f = ' in line and '1.0' in line:
            line = '        inv_S1_f = (float) (1.0 / (double)S1_f);'

        # Split the accumulation stage into explicit steps
        if 'ERIs[threadIdx.y][threadIdx.x] += eri_ijkl_f *' in line:
            d_match = re.search(r'([a-z]{2}_mat_D_f)', line)
            d_arr = d_match.group(1) if d_match else 'mat_D_f'
            out.append(f'        const float D_f = {d_arr}[kl];')

            # Preserve the original symmetry semantics from the source line.
            # Mixed-shell density blocks such as sp_mat_D use unconditional * 2.0,
            # while same-shell blocks use the usual (k != l ? 2 : 1) factor.
            if '* 2.0' in line or '* 2.0f' in line:
                out.append('        const float contrib_f = eri_ijkl_f * D_f * 2.0f;')
            else:
                out.append('        const float sym_f = (k != l) ? 2.0f : 1.0f;')
                out.append('        const float contrib_f = eri_ijkl_f * D_f * sym_f;')

            out.append('        ERIs[threadIdx.y][threadIdx.x] += (double)contrib_f;')
            continue

        # Add an f suffix to floating-point literals while avoiding array indices and special cases
        if 'mat_J' not in line and 'ERIs' not in line and 'inv_S1_f =' not in line:
            line = re.sub(r'(?<![a-zA-Z0-9_])(\d+\.\d+)(?![fF0-9])', r'\1f', line)
            line = line.replace('double J_ij = 0.0f;', 'double J_ij = 0.0;')

        out.append(line)
        
    return out


def generate_fp32_code_dd(base_lines, kernel_token):
    out = []
    kernel_upper = kernel_token.upper()

    vars_to_f = [
        'a_i', 'a_j', 'r_i', 'r_j', 'S_ij_00', 'S1', 'inv_S1', 'PA_0', 'PA_1', 'PB_0', 'PB_1',
        'a_k', 'a_l', 'r_k', 'r_l', 'S_kl_00', 'S2', 'inv_S2', 'inv_S4', 'PQ',
        'r2_PQ', 'Lambda', 'QC_0', 'QC_1', 'QD_0', 'QD_1', 'delta', 'eri_ijkl'
    ]

    for line in base_lines:
        if f'computeCoulombFock{kernel_upper}(' in line:
            line = line.replace(f'computeCoulombFock{kernel_upper}(', f'computeCoulombFock{kernel_upper}_FP32(')
            out.append(line)
            continue

        if '_mat_Q_local' in line and 'const double*' in line:
            continue
        if '_mat_Q,' in line and 'const double*' in line:
            continue

        if 'const double*' in line and 'mat_J' not in line:
            line = line.replace('const double*', 'const float* ')
            line = re.sub(r'([a-z]_prim_info)', r'\1_f', line)
            line = re.sub(r'([a-z]{2}_mat_D)', r'\1_f', line)
            line = re.sub(r'([a-z]{2}_pair_data_local)\b', r'\1_f', line)
            line = re.sub(r'([a-z]{2}_pair_data)(?!_local)\b', r'\1_f', line)
            line = re.sub(r'(boys_func_table)', r'\1_f', line)
            line = re.sub(r'(boys_func_ft)', r'\1_f', line)

        if 'const double    eri_threshold)' in line:
            line = '                       const uint32_t* prec_cut_ij_tile,\n                       const uint32_t* screen_cut_ij_tile)'

        line = line.replace('__shared__ double   delta', '__shared__ float   delta_f')
        line = line.replace('__shared__ double a_i, a_j, r_i[3], r_j[3], S_ij_00, S1, inv_S1;', '__shared__ float a_i_f, a_j_f, r_i_f[3], r_j_f[3], S_ij_00_f, S1_f, inv_S1_f;')
        line = line.replace('__shared__ double PA_0, PA_1;', '__shared__ float PA_0_f, PA_1_f;')
        line = line.replace('__shared__ double PA_0, PA_1, PB_0, PB_1;', '__shared__ float PA_0_f, PA_1_f, PB_0_f, PB_1_f;')
        line = line.replace('__shared__ double PA_0, PB_0;', '__shared__ float PA_0_f, PB_0_f;')
        line = line.replace('__shared__ double PA_0, PB_0, PB_1;', '__shared__ float PA_0_f, PB_0_f, PB_1_f;')
        line = line.replace('__shared__ double PB_0, PB_1;', '__shared__ float PB_0_f, PB_1_f;')
        line = line.replace('__shared__ double PB_0;', '__shared__ float PB_0_f;')
        line = line.replace('const double r_k[3]', 'const float r_k_f[3]')
        line = line.replace('const double r_l[3]', 'const float r_l_f[3]')
        line = line.replace('const double PQ[3]', 'const float PQ_f[3]')
        line = line.replace('const double eri_ijkl', 'const float eri_ijkl_f')
        line = re.sub(r'double\s+(F\d+_t)\[', r'float \1_f[', line)

        for v in vars_to_f:
            line = re.sub(rf'\b{v}\b', f'{v}_f', line)

        line = re.sub(r'\b(F\d+_t)\b', r'\1_f', line)

        line = line.replace('MATH_CONST_INV_PI', 'MATH_CONST_INV_PI_F')
        line = line.replace('sqrt(', 'sqrtf(')
        line = line.replace('gpu::computeBoysFunction(', 'gpu::computeBoysFunction_f(')

        line = re.sub(r'([a-z]_prim_info)\[', r'\1_f[', line)
        line = re.sub(r'([a-z]{2}_pair_data_local)\[', r'\1_f[', line)
        line = re.sub(r'([a-z]{2}_pair_data)\[', r'\1_f[', line)
        line = re.sub(r'([a-z]{2}_mat_D)\[', r'\1_f[', line)
        line = line.replace('boys_func_table,', 'boys_func_table_f,')
        line = line.replace('boys_func_ft)', 'boys_func_ft_f)')

        if 'const uint32_t ij = blockDim.x' in line:
            out.append(line)
            out.append('    const uint32_t ij_tile = blockIdx.x;')
            out.append('    const uint32_t prec_cut = prec_cut_ij_tile[ij_tile];')
            out.append('    const uint32_t screen_cut = screen_cut_ij_tile[ij_tile];')
            continue

        if 'for (uint32_t m = 0; m <' in line and 'TILE_DIM_LARGE' in line:
            line = '    for (uint32_t m = prec_cut; m < screen_cut; m++)'

        if 'fabs(' in line and '_mat_Q_local' in line and '<= eri_threshold' in line:
            idx = line.find('|| (fabs')
            if idx != -1:
                line = line[:idx].rstrip() + ')'

        if 'inv_S1_f = ' in line and '1.0' in line:
            line = '            inv_S1_f = (float) (1.0 / (double)S1_f);'

        if 'ERIs[threadIdx.y] += eri_ijkl_f *' in line:
            d_match = re.search(r'([a-z]{2}_mat_D_f)', line)
            d_arr = d_match.group(1) if d_match else 'mat_D_f'
            out.append(f'        const float D_f = {d_arr}[kl];')

            if '* 2.0' in line or '* 2.0f' in line:
                out.append('        const float contrib_f = eri_ijkl_f * D_f * 2.0f;')
            else:
                out.append('        const float sym_f = (k != l) ? 2.0f : 1.0f;')
                out.append('        const float contrib_f = eri_ijkl_f * D_f * sym_f;')

            out.append('        ERIs[threadIdx.y] += (double)contrib_f;')
            continue

        if 'mat_J' not in line and 'ERIs' not in line and 'inv_S1_f =' not in line:
            line = re.sub(r'(?<![a-zA-Z0-9_])(\d+\.\d+)(?![fF0-9])', r'\1f', line)

        out.append(line)

    return out


def write_kernel_variants(fh, factored_lines, kernel_token, is_dd=False):
    fh.write('\n// ================= Original =================\n')
    fh.write('\n'.join(factored_lines) + '\n')

    if is_dd:
        fp64_lines = generate_fp64_code_dd(factored_lines, kernel_token)
    else:
        fp64_lines = generate_fp64_code(factored_lines, kernel_token)
    fh.write('\n// ================= FP64 =================\n')
    fh.write('\n'.join(fp64_lines) + '\n')

    if is_dd:
        fp32_lines = generate_fp32_code_dd(factored_lines, kernel_token)
    else:
        fp32_lines = generate_fp32_code(factored_lines, kernel_token)
    fh.write('\n// ================= FP32 =================\n')
    fh.write('\n'.join(fp32_lines) + '\n')


vlxpath = '../../VeloxChem.gpu'

angmoms = 'spd'

ab_list = []
for i, a in enumerate(angmoms):
    for b in angmoms[i:]:
        ab_list.append(a + b)

cd_list = list(ab_list)
# new_ab_list = ['ss', 'sp', 'pp', 'sd', 'pd', 'dd']
new_ab_list = ['dd']

fh = open('test_coulomb_spd.cu', 'w')

for a, b in new_ab_list:
    for c, d in cd_list:
        eri_name = a + b + c + d
        count = count_split_twoe_ints(vlxpath, 'coulomb', eri_name)

        print(eri_name, count)

        is_dd = (a + b).upper() == 'DD'

        if is_dd:
            code = write_coulomb_fock_dd_code(eri_name)
        else:
            code = write_coulomb_fock_code(eri_name)

        if len(count) == 1:
            start_end_index_pairs = []
            kernel_name, term_name, subterm_name = None, None, None

            for line_idx, line in enumerate(code):
                if eri_name.upper() in line:
                    kernel_name = line.strip().split('(')[0]
                    continue
                if kernel_name is not None:
                    if line.lstrip().startswith('+ F'):
                        term_name = line.strip()
                        continue
                    if term_name is not None:
                        if line.rstrip() == ' ' * 16 + ')':
                            term_name = None
                            continue
                    if term_name is not None:
                        if line[:20] == ' ' * 20 and len(line) > 20 and line[20:24] != ' ' * 4 and line.strip() != ')':
                            subterm_name = line.strip()
                            start_idx = line_idx + 1
                        if subterm_name is not None:
                            if line.rstrip() == ' ' * 20 + ')':
                                subterm_name = None
                                end_idx = line_idx
                                start_end_index_pairs.append((start_idx, end_idx))
                                continue

            total_flop_count_original = 0
            total_flop_count_factored = 0
            
            base_factored_code_lines = []

            for code_line_idx, code_line in enumerate(code):
                need_factoring = False

                for start, end in start_end_index_pairs:
                    if code_line_idx == start:
                        need_factoring = True
                        length_dict = {}
                        for line in code[start:end]:
                            if not line.strip(): continue
                            len_line = len(line)
                            if len_line not in length_dict: length_dict[len_line] = []
                            length_dict[len_line].append(line)

                        factored_code = []
                        for len_line in length_dict:
                            raw_expr = ' '.join([x.strip() for x in length_dict[len_line]])
                            for int_i in range(20):
                                raw_expr = raw_expr.replace(f'(-{int_i}.0)', f'Integer(-{int_i})')
                            raw_expr = raw_expr.replace('[', '_prefix_').replace(']', '_suffix_')

                            expr = parse_expr(raw_expr)
                            new_expr = factor_expr(expr)
                            if count_ops(new_expr) > count_ops(expr):
                                new_expr = expr

                            total_flop_count_original += count_ops(expr)
                            total_flop_count_factored += count_ops(new_expr)

                            final_expr = str(new_expr).replace('_prefix_', '[').replace('_suffix_', ']')
                            if not final_expr.startswith('-'): final_expr = '+' + final_expr
                            factored_code.append(final_expr)

                        for factored_line in factored_code:
                            base_factored_code_lines.append(' ' * 24 + factored_line)
                        break

                    elif start < code_line_idx and code_line_idx < end:
                        need_factoring = True
                        break

                if not need_factoring:
                    base_factored_code_lines.append(code_line)

            print(f'{kernel_name}: before {total_flop_count_original}, after {total_flop_count_factored}\n')

            write_kernel_variants(fh, base_factored_code_lines, eri_name, is_dd=is_dd)

        else:
            new_code = split_coulomb_fock_code(eri_name, code, count)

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
                        assert line.index('+') == 20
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

                    factored_code[kernel_name][term_name] = []

                    for len_line in length_dict:
                        raw_expr = ' '.join([x.strip() for x in length_dict[len_line]])
                        for int_i in range(20):
                            raw_expr = raw_expr.replace(f'(-{int_i}.0)', f'Integer(-{int_i})')
                        raw_expr = raw_expr.replace('[', '_prefix_').replace(']', '_suffix_')

                        expr = parse_expr(raw_expr)
                        new_expr = factor_expr(expr)
                        if count_ops(new_expr) > count_ops(expr):
                            new_expr = expr

                        kernel_flop_count_original += count_ops(expr)
                        kernel_flop_count_factored += count_ops(new_expr)

                        final_expr = str(new_expr).replace('_prefix_', '[').replace('_suffix_', ']')
                        if not final_expr.startswith('-'):
                            final_expr = '+' + final_expr

                        factored_code[kernel_name][term_name].append(final_expr)

                print(f'{kernel_name}: before {kernel_flop_count_original}, after {kernel_flop_count_factored}\n')

            kernel_name = None
            term_name = None
            current_lines = []
            pending_kernel_prefix = []

            for line in new_code:
                if eri_name.upper() in line:
                    if current_lines and kernel_name is not None:
                        kernel_token = kernel_name.replace('computeCoulombFock', '')
                        write_kernel_variants(fh, current_lines, kernel_token, is_dd=is_dd)
                    kernel_name = line.strip().split('(')[0]
                    term_name = None
                    current_lines = pending_kernel_prefix + [line]
                    pending_kernel_prefix = []
                    continue

                if kernel_name is not None:
                    if line.lstrip().startswith('+ F'):
                        assert line.index('+') == 20
                        term_name = line.strip()
                        current_lines.append(line)
                        current_lines.append('')
                        for factored_line in factored_code[kernel_name][term_name]:
                            current_lines.append(' ' * 24 + factored_line)
                            current_lines.append('')
                        current_lines.append(' ' * 20 + ')')
                        continue

                    if term_name is not None:
                        if line.strip() == ')':
                            term_name = None
                            continue
                    else:
                        if line.lstrip().startswith('__global__ void __launch_bounds__(TILE_SIZE_J)'):
                            pending_kernel_prefix = [line]
                            continue
                        current_lines.append(line)
                else:
                    if line.lstrip().startswith('__global__ void __launch_bounds__(TILE_SIZE_J)'):
                        pending_kernel_prefix = [line]

            if current_lines and kernel_name is not None:
                kernel_token = kernel_name.replace('computeCoulombFock', '')
                write_kernel_variants(fh, current_lines, kernel_token, is_dd=is_dd)

fh.close()
