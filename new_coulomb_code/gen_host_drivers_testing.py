from erisplitcounter import count_split_twoe_ints


def generate_cpp_helpers():
    return """#include <iostream>
#include <vector>
#include <cmath>
#include <sstream>
#include <algorithm>
#include <string>
#include <climits>
#include <fstream>

namespace {

const std::string REPORT_FILE = "ablation_results.log";

// ====== Helper 1: Error Checking ======
void check_J_against_ref(const std::string& tag,
                         const std::vector<double>& J,
                         const std::vector<double>& J_ref,
                         uint32_t n)
{
    double max_abs_err = 0.0;
    double rms_err = 0.0;
    double max_ref = 0.0;
    int    idx_max = -1;
    uint32_t nan_count = 0;
    uint32_t nan_idx = 0;

    for (uint32_t i = 0; i < n; ++i)
    {
        const double ref  = J_ref[i];
        const double val  = J[i];
        if (!std::isfinite(ref) || !std::isfinite(val)) {
            if (nan_count == 0) nan_idx = i;
            nan_count++;
            continue;
        }
        const double diff = std::abs(val - ref);
        if (diff > max_abs_err) { max_abs_err = diff; idx_max = i; }
        rms_err += diff * diff;
        max_ref = std::max(max_ref, std::abs(ref));
    }

    rms_err = std::sqrt(rms_err / n);
    const double rel_err = (max_ref > 0.0) ? (max_abs_err / max_ref) : 0.0;

    std::stringstream ss;
    ss << std::scientific;
    ss << "=== " << tag << " ===\\n";
    ss << "  max |ΔJ|   = " << max_abs_err << "\\n";
    ss << "  rms |ΔJ|   = " << rms_err << "\\n";
    ss << "  max |Jref| = " << max_ref << "\\n";
    ss << "  rel error  = " << rel_err << "\\n";
    if (idx_max >= 0) {
        ss << "  worst idx  = " << idx_max << "  J = " << J[idx_max] << "  J_ref = " << J_ref[idx_max] << "\\n";
    }
    if (nan_count > 0) ss << "  NaN entries = " << nan_count << " (first idx = " << nan_idx << ")\\n";
    ss << "============================\\n";
    
    std::ofstream outfile(REPORT_FILE, std::ios_base::app);
    if (outfile.is_open()) { outfile << ss.str(); outfile.close(); } 
    else { std::cout << ss.str(); }
}

// ====== Helper 2: Cut Status Printing ======
void print_cut_status(const std::string& tag,
                      const std::vector<uint32_t>& prec_cut_ij_tile_h,
                      const std::vector<uint32_t>& screen_cut_ij_tile_h,
                      uint32_t cd_prim_pair_count,
                      uint32_t tile_dim)
{
    const uint32_t m_tiles = (cd_prim_pair_count + tile_dim - 1) / tile_dim;
    uint32_t prec_cut_min = UINT_MAX;
    uint32_t prec_cut_max = 0;
    uint64_t prec_cut_sum = 0;
    uint32_t screen_cut_min = UINT_MAX;
    uint32_t screen_cut_max = 0;
    uint64_t screen_cut_sum = 0;

    uint32_t n_prec_cut0 = 0;
    uint32_t n_prec_cutfull = 0;

    uint64_t fp32_tile_sum = 0;

    for (size_t t = 0; t < prec_cut_ij_tile_h.size(); ++t) {
        const uint32_t prec = prec_cut_ij_tile_h[t];
        const uint32_t screen = screen_cut_ij_tile_h[t];

        prec_cut_min = std::min(prec_cut_min, prec);
        prec_cut_max = std::max(prec_cut_max, prec);
        prec_cut_sum += prec;
        if (prec == 0) n_prec_cut0++;
        if (prec >= m_tiles) n_prec_cutfull++;

        screen_cut_min = std::min(screen_cut_min, screen);
        screen_cut_max = std::max(screen_cut_max, screen);
        screen_cut_sum += screen;

        fp32_tile_sum += (screen >= prec) ? (screen - prec) : 0;
    }

    const double prec_cut_avg = (double)prec_cut_sum / (double)prec_cut_ij_tile_h.size();
    const double screen_cut_avg = (double)screen_cut_sum / (double)screen_cut_ij_tile_h.size();
    const double fp32_frac_among_computed =
        (screen_cut_sum > 0) ? (double)fp32_tile_sum / (double)screen_cut_sum : 0.0;
    const double fp64_frac_among_computed =
        (screen_cut_sum > 0) ? (double)prec_cut_sum / (double)screen_cut_sum : 0.0;
    const double screened_frac_among_all =
        (m_tiles > 0) ? (double)(m_tiles * prec_cut_ij_tile_h.size() - screen_cut_sum) /
                            (double)(m_tiles * prec_cut_ij_tile_h.size())
                      : 0.0;

    std::stringstream ss;
    ss << "=== " << tag << " cut stats (host) ===\\n"
       << "  ij_tiles         = " << prec_cut_ij_tile_h.size() << "\\n"
       << "  kl_tiles (m_tiles)= " << m_tiles << "\\n"
       << "  prec cut min/max = " << prec_cut_min << " / " << prec_cut_max << "\\n"
       << "  prec cut avg     = " << prec_cut_avg << "\\n"
       << "  screen cut min/max = " << screen_cut_min << " / " << screen_cut_max << "\\n"
       << "  screen cut avg   = " << screen_cut_avg << "\\n"
       << "  FP64 fraction among computed = " << fp64_frac_among_computed * 100.0 << " %\\n"
       << "  FP32 fraction among computed = " << fp32_frac_among_computed * 100.0 << " %\\n"
       << "  screened fraction among all  = " << screened_frac_among_all * 100.0 << " %\\n"
       << "  prec cut==0 tiles     = " << n_prec_cut0 << "\\n"
       << "  prec cut>=m_tiles     = " << n_prec_cutfull << "\\n"
       << "===============================\\n";
       
    std::ofstream outfile(REPORT_FILE, std::ios_base::app);
    if (outfile.is_open()) { outfile << ss.str(); outfile.close(); } 
    else { std::cout << ss.str(); }
}

void print_cut_status_dd(const std::string& tag,
                         const std::vector<uint32_t>& prec_cut_ij_tile_h,
                         const std::vector<uint32_t>& screen_cut_ij_tile_h,
                         uint32_t cd_prim_pair_count,
                         uint32_t kl_tile_dim)
{
    print_cut_status(tag, prec_cut_ij_tile_h, screen_cut_ij_tile_h, cd_prim_pair_count, kl_tile_dim);
}
} // namespace end
"""


def generate_host_driver_code(eri_name):
    ab = eri_name[:2].lower()
    cd = eri_name[2:].lower()
    eri_upper = eri_name.upper()
    is_ddxx = (ab == 'dd')
    vlxpath = '../../VeloxChem.gpu'
    split_count = count_split_twoe_ints(vlxpath, 'coulomb', eri_name.lower())
    kernel_tokens = [eri_upper] if len(split_count) == 1 else [f"{eri_upper}{i}" for i in range(len(split_count))]
    
    prims = sorted(list(set(eri_name.lower())), key=lambda x: 'spd'.index(x))
    
    prim_args_list = []
    prim_args_f_list = []
    
    for p in prims:
        prim_args_list.extend([f"d_{p}_prim_info", f"static_cast<uint32_t>({p}_prim_count)"])
        prim_args_f_list.extend([f"d_{p}_prim_info_f", f"static_cast<uint32_t>({p}_prim_count)"])
        
    prim_args_str = ", ".join(prim_args_list)
    prim_args_f_str = ", ".join(prim_args_f_list)

    c = []
    c.append(f"        if ({cd}_prim_pair_count > 0) {{")
    c.append(f"            double *d_mat_J2_2kernels, *d_mat_J2_ref;")
    c.append(f"            gpuSafe(gpuMalloc(&d_mat_J2_2kernels, sizeof(double) * {ab}_prim_pair_count_local));")
    c.append(f"            gpuSafe(gpuMalloc(&d_mat_J2_ref, sizeof(double) * {ab}_prim_pair_count_local));")

    c.append(f"            double *d_mat_D2;")
    c.append(f"            gpuSafe(gpuMalloc(&d_mat_D2, sizeof(double) * {cd}_prim_pair_count));")
    c.append(f"            gpuSafe(gpuMemcpyAsync(d_mat_D2, {cd}_mat_D.data(), {cd}_prim_pair_count * sizeof(double), gpuMemcpyHostToDevice, stream));")

    c.append(f"            gpu::zeroData<<<num_blocks, threads_per_block, 0, stream>>>(d_mat_J2_2kernels, static_cast<uint32_t>({ab}_prim_pair_count_local));")
    c.append(f"            gpu::zeroData<<<num_blocks, threads_per_block, 0, stream>>>(d_mat_J2_ref, static_cast<uint32_t>({ab}_prim_pair_count_local));")

    c.append(f"""
            const double tau_precision = 1e-6;
            uint32_t* d_prec_cut_ij_tile = nullptr;
    """)

    if is_ddxx:
        c.append(f"""
            auto prec_cut_ij_tile_h = build_cut_ij_tile_dd({ab}_mat_Q_local, {cd}_mat_Q, {cd}_mat_D,
                                                            (uint32_t){ab}_prim_pair_count_local, (uint32_t){cd}_prim_pair_count,
                                                            TILE_DIM_SMALL, TILE_DIM_LARGE, tau_precision);
            const uint32_t nij_tiles = ({ab}_prim_pair_count_local + TILE_DIM_SMALL - 1) / TILE_DIM_SMALL;
            gpuSafe(gpuMalloc((void**)&d_prec_cut_ij_tile, nij_tiles * sizeof(uint32_t)));
            gpuSafe(gpuMemcpyAsync(d_prec_cut_ij_tile, prec_cut_ij_tile_h.data(), nij_tiles * sizeof(uint32_t), gpuMemcpyHostToDevice, stream));

            uint32_t* d_screen_cut_ij_tile = nullptr;
            auto screen_cut_ij_tile_h = build_cut_ij_tile_dd({ab}_mat_Q_local, {cd}_mat_Q, {cd}_mat_D,
                                                              (uint32_t){ab}_prim_pair_count_local, (uint32_t){cd}_prim_pair_count,
                                                              TILE_DIM_SMALL, TILE_DIM_LARGE, eri_threshold);
            gpuSafe(gpuMalloc((void**)&d_screen_cut_ij_tile, nij_tiles * sizeof(uint32_t)));
            gpuSafe(gpuMemcpyAsync(d_screen_cut_ij_tile, screen_cut_ij_tile_h.data(), nij_tiles * sizeof(uint32_t), gpuMemcpyHostToDevice, stream));
        """)
    else:
        c.append(f"""
            auto prec_cut_ij_tile_h = build_cut_ij_tile({ab}_mat_Q_local, {cd}_mat_Q, {cd}_mat_D, (uint32_t){ab}_prim_pair_count_local, (uint32_t){cd}_prim_pair_count, TILE_DIM, tau_precision);
            const uint32_t nij_tiles = ({ab}_prim_pair_count_local + TILE_DIM - 1) / TILE_DIM;
            gpuSafe(gpuMalloc((void**)&d_prec_cut_ij_tile, nij_tiles * sizeof(uint32_t)));
            gpuSafe(gpuMemcpyAsync(d_prec_cut_ij_tile, prec_cut_ij_tile_h.data(), nij_tiles * sizeof(uint32_t), gpuMemcpyHostToDevice, stream));

            uint32_t* d_screen_cut_ij_tile = nullptr;
            auto screen_cut_ij_tile_h = build_cut_ij_tile({ab}_mat_Q_local, {cd}_mat_Q, {cd}_mat_D, (uint32_t){ab}_prim_pair_count_local, (uint32_t){cd}_prim_pair_count, TILE_DIM, eri_threshold);
            gpuSafe(gpuMalloc((void**)&d_screen_cut_ij_tile, nij_tiles * sizeof(uint32_t)));
            gpuSafe(gpuMemcpyAsync(d_screen_cut_ij_tile, screen_cut_ij_tile_h.data(), nij_tiles * sizeof(uint32_t), gpuMemcpyHostToDevice, stream));
        """)

    c.append(f"""

            // Float versions mapping
            std::vector<float> {ab}_mat_Q_local_f    = to_float_vec({ab}_mat_Q_local);
            std::vector<float> {cd}_mat_Q_f          = to_float_vec({cd}_mat_Q);
            std::vector<float> {cd}_mat_D_f          = to_float_vec({cd}_mat_D);
            std::vector<float> {ab}_pair_data_local_f= to_float_vec({ab}_pair_data_local);
            std::vector<float> {cd}_pair_data_f      = to_float_vec({cd}_pair_data);

            float *d_{cd}_mat_D_f = nullptr, *d_{cd}_mat_Q_f = nullptr, *d_{ab}_mat_Q_local_f = nullptr, *d_{cd}_pair_data_f = nullptr, *d_{ab}_pair_data_local_f = nullptr;
            gpuSafe(gpuMalloc(&d_{cd}_mat_D_f, sizeof(float) * {cd}_mat_D_f.size()));
            gpuSafe(gpuMalloc(&d_{cd}_mat_Q_f, sizeof(float) * {cd}_mat_Q_f.size()));
            gpuSafe(gpuMalloc(&d_{ab}_mat_Q_local_f, sizeof(float) * {ab}_mat_Q_local_f.size()));
            gpuSafe(gpuMalloc(&d_{cd}_pair_data_f, sizeof(float) * {cd}_pair_data_f.size()));
            gpuSafe(gpuMalloc(&d_{ab}_pair_data_local_f, sizeof(float) * {ab}_pair_data_local_f.size()));

            gpuSafe(gpuMemcpyAsync(d_{cd}_mat_D_f, {cd}_mat_D_f.data(), {cd}_mat_D_f.size() * sizeof(float), gpuMemcpyHostToDevice, stream));
            gpuSafe(gpuMemcpyAsync(d_{cd}_mat_Q_f, {cd}_mat_Q_f.data(), {cd}_mat_Q_f.size() * sizeof(float), gpuMemcpyHostToDevice, stream));
            gpuSafe(gpuMemcpyAsync(d_{ab}_mat_Q_local_f, {ab}_mat_Q_local_f.data(), {ab}_mat_Q_local_f.size() * sizeof(float), gpuMemcpyHostToDevice, stream));
            gpuSafe(gpuMemcpyAsync(d_{cd}_pair_data_f, {cd}_pair_data_f.data(), {cd}_pair_data_f.size() * sizeof(float), gpuMemcpyHostToDevice, stream));
            gpuSafe(gpuMemcpyAsync(d_{ab}_pair_data_local_f, {ab}_pair_data_local_f.data(), {ab}_pair_data_local_f.size() * sizeof(float), gpuMemcpyHostToDevice, stream));
    """)

    for p in prims:
        c.append(f"""
            std::vector<float> {p}_prim_info_f = to_float_vec({p}_prim_info);
            float* d_{p}_prim_info_f = nullptr;
            gpuSafe(gpuMalloc(&d_{p}_prim_info_f, sizeof(float) * {p}_prim_info_f.size()));
            gpuSafe(gpuMemcpyAsync(d_{p}_prim_info_f, {p}_prim_info_f.data(), {p}_prim_info_f.size() * sizeof(float), gpuMemcpyHostToDevice, stream));
        """)

    original_launches = []
    fp64_launches = []
    fp32_launches = []

    for kernel_token in kernel_tokens:
        original_launches.append(f"""            gpu::computeCoulombFock{kernel_token}<<<num_blocks, threads_per_block, 0, stream>>>(
                               d_mat_J2_ref, {prim_args_str},
                               d_mat_D2, d_{ab}_mat_Q_local, d_{cd}_mat_Q,
                               d_{ab}_first_inds_local, d_{ab}_second_inds_local, d_{ab}_pair_data_local, static_cast<uint32_t>({ab}_prim_pair_count_local),
                               d_{cd}_first_inds, d_{cd}_second_inds, d_{cd}_pair_data, static_cast<uint32_t>({cd}_prim_pair_count),
                               d_boys_func_table, d_boys_func_ft, eri_threshold);""")

        fp64_launches.append(f"""            gpu::computeCoulombFock{kernel_token}_FP64<<<num_blocks, threads_per_block, 0, stream>>>(
                               d_mat_J2_2kernels, {prim_args_str}, d_mat_D2,
                               d_{ab}_first_inds_local, d_{ab}_second_inds_local, d_{ab}_pair_data_local, static_cast<uint32_t>({ab}_prim_pair_count_local),
                               d_{cd}_first_inds, d_{cd}_second_inds, d_{cd}_pair_data, static_cast<uint32_t>({cd}_prim_pair_count),
                               d_boys_func_table, d_boys_func_ft, d_prec_cut_ij_tile);""")

        fp32_launches.append(f"""            gpu::computeCoulombFock{kernel_token}_FP32<<<num_blocks, threads_per_block, 0, stream>>>(
                               d_mat_J2_2kernels, {prim_args_f_str}, d_{cd}_mat_D_f,
                               d_{ab}_first_inds_local, d_{ab}_second_inds_local, d_{ab}_pair_data_local_f, static_cast<uint32_t>({ab}_prim_pair_count_local),
                               d_{cd}_first_inds, d_{cd}_second_inds, d_{cd}_pair_data_f, static_cast<uint32_t>({cd}_prim_pair_count),
                               d_boys_func_table_f, d_boys_func_ft_f, d_prec_cut_ij_tile, d_screen_cut_ij_tile);""")

    c.append(f"""
            // 1. Original (Baseline Reference)
{chr(10).join(original_launches)}

            // 2. FP64 Part (Two Kernels)
{chr(10).join(fp64_launches)}
            
            // 3. FP32 Part (Two Kernels)
{chr(10).join(fp32_launches)}

            std::vector<double> h_mat_J2_2kernels({ab}_prim_pair_count_local, 0.0);
            std::vector<double> h_mat_J2_ref({ab}_prim_pair_count_local, 0.0);

            gpuSafe(gpuMemcpyAsync(h_mat_J2_2kernels.data(), d_mat_J2_2kernels, {ab}_prim_pair_count_local * sizeof(double), gpuMemcpyDeviceToHost, stream));
            gpuSafe(gpuMemcpyAsync(h_mat_J2_ref.data(), d_mat_J2_ref, {ab}_prim_pair_count_local * sizeof(double), gpuMemcpyDeviceToHost, stream));

            gpuSafe(gpuStreamSynchronize(stream));

            gpuSafe(gpuFree(d_mat_J2_2kernels));
            gpuSafe(gpuFree(d_mat_J2_ref));
            gpuSafe(gpuFree(d_prec_cut_ij_tile));
            gpuSafe(gpuFree(d_screen_cut_ij_tile));
            gpuSafe(gpuFree(d_mat_D2));
            gpuSafe(gpuFree(d_{cd}_mat_D_f));
            gpuSafe(gpuFree(d_{cd}_mat_Q_f));
            gpuSafe(gpuFree(d_{ab}_mat_Q_local_f));
            gpuSafe(gpuFree(d_{cd}_pair_data_f));
            gpuSafe(gpuFree(d_{ab}_pair_data_local_f));
    """)

    for p in prims:
        c.append(f"            gpuSafe(gpuFree(d_{p}_prim_info_f));")

    if is_ddxx:
        c.append(f"""
            check_J_against_ref("{eri_upper} Two Separate Kernels (J2_2kernels vs ref)", h_mat_J2_2kernels, h_mat_J2_ref, (uint32_t){ab}_prim_pair_count_local);       
            print_cut_status_dd("{eri_upper}", prec_cut_ij_tile_h, screen_cut_ij_tile_h, (uint32_t){cd}_prim_pair_count, TILE_DIM_LARGE);
        }}
    """)
    else:
        c.append(f"""
            check_J_against_ref("{eri_upper} Two Separate Kernels (J2_2kernels vs ref)", h_mat_J2_2kernels, h_mat_J2_ref, (uint32_t){ab}_prim_pair_count_local);       
            print_cut_status("{eri_upper}", prec_cut_ij_tile_h, screen_cut_ij_tile_h, (uint32_t){cd}_prim_pair_count, TILE_DIM);
        }}
    """)

    return "\n".join(c)


if __name__ == "__main__":
    angmoms = 'spd'
    ab_pairs = []
    for i, a in enumerate(angmoms):
        for b in angmoms[i:]:
            ab_pairs.append(a + b)
    
    cd_pairs = list(ab_pairs)
    ab_pairs = list(cd_pairs)
    
    with open('test_host_driver_clean.cpp', 'w') as f:
        f.write(generate_cpp_helpers())
        f.write("\n\n")

        for ab in ab_pairs:
            for cd in cd_pairs:
                eri_name = (ab + cd).upper()
                f.write(f"// ======= HOST DISPATCHER FOR {eri_name} =======\n")
                f.write(generate_host_driver_code(eri_name))
                f.write("\n\n")

    print("Generated ultra-clean Host drivers (Baseline, FP64, FP32) in 'test_host_driver_clean.cpp'!")
