import os

def generate_header_from_cu(cu_filename, h_filename):
    if not os.path.exists(cu_filename):
        print(f"[ERROR] File not found: {cu_filename}. Please make sure it is in the same directory as this script.")
        return

    with open(cu_filename, 'r') as f:
        lines = f.readlines()
    
    signatures = []
    in_sig = False
    current_sig = []
    
    for line in lines:
        stripped = line.strip()
        
        # Match kernel function name
        if stripped.startswith('computeCoulombFock') and '(' in stripped:
            in_sig = True
            # ====== Modify here: explicitly add launch bounds macro ======
            current_sig = ['__global__ void __launch_bounds__(TILE_SIZE_J)\n' + line.rstrip()]
            
            if ')' in stripped:
                signatures.append('\n'.join(current_sig) + ';')
                in_sig = False
            continue
            
        if in_sig:
            current_sig.append(line.rstrip())
            if ')' in stripped:
                signatures.append('\n'.join(current_sig) + ';')
                in_sig = False

    with open(h_filename, 'w') as f:
        f.write("#pragma once\n")
        f.write("#include <cstdint>\n\n")
        f.write("namespace gpu {\n\n")
        
        for sig in signatures:
            f.write(sig + "\n\n")
            
        f.write("} // namespace gpu\n")

    print(f"[INFO] Extracted {len(signatures)} kernel declarations from {cu_filename}")
    print(f"[INFO] Generated header file: {h_filename}")

if __name__ == "__main__":
    input_cu = 'test_coulomb_sp_d.cu'
    output_h = 'test_coulomb_sp_d.h'
    generate_header_from_cu(input_cu, output_h)