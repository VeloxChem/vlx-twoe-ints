import os

def generate_header_from_cu(cu_filename, h_filename):
    if not os.path.exists(cu_filename):
        print(f"Error: 找不到文件 {cu_filename}！请确保它和本脚本在同一目录下。")
        return

    with open(cu_filename, 'r') as f:
        lines = f.readlines()
    
    signatures = []
    in_sig = False
    current_sig = []
    
    for line in lines:
        stripped = line.strip()
        
        # 匹配函数名
        if stripped.startswith('computeCoulombFock') and '(' in stripped:
            in_sig = True
            # ====== 修改这里：精确补全 Launch Bounds 宏 ======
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
        
    print(f"🎉 成功从 {cu_filename} 提取了 {len(signatures)} 个 Kernel 声明！")
    print(f"✅ 头文件已生成: {h_filename}")

if __name__ == "__main__":
    input_cu = 'test_coulomb_sp.cu'
    output_h = 'test_coulomb_sp.h'
    generate_header_from_cu(input_cu, output_h)