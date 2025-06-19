using ITensors
using TensorCrossInterpolation; const TCI = TensorCrossInterpolation
using TCIITensorConversion
using Plots

# ================================================
# Haldane–Shastry 模型 MPO 构造与基态求解脚本
#  —— 已修改：更高精度 DMRG，中央关联测量，关联衰减图
# ================================================

# 1) 参数定义
const N       = 50         # 自旋链长度
const J       = 1.0        # 耦合常数
const tol     = 1e-10      # 交叉插值与 DMRG 截断容差
const maxdim  = 256        # DMRG 最大张量秩
const nSweeps = 5         # DMRG 迭代轮数

# 2) 定义 H_val：标准规范化 Haldane–Shastry 长程耦合
function H_val(idx::Vector{Int})
    nonid = findall(!=(1), idx)
    if length(nonid)==2
        i,j = nonid; ai,aj = idx[i], idx[j]
        if i ≤ N && j ≤ N
            # 周期距离 = min(|i-j|, N-|i-j|)
            dist = mod(j - i, N)
            dist = dist > N÷2 ? N - dist : dist
            # 规范化耦合：π²J / [N² sin²(π dist/N)]
            coupling = π^2 * J / (N^2 * sin(pi*dist/N)^2)
            # XXZ 等价：Jx=Jy=Jz=coupling
            Jx, Jy, Jz = coupling, coupling, coupling

            coeff = 0.0
            # S⁺S⁻ + S⁻S⁺
            if (ai==2 && aj==3) || (ai==3 && aj==2)
                coeff += (Jx/4 + Jy/4)
            end
            # SzSz
            if ai==4 && aj==4
                coeff += Jz
            end
            return coeff
        end
    end
    return 0.0
end

# 3) TCI.crossinterpolate2 → MPO，捕获并输出 ranks 与 errors
localdims = fill(4, N)
pivot     = ones(Int, N); pivot[1]=2; pivot[2]=3

ttci, ranks, errors = TCI.crossinterpolate2(
  Float64, H_val, localdims, [pivot];
  tolerance = tol
)
println("====== TCI 输出 ======")
println("ranks  = ", ranks)
println("errors = ", errors)

H_tci_mpo = MPO(TCI.TensorTrain(ttci))

# 4) 单腿→双腿映射为 Spin-1/2 MPO
p_inds = [siteinds(H_tci_mpo)[j][1] for j in 1:N]
sites   = siteinds("S=1/2", N)

function op2spin(p, s)
    sp = prime(s)
    T = ITensor(Float64, p, s, sp)
    # 单位映射
    T[p=>1, s=>1, sp=>1] = 1.0
    T[p=>1, s=>2, sp=>2] = 1.0
    # S⁺ 映射
    T[p=>2, s=>1, sp=>2] = 1.0
    # S⁻ 映射
    T[p=>3, s=>2, sp=>1] = 1.0
    # Sz 映射
    T[p=>4, s=>1, sp=>1] = 0.5
    T[p=>4, s=>2, sp=>2] = -0.5
    return T
end

H_hs_mpo = MPO([H_tci_mpo[j] * op2spin(p_inds[j], sites[j]) for j in 1:N])

# 5) DMRG 求基态（更高精度）
sweeps = Sweeps(nSweeps)
setmaxdim!(sweeps, maxdim)
setcutoff!(sweeps, tol)

psi0   = randomMPS(sites, 2)
energy, psi = dmrg(H_hs_mpo, psi0, sweeps)
println("基态能量 E0_num  = ", energy)

# 6) 精确基态能量
E0_exact = -π^2 * J * (N^2 - 1) / (24 * N)
println("精确基态能量 E0_exact = ", E0_exact)

# 7) 中央 Sz–Sz 关联
i0 = N ÷ 2
j0 = i0 + 1
C = correlation_matrix(psi, "Sz", "Sz")
corr_center_num   = C[i0, j0]
corr_center_exact = (-1)^(j0 - i0) / (12 * N * sin(pi*(j0 - i0)/N)^2)
println("中心关联 <Sz$i0 Sz$j0>（数值） = ", corr_center_num)
println("中心关联 <Sz$i0 Sz$j0>（精确） = ", corr_center_exact)

# 8) 绘图

# 8.1 绘制 TCI errors
p1 = plot(errors,
          title="TCI Errors",
          xlabel="Component Index",
          ylabel="Error")
display(p1)

# 8.2 绘制 Sz–Sz correlation vs distance
dmax  = 10
dlist = 1:dmax
corr_num   = [C[i0, i0+d] for d in dlist]
corr_exact = [(-1)^d/(12 * N * sin(pi*d/N)^2) for d in dlist]

p2 = plot(dlist, corr_num,
          label="numeric",
          xlabel="distance d",
          ylabel="⟨Szₙ Szₙ₊d⟩",
          title="Sz–Sz Correlation vs Distance")
plot!(p2, dlist, corr_exact,
      linestyle=:dash,
      label="exact")
display(p2)
