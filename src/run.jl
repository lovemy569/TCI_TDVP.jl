using TCI_TDVP
using HDF5
using Plots
using Dates

# ==== 参数设置 ====
r            = 1                 # 圈数 (1圈 → 3×3 共9个自旋)
Jx, Jy, Jz   = 1.0, 1.0, 1.0     # 环境自旋 XXZ 耦合
Cx, Cy, Cz   = 1.0, 1.0, 1.0     # 中心-环境 耦合
val_odd      = -2.5              # 环境奇数站点外场
val_even     = +2.5              # 环境偶数站点外场
W            = 0.0
h_center     = 10.0              # 中心自旋外场
dt           = 0.005             # 时间步长
ttot         = 1.0               # 总演化时间
center_state = "X+"              # 中心自旋初态
env_state    = "Néel_state"      # 环境初态

# ==== 模块开关：是否运行 grid 模块 ====
const rungrid = true
const save_data = true
const do_plot = true

results = Dict{Symbol,Any}()

if rungrid
    results[:grid] = grid.run_ArrayGrid(
        r,
        Jx, Jy, Jz,
        Cx, Cy, Cz,
        val_odd, val_even, h_center,
        W,
        dt, ttot;
        center_state = center_state,
        env_state    = env_state
    )
end

# ==== 保存数据至 HDF5 ====
if save_data && !isempty(results)
    folder = joinpath(@__DIR__, "..", "data", Dates.format(now(), "yyyymmdd_HHMMSS"))
    mkpath(folder)
    h5open(joinpath(folder, "grid_data.h5"), "w") do f
        f["times"] = results[:grid][1]
        _, Sx, Sy, Sz, imb, Sz_env, ent, coh = results[:grid]
        f["Sx_grid"]        = Sx
        f["Sy_grid"]        = Sy
        f["Sz_grid"]        = Sz
        f["imbalance_grid"] = imb
        f["arraySz_grid"]   = Sz_env
        f["entropy_grid"]   = ent
        f["coherence_grid"] = coh
    end
    println("✅ 数据已保存到：", folder)
end

# ==== 绘图：中心自旋和纠缠熵等随时间变化 ====
if do_plot && !isempty(results)
    times = results[:grid][1]
    _, Sx, Sy, Sz, imb, _, ent, coh = results[:grid]

    p1 = plot(times, Sx; label="⟨Sx⟩", lw=2)
    plot!(times, Sy; label="⟨Sy⟩", lw=2)
    plot!(times, Sz; label="⟨Sz⟩", lw=2)
    savefig(joinpath(folder, "pauli_curves.png"))

    p2 = plot(times, imb; label="Imbalance", lw=2)
    savefig(joinpath(folder, "imbalance.png"))

    p3 = plot(times, ent; label="SvN Entropy", lw=2)
    savefig(joinpath(folder, "entropy.png"))

    p4 = plot(times, coh; label="Coherence", lw=2)
    savefig(joinpath(folder, "coherence.png"))

    println("✅ 绘图已保存到：", folder)
end
