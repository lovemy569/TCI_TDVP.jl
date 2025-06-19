using TCI_TDVP
using HDF5
using Plots
using Dates

# ==== 参数 ====
N            = 20
Jx, Jy, Jz   = 1.0, 1.0, 1.0
Cx, Cy, Cz   = 0.5, 0.5, 0.5
Ω            = 25.0
F            = 5.0
W            = 0.0
α            = 1.0
τ            = 1.0
ttot         = 1000
center_state = "X+"
chain_state  = "Néel_state"
periodic     = true

# ==== 模块开关：设置为 true/false 控制是否运行对应模块 ====
const runtci   = false
const runit    = true
const runtebd  = false
const save_data = true
const do_plot   = true

# ==== 运行各个模块 ====
# 存放结果的字典
results = Dict{Symbol,Any}()

if runtci
    results[:tci] = TCI_TDVP.run_tci(
        N, Jx, Jy, Jz, Cx, Cy, Cz,
        Ω, F, W, α, τ, ttot,
        center_state, chain_state;
        periodic = periodic
    )
end

if runit
    results[:it] = TCI_TDVP.run_itensor(
        N, Jx, Jy, Jz, Cx, Cy, Cz,
        Ω, F, W, α, τ, ttot,
        center_state, chain_state;
        periodic = periodic
    )
end

if runtebd
    results[:tebd] = TCI_TDVP.run_TEBD(
        N, Jx, Jy, Jz, Cx, Cy, Cz,
        Ω, F, W, α, τ, ttot,
        center_state, chain_state;
        periodic = periodic
    )
end

# ==== 保存数据 ====
if save_data
    folder = joinpath(@__DIR__, "..", "data", Dates.format(now(), "yyyymmdd_HHMMSS"))
    mkpath(folder)
    h5open(joinpath(folder, "Central.h5"), "w") do f
        f["times"] = results[first(keys(results))][1]  # times 相同，取任一模块的 times

        for (key, data) in results
            _, Sx, Sy, Sz, imb, Sz_chain, S_ent, coh = data
            f["Sx_$(key)"]           = Sx
            f["Sy_$(key)"]           = Sy
            f["Sz_$(key)"]           = Sz
            f["imbalance_$(key)"]    = imb
            f["chainSz_$(key)"]      = Sz_chain
            f["entropy_$(key)"]      = S_ent
            f["coherence_$(key)"]    = coh
        end
    end
    println("✅ 数据已保存到：", folder)
end

# ==== 绘图：所有模块比较 ====
if do_plot
    times = results[first(keys(results))][1]

    # 中心自旋 Pauli 分量
    p1 = plot()
    for (key, data) in results
        _, Sx, Sy, Sz, _, _, _, _ = data
        style = key == :tci ? :solid : key == :it ? :dash : :dot
        plot!(times, Sx; label="$(uppercase(string(key))) ⟨Sx⟩", ls=style, lw=2)
        plot!(times, Sy; label="$(uppercase(string(key))) ⟨Sy⟩", ls=style, lw=2)
        plot!(times, Sz; label="$(uppercase(string(key))) ⟨Sz⟩", ls=style, lw=2)
    end
    display(p1)
    savefig(joinpath(folder, "pauli_curves.png"))

    # imbalance
    p2 = plot()
    for (key, data) in results
        imb = data[5]
        style = key == :tci ? :solid : key == :it ? :dash : :dot
        plot!(times, imb; label="$(uppercase(string(key))) Imbalance", ls=style, lw=2)
    end
    display(p2)
    savefig(joinpath(folder, "imbalance.png"))

    # 纠缠熵
    p3 = plot()
    for (key, data) in results
        S_ent = data[7]
        style = key == :tci ? :solid : key == :it ? :dash : :dot
        plot!(times, S_ent; label="$(uppercase(string(key))) SvN", ls=style, lw=2)
    end
    display(p3)
    savefig(joinpath(folder, "entropy.png"))

    # 相干性
    p4 = plot()
    for (key, data) in results
        coh = data[8]
        style = key == :tci ? :solid : key == :it ? :dash : :dot
        plot!(times, coh; label="$(uppercase(string(key))) Coherence", ls=style, lw=2)
    end
    display(p4)
    savefig(joinpath(folder, "coherence.png"))
end
