using TCI_TDVP
using HDF5
using Plots
using Dates

# ==== 参数设置 ====
r            = 1                 # 圈数 (1圈→9自旋)
Jx, Jy, Jz   = 1.0, 1.0, 1.0     # 环境自旋 XXZ 耦合
Cx, Cy, Cz   = 1.0, 1.0, 1.0     # 中心-环境 耦合
val_odd      = -2.5              # 环境奇数站点外场
val_even     = +2.5              # 环境偶数站点外场
W            = 0.0
h_center     = 10.0              # 中心自旋外场
dt           = 0.005              # 时间步长
ttot         = 1.0               # 总演化时间
center_state = "X+"              # 中心自旋初态
env_state    = "Néel_state"      # 环境初态

# ==== 模块开关：设置为 true/false 控制是否运行对应模块 ====
const runtci   = true
const runit    = true
const save_data= true
const do_plot  = true

# ==== 运行各模块并收集结果 ====  
# 假设 run_ArrayTCI/run_ArrayITensor 返回：
#   (times, Sx, Sy, Sz, imbalance, Sz_env, ent_entropy, coherence)
results = Dict{Symbol,Any}()

if runtci
    results[:tci] = TCI_TDVP.run_ArrayTCI(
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

if runit
    results[:it] = TCI_TDVP.run_ArrayITensor(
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

# ==== 保存数据 ====
if save_data && !isempty(results)
    folder = joinpath(@__DIR__, "..", "data", Dates.format(now(), "yyyymmdd_HHMMSS"))
    mkpath(folder)
    h5open(joinpath(folder, "Array.h5"), "w") do f
        # times 相同，取第一个结果的 times
        f["times"] = results[first(keys(results))][1]
        for (key, data) in results
            # 按实际返回顺序解包
            _, Sx, Sy, Sz, imb, Sz_env, ent, coh = data
            f["Sx_$(key)"]        = Sx
            f["Sy_$(key)"]        = Sy
            f["Sz_$(key)"]        = Sz
            f["imbalance_$(key)"] = imb
            f["arraySz_$(key)"]    = Sz_env
            f["entropy_$(key)"]   = ent
            f["coherence_$(key)"] = coh
        end
    end
    println("✅ 数据已保存到：", folder)
end

# ==== 绘图：比较所有模块 ====
if do_plot && !isempty(results)
    times = results[first(keys(results))][1]

    # —— 中心自旋 Pauli 分量 —— 
    p1 = plot()
    for (key, data) in results
        _, Sx, Sy, Sz, _, _, _, _ = data
        style = key == :tci ? :solid : :dash
        plot!(times, Sx; label="$(uppercase(string(key))) ⟨Sx⟩", ls=style, lw=2)
        plot!(times, Sy; label="$(uppercase(string(key))) ⟨Sy⟩", ls=style, lw=2)
        plot!(times, Sz; label="$(uppercase(string(key))) ⟨Sz⟩", ls=style, lw=2)
    end
    display(p1)
    savefig(joinpath(folder, "pauli_curves.png"))

    # —— imbalance —— 
    p2 = plot()
    for (key, data) in results
        imb = data[5]   # 第5项才是不平衡度向量
        style = key == :tci ? :solid : :dash
        plot!(times, imb; label="$(uppercase(string(key))) Imbalance", ls=style, lw=2)
    end
    display(p2)
    savefig(joinpath(folder, "imbalance.png"))

    # —— 纠缠熵 —— 
    p3 = plot()
    for (key, data) in results
        ent = data[7]   # 第7项是 ent_entropy
        style = key == :tci ? :solid : :dash
        plot!(times, ent; label="$(uppercase(string(key))) SvN", ls=style, lw=2)
    end
    display(p3)
    savefig(joinpath(folder, "entropy.png"))

    # —— 相干性 —— 
    p4 = plot()
    for (key, data) in results
        coh = data[8]   # 第8项是 coherence
        style = key == :tci ? :solid : :dash
        plot!(times, coh; label="$(uppercase(string(key))) Coherence", ls=style, lw=2)
    end
    display(p4)
    savefig(joinpath(folder, "coherence.png"))
end
