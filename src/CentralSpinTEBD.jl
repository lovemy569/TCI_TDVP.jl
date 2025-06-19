module CentralSpinTEBD

using ITensors, ITensorMPS
using Random, ProgressMeter, LinearAlgebra

export run_itensor_tebd

#————————————————————————————————————————————————————#
# 纠缠熵测量（von Neumann）
#————————————————————————————————————————————————————#
function entropy_von_neumann(psi, n)
    orthogonalize!(psi, n)  # Orthogonalize psi at site n
    if n == 1
        _, S = svd(psi[n], (siteinds(psi, n),))  # Perform SVD and get singular values
    else
        _, S = svd(psi[n], (linkind(psi, n - 1), siteinds(psi, n)); cutoff=1e-18, alg="qr_iteration")  # Perform SVD and get singular values
    end
    SvN = 0.00
    for n in 1:dim(S, 1)
        p = S[n, n]^2
        SvN -= p * log(p)
    end
    return SvN  # Return entanglement entropy
end

#————————————————————————————————————————————————————#
# 初始态生成器
#————————————————————————————————————————————————————#
function create_initial_state_function(N::Int, center_state::String, chain_state::String)
    return n -> n == N+1 ? center_state : (
        chain_state == "Néel_state" ? (isodd(n) ? "Up" : "Dn") :
        chain_state == "all_up"    ? "Up" :
        chain_state == "all_dn"    ? "Dn" :
        chain_state == "all_x+"    ? "X+" :
        chain_state == "all_x-"    ? "X-" :
        error("Invalid chain initial state"))
end

#————————————————————————————————————————————————————#
# 主函数：二阶 TEBD 演化
#————————————————————————————————————————————————————#
"""
run_itensor_tebd(N, Jx, Jy, Jz, Cx, Cy, Cz, Ω, F, W, α, τ, ttot,
                 center_state, chain_state; periodic=false)

对 “中心自旋 + XXZ 链 + 随机 & 非均匀场 + 链-中心静态耦合 + 中心场 Ωσᶻ” 模型
使用二阶 Strang TEBD 演化。返回：

  times            —— 时间点数组 (0:τ:ttot)
  Sx_central       —— 中心自旋 <σˣ> 随时间演化
  Sy_central       —— 中心自旋 <σʸ> 随时间演化
  Sz_central       —— 中心自旋 <σᶻ> 随时间演化
  imbalance        —— 链上自旋 imbalance I(t)
  Sz_chain         —— 链上每个自旋 <σᶻᵢ> 的二维数组 (time × site)
  ent_entropy      —— 中心自旋纠缠熵 SvN(t)
  coherence        —— 中心自旋相干性 C(t)
"""
function run_itensor_tebd(N::Int,
                          Jx::Real, Jy::Real, Jz::Real,
                          Cx::Real, Cy::Real, Cz::Real,
                          Ω::Real, F::Real, W::Real,
                          α::Real,
                          τ::Real, ttot::Real,
                          center_state::String, chain_state::String;
                          periodic::Bool = false)

    # 1) 站点 & 随机场
    sites = siteinds("S=1/2", N+1)
    h = rand([-W, W], N)

    # 2) 预生成各类门
    # — H₁: 单体场 + 中心场 Ωσᶻ
    H1_half = ITensor[]
    H1_full = ITensor[]
    for j in 1:N
        field_j = -F*j + α*j^2/N^2 + h[j]
        push!(H1_half, exp(-1im*(τ/2)*field_j * op("Sz", sites[j])))
        push!(H1_full, exp(-1im*τ*field_j * op("Sz", sites[j])))
    end
    push!(H1_half, exp(-1im*(τ/2)*Ω * op("Sz", sites[N+1])))
    push!(H1_full, exp(-1im*τ*Ω * op("Sz", sites[N+1])))

    # — H₂₁: 链内 XXZ 交换耦合，分奇/偶键
    odd_half, odd_full = ITensor[], ITensor[]
    even_half, even_full = ITensor[], ITensor[]
    next_site = periodic ? [mod(j, N)+1 for j in 1:N] : [j+1 for j in 1:N-1]
    for j in 1:(periodic ? N : N-1)
        s1, s2 = sites[j], sites[next_site[j]]
        hj = Jx*op("Sx",s1)*op("Sx",s2) +
             Jy*op("Sy",s1)*op("Sy",s2) +
             Jz*op("Sz",s1)*op("Sz",s2)
        push!(isodd(j) ? odd_half : even_half, exp(-1im*(τ/2)*hj))
        push!(isodd(j) ? odd_full : even_full, exp(-1im*τ*hj))
    end

    # — H₂₂: 链-中心 静态耦合
    center_half, center_full = ITensor[], ITensor[]
    center = sites[N+1]
    for j in 1:N
        s_j = sites[j]
        hjc = Cx*op("Sx",s_j)*op("Sx",center) +
              Cy*op("Sy",s_j)*op("Sy",center) +
              Cz*op("Sz",s_j)*op("Sz",center)
        push!(center_half, exp(-1im*(τ/2)*hjc))
        push!(center_full, exp(-1im*τ*hjc))
    end

    # 3) 初始 MPS
    f0  = create_initial_state_function(N, center_state, chain_state)
    psi = productMPS(ComplexF64, sites, [f0(i) for i in 1:N+1])

    # 4) 预分配结果
    nsteps      = Int(round(ttot/τ))
    times       = collect(0.0:τ:ttot)
    Sx_central  = zeros(Float64, nsteps+1)
    Sy_central  = similar(Sx_central)
    Sz_central  = similar(Sx_central)
    Sz_chain    = zeros(Float64, nsteps+1, N)
    imbalance   = zeros(Float64, nsteps+1)
    ent_entropy = zeros(Float64, nsteps+1)
    coherence   = zeros(Float64, nsteps+1)

    # 5) 初始测量
    Sx_central[1]  = expect(complex(psi),"Sx";  sites=N+1)
    Sy_central[1]  = expect(complex(psi),"Sy";  sites=N+1)
    Sz_central[1]  = expect(complex(psi),"Sz";  sites=N+1)
    for j in 1:N
        Sz_chain[1,j] = expect(complex(psi),"Sz"; sites=j)
    end
    occ = Sz_chain[1, 1:N] .+ 0.5              # 每个格点的↑占据数 p_j = ⟨Sz_j⟩+0.5
    N_e = sum(occ[2:2:N])                      # 偶数格点占据数之和
    N_o = sum(occ[1:2:N])                      # 奇数格点占据数之和
    imbalance[1] = (N_o - N_e) / (N_o + N_e)    # -(N_e-N_o)/(N_e+N_o)
    ent_entropy[1]  = entropy_von_neumann(psi, N)
    coherence[1]    = sqrt(Sx_central[1]^2 + Sy_central[1]^2)

    # 6) TEBD 演化循环
    @showprogress for step in 1:nsteps
        # 6.1 半步 H₁
        for g in H1_half
            psi = apply(g, psi; cutoff=1e-9)
        end

        # 6.2 H₂ 链耦合 奇/偶/中心——二阶 Strang
        # 链-链耦合：奇键 τ/2 → 偶键 τ → 奇键 τ/2
        for g in odd_half;  psi = apply(g, psi; cutoff=1e-9); end
        for g in even_full; psi = apply(g, psi; cutoff=1e-9); end
        for g in odd_half;  psi = apply(g, psi; cutoff=1e-9); end
        # 链-中心耦合：整步 τ
        for g in center_full; psi = apply(g, psi; cutoff=1e-9); end

        # 6.3 半步 H₁
        for g in H1_half
            psi = apply(g, psi; cutoff=1e-9)
        end

        normalize!(psi)

        # 6.4 测量
        i = step + 1
        Sx_central[i]  = expect(complex(psi),"Sx";  sites=N+1)
        Sy_central[i]  = expect(complex(psi),"Sy";  sites=N+1)
        Sz_central[i]  = expect(complex(psi),"Sz";  sites=N+1)
        for j in 1:N
            Sz_chain[i,j] = expect(complex(psi),"Sz"; sites=j)
        end
        occ = Sz_chain[i, 1:N] .+ 0.5
        N_e = sum(occ[2:2:N])
        N_o = sum(occ[1:2:N])
        imbalance[i] = (N_o - N_e) / (N_o + N_e)
        ent_entropy[i]  = entropy_von_neumann(psi, N)
        coherence[i]    = sqrt(Sx_central[i]^2 + Sy_central[i]^2)
    end

    return times,
           Sx_central, Sy_central, Sz_central,
           imbalance, Sz_chain,
           ent_entropy, coherence
end

end # module
