module CentralSpinITensor

using ITensors, ITensorMPS
using Random
using ProgressMeter
using LinearAlgebra

export run_itensor_tdvp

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

# 初始态生成器
function create_initial_state_function(N::Int, center_state::String, chain_state::String)
    return n -> n == N+1 ? center_state : (
        chain_state == "Néel_state" ? (isodd(n) ? "Up" : "Dn") :
        chain_state == "all_up"    ? "Up" :
        chain_state == "all_dn"    ? "Dn" :
        chain_state == "all_x+"    ? "X+" :
        chain_state == "all_x-"    ? "X-" :
        error("Invalid chain initial state"))
end

"""
run_itensor_tdvp(N, Jx, Jy, Jz, Cx, Cy, Cz, Ω, F, W, α, τ, ttot, center_state, chain_state;
                 periodic=false)

返回：
  times            —— 时间点数组
  Sx_central       —— 中心自旋 <σˣ> 随时间演化
  Sy_central       —— 中心自旋 <σʸ> 随时间演化
  Sz_central       —— 中心自旋 <σᶻ> 随时间演化
  imbalance        —— 链上自旋 imbalance I(t)
  Sz_chain         —— 链上每个自旋 <σᶻᵢ> 的二维数组 (time × site)
  ent_entropy      —— 中心自旋纠缠熵 SvN(t)
  coherence        —— 中心自旋相干性 C(t)
"""
function run_itensor_tdvp(N::Int,
                          Jx::Real, Jy::Real, Jz::Real,
                          Cx::Real, Cy::Real, Cz::Real,
                          Ω::Real, F::Real, W::Real,
                          α::Real,
                          τ::Real, ttot::Real,
                          center_state::String, chain_state::String;
                          periodic::Bool = false)

    # 1) 站点 & 随机场
    sites = siteinds("S=1/2", N+1)
    h     = rand([-W, W], N)

    # 2) 构造 Hamiltonian
    ampo = AutoMPO()
    # 链内 XXZ
    for j in 1:N-1
        add!(ampo, Jx, "Sx", j,   "Sx", j+1)
        add!(ampo, Jy, "Sy", j,   "Sy", j+1)
        add!(ampo, Jz, "Sz", j,   "Sz", j+1)
    end
    if periodic
        add!(ampo, Jx, "Sx", N, "Sx", 1)
        add!(ampo, Jy, "Sy", N, "Sy", 1)
        add!(ampo, Jz, "Sz", N, "Sz", 1)
    end
    # 链上外场
    for j in 1:N
        field_j = -F*j + α*j^2/N^2 + h[j]
        add!(ampo, field_j, "Sz", j)
    end
    # 链-中心 耦合
    for j in 1:N
        add!(ampo, Cx, "Sx", j,   "Sx", N+1)
        add!(ampo, Cy, "Sy", j,   "Sy", N+1)
        add!(ampo, Cz, "Sz", j,   "Sz", N+1)
    end
    # 中心自旋 Ωσᶻ
    add!(ampo, Ω, "Sz", N+1)

    H_mpo = MPO(ampo, sites)

    # 3) 初始 MPS
    f0  = create_initial_state_function(N, center_state, chain_state)
    psi = productMPS(ComplexF64, sites, [f0(i) for i in 1:N+1])

    # 4) 预分配
    nsteps       = Int(round(ttot/τ))
    times        = collect(0.0:τ:ttot)
    Sx_central   = zeros(Float64, length(times))
    Sy_central   = similar(Sx_central)
    Sz_central   = similar(Sx_central)
    Sz_chain     = zeros(Float64, length(times), N)
    imbalance    = zeros(Float64, length(times))
    ent_entropy  = zeros(Float64, length(times))
    coherence    = zeros(Float64, length(times))

    # 初始测量
    Sx_central[1]   = expect(complex(psi), "Sx"; sites = N+1)
    Sy_central[1]   = expect(complex(psi), "Sy"; sites = N+1)
    Sz_central[1]   = expect(complex(psi), "Sz"; sites = N+1)
    for j in 1:N
        Sz_chain[1, j] = expect(complex(psi), "Sz"; sites = j)
    end
    occ = Sz_chain[1, 1:N] .+ 0.5              # 每个格点的↑占据数 p_j = ⟨Sz_j⟩+0.5
    N_e = sum(occ[2:2:N])                      # 偶数格点占据数之和
    N_o = sum(occ[1:2:N])                      # 奇数格点占据数之和
    imbalance[1] = (N_o - N_e) / (N_o + N_e)    # -(N_e-N_o)/(N_e+N_o)
    ent_entropy[1]   = entropy_von_neumann(psi, N)
    coherence[1]     = sqrt(Sx_central[1]^2 + Sy_central[1]^2)

    # 5) TDVP 演化 + 测量
    @showprogress for step in 1:nsteps
        psi = tdvp(H_mpo, -1im*τ, psi;
                   nsteps=1,
                #    cutoff=1e-9,
                   maxdim=256,
                   order=2)
        i = step + 1

        Sx_central[i]   = expect(complex(psi), "Sx"; sites = N+1)
        Sy_central[i]   = expect(complex(psi), "Sy"; sites = N+1)
        Sz_central[i]   = expect(complex(psi), "Sz"; sites = N+1)

        for j in 1:N
            Sz_chain[i, j] = expect(complex(psi), "Sz"; sites = j)
        end
        occ = Sz_chain[i, 1:N] .+ 0.5
        N_e = sum(occ[2:2:N])
        N_o = sum(occ[1:2:N])
        imbalance[i] = (N_o - N_e) / (N_o + N_e)
        ent_entropy[i]   = entropy_von_neumann(psi, N)
        coherence[i]     = sqrt(Sx_central[i]^2 + Sy_central[i]^2)
    end

    return times,
           Sx_central, Sy_central, Sz_central,
           imbalance, Sz_chain,
           ent_entropy, coherence
end

end # module CentalSpinITensor
