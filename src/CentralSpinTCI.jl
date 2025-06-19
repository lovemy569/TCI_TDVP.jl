module CentralSpinTCI

using TensorCrossInterpolation; const TCI = TensorCrossInterpolation
using TCIITensorConversion
using ITensors, ITensorMPS
using Random
using ProgressMeter
using LinearAlgebra

export run_simulation

# —————————————————— 计算中心自旋与链之间的 von Neumann 纠缠熵 ——————————————————
function entropy_von_neumann(psi, n)
    orthogonalize!(psi, n)
    if n == 1
        _, S = svd(psi[n], (siteinds(psi, n),))
    else
        _, S = svd(psi[n],
                   (linkind(psi, n - 1), siteinds(psi, n));
                   cutoff=1e-18, alg="qr_iteration")
    end
    SvN = 0.0
    for k in 1:dim(S, 1)
        p = S[k, k]^2
        SvN -= p * log(p)
    end
    return SvN
end

# —————————————————— 初态函数 ——————————————————
function create_initial_state_function(N::Int, center_state::String, chain_state::String)
    return n -> begin
        if n == N+1
            return center_state
        else
            return chain_state == "Néel_state" ? (isodd(n) ? "Up" : "Dn") :
                   chain_state == "all_up"    ? "Up" :
                   chain_state == "all_dn"    ? "Dn" :
                   chain_state == "all_x+"    ? "X+" :
                   chain_state == "all_x-"    ? "X-" :
                   error("Invalid chain initial state")
        end
    end
end

# —————————————————— TCI+TDVP 主函数 ——————————————————
"""
    run_simulation(N, Jx, Jy, Jz,
                   Cx, Cy, Cz,
                   Ω, F, W,
                   α,
                   τ, ttot,
                   center_state, chain_state;
                   periodic=false)

使用 TCI 构造的 MPO + TDVP 演化，“中心自旋+XXZ链+随机+非均匀场+Ωσ_z”模型。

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
function run_simulation(N::Int,
                        Jx::Real, Jy::Real, Jz::Real,
                        Cx::Real, Cy::Real, Cz::Real,
                        Ω::Real, F::Real, W::Real,
                        α::Real,
                        τ::Real, ttot::Real,
                        center_state::String, chain_state::String;
                        periodic::Bool = false)

    # 1) 随机场
    h = rand([-W, W], N)

    # 2) 定义 Hamiltonian 张量元 H_val
    function H_val(idx::Vector{Int})
      nonid = findall(!=(1), idx)
      if length(nonid)==2
          i,j = nonid; ai,aj = idx[i], idx[j]
          # 链内 XXZ
          if i≤N && j≤N &&
             (periodic ? (mod(i-j,N) in (1,N-1)) : abs(i-j)==1)
              coeff = 0.0
              if ai==2&&aj==2 coeff += Jx/4 - Jy/4 end
              if ai==3&&aj==3 coeff += Jx/4 - Jy/4 end
              if (ai==2&&aj==3)||(ai==3&&aj==2) coeff += Jx/4 + Jy/4 end
              if ai==4&&aj==4 coeff += Jz end
              return coeff
          end
          # 链-中心 静态耦合
          if (i==N+1&&j≤N)||(j==N+1&&i≤N)
              coeff = 0.0
              if ai==2&&aj==2 coeff += Cx/4 - Cy/4 end
              if ai==3&&aj==3 coeff += Cx/4 - Cy/4 end
              if (ai==2&&aj==3)||(ai==3&&aj==2) coeff += Cx/4 + Cy/4 end
              if ai==4&&aj==4 coeff += Cz end
              return coeff
          end
      end
      # 单体场项
      if length(nonid)==1
          i = nonid[1]
          if idx[i]==4
              if i≤N
                  return -F*i + α*i^2/N^2 + h[i]
              elseif i==N+1
                  return Ω
              end
          end
      end
      return 0.0
    end

    # 3) TCI crossinterpolate → MPO
    localdims = fill(4, N+1)
    pivot = ones(Int, N+1); pivot[1]=2; pivot[2]=3
    ttci, _, _ = TCI.crossinterpolate2(Float64, H_val, localdims, [pivot]; tolerance=1e-9)
    H_tci_mpo = MPO(TCI.TensorTrain(ttci))

    # 4) 单腿→双腿 转为 Spin MPO
    p_inds = [sp[1] for sp in siteinds(H_tci_mpo)]
    sites  = siteinds("S=1/2", N+1)
    function op2spin(p,s)
        sp = prime(s)
        T  = ITensor(Float64, p, s, sp)
        T[p=>1,s=>1,sp=>1] = 1.0; T[p=>1,s=>2,sp=>2] = 1.0
        T[p=>2,s=>1,sp=>2] = 1.0
        T[p=>3,s=>2,sp=>1] = 1.0
        T[p=>4,s=>1,sp=>1] = 0.5; T[p=>4,s=>2,sp=>2] = -0.5
        return T
    end
    H_tci_spin = MPO([H_tci_mpo[j]*op2spin(p_inds[j],sites[j]) for j in 1:N+1])

    # 5) 初态 MPS
    f0  = create_initial_state_function(N, center_state, chain_state)
    psi = productMPS(ComplexF64, sites, [f0(i) for i in 1:N+1])

    # 6) 预分配观测数组
    nsteps        = Int(round(ttot/τ))
    times         = collect(0.0:τ:ttot)
    Sx_central    = zeros(Float64, length(times))
    Sy_central    = similar(Sx_central)
    Sz_central    = similar(Sx_central)
    Sz_chain      = zeros(Float64, length(times), N)
    imbalance     = zeros(Float64, length(times))
    ent_entropy   = zeros(Float64, length(times))
    coherence     = zeros(Float64, length(times))

    # 7) 初始测量
    Sx_central[1] = expect(complex(psi), "Sx"; sites=N+1)
    Sy_central[1] = expect(complex(psi), "Sy"; sites=N+1)
    Sz_central[1] = expect(complex(psi), "Sz"; sites=N+1)
    for j in 1:N
        Sz_chain[1,j] = expect(complex(psi), "Sz"; sites=j)
    end
    # 与原版保持一致的 imbalance 计算
    occ = Sz_chain[1, :] .+ 0.5
    N_e = sum(occ[2:2:N])
    N_o = sum(occ[1:2:N])
    imbalance[1]   = (N_o - N_e) / (N_o + N_e)
    ent_entropy[1] = entropy_von_neumann(psi, N)
    coherence[1]   = sqrt(Sx_central[1]^2 + Sy_central[1]^2)

    # 8) TCI-MPO TDVP 演化 + 测量
    @showprogress for step in 1:nsteps
        psi = tdvp(H_tci_spin, -1im*τ, psi;
                   nsteps=1,
                   cutoff=1e-9,
                   order=2)
        i = step + 1

        Sx_central[i] = expect(complex(psi), "Sx"; sites=N+1)
        Sy_central[i] = expect(complex(psi), "Sy"; sites=N+1)
        Sz_central[i] = expect(complex(psi), "Sz"; sites=N+1)
        for j in 1:N
            Sz_chain[i,j] = expect(complex(psi), "Sz"; sites=j)
        end

        # 与原版保持一致的 imbalance 计算
        occ = Sz_chain[i, :] .+ 0.5
        N_e = sum(occ[2:2:N])
        N_o = sum(occ[1:2:N])
        imbalance[i]   = (N_o - N_e) / (N_o + N_e)

        ent_entropy[i] = entropy_von_neumann(psi, N)
        coherence[i]   = sqrt(Sx_central[i]^2 + Sy_central[i]^2)
    end

    return times,
           Sx_central, Sy_central, Sz_central,
           imbalance, Sz_chain,
           ent_entropy, coherence
end

end # module CentralSpinTCI
