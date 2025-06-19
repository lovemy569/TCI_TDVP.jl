module SpinArrayITensor

using ITensors, ITensorMPS, ProgressMeter, Random, LinearAlgebra

export run_itensor

#——————————————————— 计算中心自旋与链之间的 von Neumann 纠缠熵 ———————————————————
function entropy_von_neumann(psi, n)
    orthogonalize!(psi, n)
    if n == 1
        _, S = svd(psi[n], (siteinds(psi, n),))
    else
        _, S = svd(psi[n], (linkind(psi, n-1), siteinds(psi, n));
                    cutoff=1e-18, alg="qr_iteration")
    end
    SvN = 0.0
    for k in 1:dim(S, 1)
        p = S[k,k]^2
        SvN -= p * log(p)
    end
    return SvN
end

#————————————————— 运行函数 run_itensor —————————————————#
function run_itensor(r::Int,
                     Jx::Real, Jy::Real, Jz::Real,
                     Cx::Real, Cy::Real, Cz::Real,
                     val_odd::Real, val_even::Real, h_center::Real,
                     W::Real,
                     dt::Real, ttot::Real;
                     center_state::String="X+", env_state::String="Néel_state")

    N = (2r+1)^2 - 1
    N_total = N + 1

    # 1) 坐标 & 随机场
    coords = Tuple{Int,Int}[]
    for y in -r:r, x in -r:r
        x==0 && y==0 || push!(coords,(x,y))
    end

    # 1.1) 根据 Néel 态子格计算索引
    even_sub = [i for i in 1:N if iseven(coords[i][1] + coords[i][2])]
    odd_sub  = [i for i in 1:N if isodd(coords[i][1] + coords[i][2])]

    h = [ (isodd(j) ? val_odd : val_even) + (2rand()-1)*W for j in 1:N ]

    # 2) AutoMPO 构造 Hamiltonian
    sites = siteinds("S=1/2", N_total)
    ampo = AutoMPO()
    # 环境-环境 最近邻
    for i in 1:N-1, j in i+1:N
        xi, yi = coords[i]; xj, yj = coords[j]
        if abs(xi-xj)+abs(yi-yj)==1
            add!(ampo, Jx, "Sx", i, "Sx", j)
            add!(ampo, Jy, "Sy", i, "Sy", j)
            add!(ampo, Jz, "Sz", i, "Sz", j)
        end
    end
    # 环境外场
    for i in 1:N
        add!(ampo, h[i], "Sz", i)
    end
    # 中心外场
    add!(ampo, h_center, "Sz", N_total)
    # 中心-环境 耦合
    for i in 1:N
        xi, yi = coords[i]
        if abs(xi)+abs(yi)==1
            add!(ampo, Cx, "Sx", i, "Sx", N_total)
            add!(ampo, Cy, "Sy", i, "Sy", N_total)
            add!(ampo, Cz, "Sz", i, "Sz", N_total)
        end
    end

    H_mpo = MPO(ampo, sites)

    # 3) 初始态生成
    f = n -> begin
        if n == N_total
            return center_state
        else
            x,y = coords[n]
            if env_state == "Néel_state"
                return iseven(x+y) ? "Up" : "Dn"
            elseif env_state == "all_up"
                return "Up"
            elseif env_state == "all_dn"
                return "Dn"
            elseif env_state == "all_x+"
                return "X+"
            elseif env_state == "all_x-"
                return "X-"
            else
                error("Invalid env_state")
            end
        end
    end
    psi = productMPS(ComplexF64, sites, [f(i) for i in 1:N_total])

    # 4) 预分配（按 CentralSpinITensor 标准）
    nsteps      = Int(round(ttot/dt))
    times       = collect(0.0:dt:ttot)
    Sx          = zeros(Float64, length(times))
    Sy          = similar(Sx)
    Sz          = similar(Sx)
    Sz_env      = zeros(Float64, length(times), N)
    imbalance   = zeros(Float64, length(times))
    ent_entropy = zeros(Float64, length(times))
    coherence   = zeros(Float64, length(times))

    # 初始测量
    Sx[1] = expect(complex(psi),"Sx"; sites=N_total)
    Sy[1] = expect(complex(psi),"Sy"; sites=N_total)
    Sz[1] = expect(complex(psi),"Sz"; sites=N_total)
    for i in 1:N
        Sz_env[1,i] = expect(complex(psi),"Sz"; sites=i)
    end
    occ = Sz_env[1, :] .+ 0.5
    N_e = sum(occ[even_sub])
    N_o = sum(occ[odd_sub])
    imbalance[1]   = -(N_o - N_e)/(N_o + N_e)
    ent_entropy[1] = entropy_von_neumann(psi, N)
    coherence[1]   = sqrt(Sx[1]^2 + Sy[1]^2)

    # 5) TDVP 演化 + 测量
    @showprogress for step in 1:nsteps
        psi = tdvp(H_mpo, -1im*dt, psi; nsteps=1,
                   cutoff=1e-15, order=2)
        idx = step+1

        Sx[idx] = expect(complex(psi),"Sx"; sites=N_total)
        Sy[idx] = expect(complex(psi),"Sy"; sites=N_total)
        Sz[idx] = expect(complex(psi),"Sz"; sites=N_total)
        for i in 1:N
            Sz_env[idx,i] = expect(complex(psi),"Sz"; sites=i)
        end
        occ = Sz_env[idx, :] .+ 0.5
        N_e = sum(occ[even_sub])
        N_o = sum(occ[odd_sub])
        imbalance[idx]   = -(N_o - N_e)/(N_o + N_e)
        ent_entropy[idx] = entropy_von_neumann(psi, N)
        coherence[idx]   = sqrt(Sx[idx]^2 + Sy[idx]^2)
    end

    return times, Sx, Sy, Sz, imbalance, Sz_env, ent_entropy, coherence
end

end # module SpinArrayITensor
