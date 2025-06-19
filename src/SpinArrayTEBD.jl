module SpinArrayTEBD

using ITensors, ProgressMeter, Random, LinearAlgebra
export run_tebd

"""
    run_tebd(r, Jx,Jy,Jz, Cx,Cy,Cz,
            val_odd,val_even,h_center,
            W, τ, ttot;
            center_state, env_state)

与上面两个函数参数一致，完全用 Strang TEBD （无 TDVP）演化。
返回：times, Sx, Sy, Sz, coherence, imbalance, final_Sz
"""
function run_tebd(r::Int,
                  Jx::Real, Jy::Real, Jz::Real,
                  Cx::Real, Cy::Real, Cz::Real,
                  val_odd::Real, val_even::Real, h_center::Real,
                  W::Real,
                  τ::Real, ttot::Real;
                  center_state::String="X+", env_state::String="Néel_state")

    N = (2r+1)^2 - 1
    Ntot = N+1

    # 1) coords 和 随机场
    coords = Tuple{Int,Int}[]
    for y in -r:r, x in -r:r
        x==0 && y==0 || push!(coords,(x,y))
    end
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
    # 中心-环境耦合
    for i in 1:N
        xi, yi = coords[i]
        if abs(xi)+abs(yi)==1
            add!(ampo, Cx, "Sx", i, "Sx", N_total)
            add!(ampo, Cy, "Sy", i, "Sy", N_total)
            add!(ampo, Cz, "Sz", i, "Sz", N_total)
        end
    end

    H_mpo = MPO(ampo, sites)

    # 3) 初始态生成器，修正版 f(n)
    f = n -> begin
        if n == N_total
            return center_state
        elseif env_state == "Néel_state"
            parity = iseven(coords[n][1] + coords[n][2])
            return parity ? "Up" : "Dn"
        elseif env_state == "all_up"
            return "Up"
        elseif env_state == "all_dn"
            return "Dn"
        elseif env_state == "all_x+"
            return "X+"
        elseif env_state == "all_x-"
            return "X-"
        else
            error("invalid env_state")
        end
    end

    psi = productMPS(ComplexF64, sites, [f(i) for i in 1:N_total])

    # 4) 预分配 & parity
    nsteps = Int(round(ttot/τ))
    times  = collect(0.0:τ:ttot)
    Sx = zeros(Float64, nsteps+1)
    Sy = similar(Sx)
    Sz = similar(Sx)
    coh = ComplexF64[0.0+0im for _ in 1:nsteps+1]
    imb = zeros(Float64, nsteps+1)
    parity = [ iseven(sum(coords[i])) ? 1.0 : -1.0 for i in 1:N ]

    # 初始化测量
    Sx[1]  = expect(complex(psi),"Sx"; sites=Ntot)
    Sy[1]  = expect(complex(psi),"Sy"; sites=Ntot)
    Sz[1]  = expect(complex(psi),"Sz"; sites=Ntot)
    coh[1] = Sx[1] + 1im*Sy[1]
    imb[1] = sum(parity[i]*expect(complex(psi),"Sz"; sites=i) for i in 1:N)/(0.5*N)

    # 5) TEBD 时间演化（Strang 拆分 H1,H2,H3）
    @showprogress for step in 1:nsteps
        # — H1 半步 —
        for g in field_gates_half
            psi = apply(g, psi; cutoff=1e-9)
        end

        # — H2 中心-环境 整步 —
        for g in cen_gates_full
            psi = apply(g, psi; cutoff=1e-9)
        end

        # — H3 环境-环境 Strang (grp1 半 → grp2 全 → grp1 半) —
        for g in env_grp1
            psi = apply(exp(-1im*(τ/2)*logm(g)), psi; cutoff=1e-9)
        end
        for g in env_grp2
            psi = apply(g, psi; cutoff=1e-9)
        end
        for g in env_grp1
            psi = apply(exp(-1im*(τ/2)*logm(g)), psi; cutoff=1e-9)
        end

        # — H1 半步 —
        for g in field_gates_half
            psi = apply(g, psi; cutoff=1e-9)
        end

        normalize!(psi)

        # 测量
        k = step+1
        Sx[k]  = expect(complex(psi),"Sx"; sites=Ntot)
        Sy[k]  = expect(complex(psi),"Sy"; sites=Ntot)
        Sz[k]  = expect(complex(psi),"Sz"; sites=Ntot)
        coh[k] = Sx[k] + 1im*Sy[k]
        imb[k] = sum(parity[i]*expect(complex(psi),"Sz"; sites=i) for i in 1:N)/(0.5*N)
    end

    final_Sz = [ expect(complex(psi),"Sz"; sites=i) for i in 1:Ntot ]
    return times, Sx, Sy, Sz, coh, imb, final_Sz
end

end # module
