module SpinArrayTCI

using TensorCrossInterpolation; const TCI = TensorCrossInterpolation
using TCIITensorConversion
using ITensors, ITensorMPS
using ProgressMeter, Random

export run_simulation

#——————————————————— 计算中心自旋与链之间的 von Neumann 纠缠熵 ———————————————————
function entropy_von_neumann(psi, n)
    orthogonalize!(psi, n)
    if n == 1
        _, S = svd(psi[n], (siteinds(psi, n),))
    else
        _, S = svd(psi[n], (linkind(psi, n - 1), siteinds(psi, n));
                    cutoff=1e-18, alg="qr_iteration")
    end
    SvN = 0.0
    for k in 1:dim(S, 1)
        p = S[k,k]^2
        SvN -= p * log(p)
    end
    return SvN
end

#————————————————— 1) 生成固定外场 —————————————————#
function generate_field_with_disorder(r::Int, val_odd::Real, val_even::Real, W::Real)
    N = (2r + 1)^2 - 1
    return [ (isodd(j) ? val_odd : val_even) + (2rand() - 1)*W
             for j in 1:N ]
end

#————————————————— 2) 定义 Hamiltonian 元函数 H_val —————————————————#
function define_hamiltonian(r::Int,
                            Jx::Real, Jy::Real, Jz::Real,
                            Cx::Real, Cy::Real, Cz::Real,
                            h::Vector{<:Real}, h_center::Real)

    N = length(h)
    coords = Vector{Tuple{Int,Int}}(undef, N)
    idxc = 1
    for y in -r:r, x in -r:r
        if !(x == 0 && y == 0)
            coords[idxc] = (x, y)
            idxc += 1
        end
    end

    function H_val(idx::Vector{Int})::Float64
        nonid = findall(!=(1), idx)
        if length(nonid) == 2
            i, j = nonid; ai, aj = idx[i], idx[j]
            # 环境-环境
            if i ≤ N && j ≤ N
                xi, yi = coords[i]; xj, yj = coords[j]
                if abs(xi-xj)+abs(yi-yj) == 1
                    coeff = 0.0
                    if ai==2 && aj==2 coeff += Jx/4 - Jy/4 end
                    if ai==3 && aj==3 coeff += Jx/4 - Jy/4 end
                    if (ai==2&&aj==3)||(ai==3&&aj==2) coeff += Jx/4 + Jy/4 end
                    if ai==4 && aj==4 coeff += Jz end
                    return coeff
                end
            end
            # 中心-环境
            if (i==N+1 && j≤N) || (j==N+1 && i≤N)
                env = (i==N+1 ? j : i)
                x, y = coords[env]
                if abs(x)+abs(y) == 1
                    coeff = 0.0
                    if ai==2 && aj==2 coeff += Cx/4 - Cy/4 end
                    if ai==3 && aj==3 coeff += Cx/4 - Cy/4 end
                    if (ai==2&&aj==3)||(ai==3&&aj==2) coeff += Cx/4 + Cy/4 end
                    if ai==4 && aj==4 coeff += Cz end
                    return coeff
                end
            end
        elseif length(nonid) == 1
            i = nonid[1]
            if idx[i] == 4
                return i ≤ N ? h[i] : h_center
            end
        end
        return 0.0
    end

    return H_val, coords
end

#————————————————— 3) 构造 MPO —————————————————#
function build_hamiltonian_MPO(H_val, N_total::Int; tol=1e-15)
    localdims = fill(4, N_total)
    pivot = ones(Int, N_total); pivot[1]=2; pivot[2]=3
    ttci, _, _ = TCI.crossinterpolate2(Float64, H_val, localdims, [pivot];
                                       tolerance=tol)
    return MPO(TCI.TensorTrain(ttci))
end

#————————————————— 4) 转为自旋 MPO —————————————————#
function convert_to_spin_MPO(H_mpo::MPO)
    p_inds = [ sp[1] for sp in siteinds(H_mpo) ]
    N_total = length(p_inds)
    sites = siteinds("S=1/2", N_total)
    op2spin(p, s) = begin
        sp = prime(s)
        T = ITensor(Float64, p, s, sp)
        T[p=>1,s=>1,sp=>1] = 1.0; T[p=>1,s=>2,sp=>2] = 1.0
        T[p=>2,s=>1,sp=>2] = 1.0
        T[p=>3,s=>2,sp=>1] = 1.0
        T[p=>4,s=>1,sp=>1] = 0.5; T[p=>4,s=>2,sp=>2] = -0.5
        return T
    end
    H_spin = MPO(map(j->H_mpo[j]*op2spin(p_inds[j], sites[j]), 1:N_total))
    return H_spin, sites
end

#————————————————— 5) 初始态生成 —————————————————#
function create_initial_state_MPS(sites, coords, center_state::String, env_state::String)
    N = length(coords)
    f = n -> begin
        if n == N+1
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
    return productMPS(ComplexF64, sites, [f(i) for i in 1:(N+1)])
end

#————————————————— 6) 主函数 run_simulation —————————————————#
function run_simulation(r::Int,
                        Jx::Real, Jy::Real, Jz::Real,
                        Cx::Real, Cy::Real, Cz::Real,
                        val_odd::Real, val_even::Real, h_center::Real,
                        W::Real,
                        dt::Real, ttot::Real;
                        center_state::String="X+", env_state::String="Néel_state")

    N = (2r+1)^2 - 1
    N_total = N + 1

    # 外场与 Hamiltonian
    h = generate_field_with_disorder(r, val_odd, val_even, W)
    H_val, coords = define_hamiltonian(r, Jx, Jy, Jz, Cx, Cy, Cz, h, h_center)
    H_tci  = build_hamiltonian_MPO(H_val, N_total)
    H_mpo, sites = convert_to_spin_MPO(H_tci)

    # 生成基于 (x+y) 奇偶的子格索引
    even_sub = [i for i in 1:N if iseven(coords[i][1] + coords[i][2])]
    odd_sub  = [i for i in 1:N if isodd(coords[i][1] + coords[i][2])]

    # 初始 MPS
    psi = create_initial_state_MPS(sites, coords, center_state, env_state)

    # 观测数组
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

    # TDVP 演化 + 测量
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

end # module SpinArrayTCI
