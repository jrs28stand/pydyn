# JDyn's guide on pydyn's particles (port_o1.py):  julia port_o1.jl MODEL PERIOD...
include(joinpath(@__DIR__, "portlib.jl"))
function compare(name, periods)
    ref = matread(joinpath(WORK, "o1_$(name)_$(get(ENV, "O1_METHOD", "c")).mat"))
    e, th = problem(name, get(ENV, "O1_METHOD", "c"))
    st = JDyn.obc_settings(e)
    JDyn._with_milp_limit(st.sim.milp_time_limit) do
        quiet() do
            tr, Y, H, Q, _ = JDyn._sim_problem(e, th)
            rows = JDyn.sf_obs_rows(tr, e.obs_decl)
            h = tr.h
            B = Matrix{Float64}(ref["B"] isa Number ? fill(ref["B"], 1, 1) : ref["B"])
            k, N = size(B, 2), 1000
            for t in periods
                r = ref["t$t"]
                X = Matrix{Float64}(r["X"])
                if t == 1                       # JDyn's own start from pydyn's draws: must equal pydyn's state
                    meth = get(ENV, "O1_METHOD", "c")
                    ref_d = matread(joinpath(WORK, "draws", "$name.mat"))["draws_$meth"]
                    X0 = JDyn.sf_initial(tr, draws_of(ref_d, meth))
                    println("start state: size ", size(X0), " pydyn ", size(X), "; largest difference ", maximum(abs, X0 .- X))
                    X = X0
                end
                m = JDyn._OpfModel(tr, rows, B)
                P = JDyn._opf_prepare(m, tr, X)
                w = JDyn._OpfWork(h, h.n, h.ns, h.nx, k, h isa JDyn.ObcHO ? h.nT : h.nws)
                logZ, mean_, cov_ = fill(-Inf, 2, N), zeros(k, 2, N), zeros(k, k, 2, N)
                for n in 1:N, s in 1:2, i in 1:k
                    cov_[i, i, s, n] = 1.0
                end
                Li = Matrix{Float64}(r["Li"])
                y = vec(Float64.(r["y"]))
                const_ = sum(log, diag(Li)) - 0.5 * length(y) * log(2pi)
                w.sets = get!(() -> valtype(w.store)(), w.store, collect(1:length(y)))
                JDyn._opf_sides!(logZ, mean_, cov_, w, m, P, 1:N, y, Li, const_, 10, Val(k))
                a, b = permutedims(Matrix{Float64}(r["logZ"]), (1, 2)), logZ
                d = [isfinite(a[s, n]) || isfinite(b[s, n]) ? abs(a[s, n] - b[s, n]) : 0.0 for s in 1:2, n in 1:N]
                dm = [maximum(abs, r["mean"][:, s, n] .- mean_[:, s, n]) for s in 1:2, n in 1:N]
                big = findall(d .> 1e-6)
                println(name, " period ", t, ": sides with log evidence differing by > 1e-6: ", length(big), " of 2000; largest ",
                        maximum(d), "; means differing by > 1e-6: ", count(>(1e-6), dm))
                for I in first(sort(big, by=I -> -d[I]), 3)
                    s, n = I[1], I[2]
                    println("   side ", s - 1, " particle ", n, ": log evidence pydyn ", a[s, n], " JDyn ", b[s, n])
                    println("      mean pydyn ", round.(r["mean"][:, s, n], digits=6), "\n      mean JDyn  ", round.(mean_[:, s, n], digits=6))
                end
            end
        end
    end
end
compare(ARGS[1], parse.(Int, ARGS[2:end]))
