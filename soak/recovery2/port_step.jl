include(joinpath(@__DIR__, "portlib.jl"))
function compare(name, method)
    ref = matread(joinpath(WORK, "step_$(name)_$method.mat"))
    dr = matread(joinpath(WORK, "draws", "$name.mat"))["draws_$method"]
    e, th = problem(name, method)
    st = JDyn.obc_settings(e)
    JDyn._with_milp_limit(st.sim.milp_time_limit) do
        quiet() do
            tr, Y, H, Q, _ = JDyn._sim_problem(e, th)
            rows = JDyn.sf_obs_rows(tr, e.obs_decl)
            X = JDyn.sf_initial(tr, draws_of(dr, method))
            U = ref["U"]
            nfail, worst, first_ = 0, 0.0, nothing
            flips = 0
            for t in 1:size(U, 1)
                X, flags, failed = JDyn.sf_step(tr, X, U[t, :, :])
                fj = failed === nothing ? falses(1000) : Bool.(vec(failed))
                for n in findall(fj)
                    X[:, n] .= 0.0
                end
                fp = ref["F"][t, :] .> 0.5
                nfail += count(fj)
                for n in 1:1000
                    d = (fj[n] || fp[n]) ? 0.0 : maximum(abs, X[rows, n] .- ref["O"][t, :, n])
                    worst = max(worst, d)
                    if (fj[n] != fp[n] || d > 1e-7) && first_ === nothing
                        first_ = (t, n, fj[n], fp[n], d, X[rows, n], ref["O"][t, :, n], flags[n, 1], ref["B"][t, n])
                    end
                    flips += fj[n] != fp[n]
                end
            end
            println(name, " ", method, " JDyn failures ", nfail, " (particle-periods failing in one port only: ", flips, "); largest difference in observables ", worst)
            first_ === nothing || println("  first difference (period, particle, failed JDyn, failed pydyn, size, obs JDyn, obs pydyn, binds JDyn, binds pydyn): ", first_)
        end
    end
end
compare(ARGS[1], ARGS[2])
