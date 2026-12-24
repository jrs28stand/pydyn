# Per-period diagnostics of the particle filter over seeds, at the truth, ME 1%.
#   julia --project=<jdyn> pfdiag.jl MODEL DATASET ORDER PARTICLES SEED1-SEED2  -> $PORT_WORK/pfd/MODEL_DATASET_oORDER_N_SEED.csv
# columns: log density, ess, unguided, draws without a solution, binding share
include(joinpath(@__DIR__, "portlib.jl"))
function diag(name, k, order, N, seeds)
    data, var = observed(name, k, 0.01)
    e = estimation(name, order == 1 ? "c" : "d", data; particles=N)
    e.H0 .= Matrix(Diagonal(var))
    d = design(name)
    th = Float64.(d["truth"])[parameter_order(e, String.(d["names"]))]
    st = JDyn.obc_settings(e)
    JDyn._with_milp_limit(st.sim.milp_time_limit) do
        quiet() do
            tr, Y, H, Q, _ = JDyn._sim_problem(e, th)
            rows = JDyn.sf_obs_rows(tr, e.obs_decl)
            for s in seeds
                f = joinpath(WORK, "pfd", "$(name)_$(k)_o$(order)_$(N)_$s.csv")
                isfile(f) && continue
                r = JDyn.obc_particle_filter(tr, Y, H, Q; particles=N, seed=s, obs_rows=rows)
                fail = zeros(length(r.lik))
                for (t, n) in r.failed_periods
                    fail[t] = n
                end
                writedlm(f, hcat(-r.lik, r.ess, r.unguided, fail, r.binding_share[:, 1]), ',')
            end
        end
    end
end
a = parse.(Int, split(ARGS[5], "-"))
diag(ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]), parse(Int, ARGS[4]), a[1]:a[end])
