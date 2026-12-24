# Filtered means of the state (deviations, declaration order) of the particle filter: julia pfstate.jl MODEL DATASET N SEEDS...
include(joinpath(@__DIR__, "portlib.jl"))
function states(name, k, N, seeds)
    data, var = observed(name, k, 0.01)
    e = estimation(name, "d", data; particles=N)
    e.H0 .= Matrix(Diagonal(var))
    d = design(name)
    th = Float64.(d["truth"])[parameter_order(e, String.(d["names"]))]
    st = JDyn.obc_settings(e)
    JDyn._with_milp_limit(st.sim.milp_time_limit) do
        quiet() do
            tr, Y, H, Q, ys = JDyn._sim_problem(e, th)
            rows = JDyn.sf_obs_rows(tr, e.obs_decl)
            m = load_copy(name)
            for s in seeds
                r = JDyn.obc_particle_filter(tr, Y, H, Q; particles=N, seed=s, obs_rows=rows)
                tot = JDyn.sf_total(tr, permutedims(r.filtered))
                writedlm(joinpath(WORK, "pfd", "state_$(name)_$(k)_$(N)_$s.csv"), permutedims(tot), ',')
            end
            println(join(m.endo_names, ","))
        end
    end
end
states(ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]), parse.(Int, ARGS[4:end]))
