include(joinpath(@__DIR__, "portlib.jl"))
const CORE = parentmodule(JDyn.obc_particle_filter)
name = ARGS[1]
e, th = problem(name, "c")
dr = matread(joinpath(WORK, "draws", "$name.mat"))["draws_c"]
function lik()
    st = JDyn.obc_settings(e)
    r = JDyn._with_milp_limit(st.sim.milp_time_limit) do
        quiet() do
            tr, Y, H, Q, _ = JDyn._sim_problem(e, th)
            JDyn.obc_particle_filter(tr, Y, H, Q; particles=1000, obs_rows=JDyn.sf_obs_rows(tr, e.obs_decl), draws=draws_of(dr, "c"))
        end
    end
    -r.LIK
end
println(name, " JDyn as is ", lik())
CORE.eval(:(function _sf_sym_root(S::AbstractMatrix)
    d = diag(S)
    (isempty(S) || all(i -> i[1] == i[2] || S[i] == 0, CartesianIndices(S))) && return Matrix(Diagonal(sqrt.(max.(d, 0.0))))
    w, V = eigen(Symmetric((S + S') ./ 2))
    (V .* sqrt.(ifelse.(w .> 1e-13 * maximum(w), w, 0.0))') * V'
end))
println(name, " JDyn zeroed ", Base.invokelatest(lik))
