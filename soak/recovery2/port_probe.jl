# The same from a copy of JDyn's filter (src is not changed), and the first particle that differs:  port_probe.jl MODEL METHOD
include(joinpath(@__DIR__, "portlib.jl"))
const PROBE = Dict{Int,Any}()
const CORE = parentmodule(JDyn.obc_particle_filter)
src = read(joinpath(pkgdir(CORE), "src", "obc_pf.jl"), String)
i = findfirst("function obc_particle_filter(", src)[1]
j = findnext("\nend\n", src, i)[end]
body = replace(src[i:j], "function obc_particle_filter(" => "function obc_particle_filter_probe(")
# record after the period's log weights are formed, just before non-finite weights are set
mark = "        for n in 1:N\n            isfinite(lw[n]) || (lw[n] = -Inf)"
@assert occursin(mark, body) "place to record not found"
CORE.eval(:(const PROBE_STORE = $PROBE))
body = replace(body, mark => "        if !isempty(o); PROBE_STORE[t] = (anc=copy(anc), comp=copy(comp), z=copy(z), lw=copy(lw), logZ=copy(logZ), mean=copy(mean_), pi=copy(pi_), cov=copy(cov_)); end\n" * mark)
Base.include_string(CORE, body, "probe")

function compare(name, method)
    ref = matread(joinpath(WORK, "probe_$(name)_$method.mat"))
    dr = matread(joinpath(WORK, "draws", "$name.mat"))["draws_$method"]
    e, th = problem(name, method)
    st = JDyn.obc_settings(e)
    T = length(ref["lik"])
    res = JDyn._with_milp_limit(st.sim.milp_time_limit) do
        quiet() do
            tr, Y, H, Q, _ = JDyn._sim_problem(e, th)
            rows = JDyn.sf_obs_rows(tr, e.obs_decl)
            Base.invokelatest(CORE.obc_particle_filter_probe, tr, Y[:, 1:T], H, Q; particles=1000, obs_rows=rows, draws=draws_of(dr, method))
        end
    end
    println("$name $method: total difference over $T periods ", -res.LIK - sum(ref["lik"]))
    for t in 1:T
        a, b = ref["t$t"], PROBE[t]
        anc = vec(Int.(a["anc"])) .!= b.anc
        dz = vec(maximum(abs, a["z"] .- b.z; dims=1))
        la, lb = a["logZ"], b.logZ
        dl = [isfinite(la[s, n]) != isfinite(lb[s, n]) ? Inf : isfinite(la[s, n]) ? abs(la[s, n] - lb[s, n]) : 0.0 for s in 1:2, n in 1:1000]
        dm = [maximum(abs, a["mean"][:, s, n] .- b.mean[:, s, n]) for s in 1:2, n in 1:1000]
        lw_a, lw_b = vec(a["lw"]), b.lw
        dw = maximum(exp.(lw_a) .- exp.(lw_b) .|> abs)
        @printf("  t %2d lik diff %9.2e | guide: sides with mean differing > 1e-3: %3d, finiteness differs %d | ancestors differ %4d | particles with shocks differing > 1e-3: %4d\n",
                t, -res.lik[t] - ref["lik"][t], count(>(1e-3), dm), count(isinf, dl), count(anc), count(>(1e-3), dz))
        for n in findall(>(1e-3), dz)
            q = b.anc[n]
            println("    particle ", n, " ancestor ", q, ": component pydyn ", Int(vec(a["comp"])[n]), " JDyn ", b.comp[n])
            println("      z pydyn ", round.(a["z"][:, n], digits=5), "\n      z JDyn  ", round.(b.z[:, n], digits=5))
            for s in 1:2
                Ca, Cb = a["cov"][:, :, s, q], b.cov[:, :, s, q]
                println("      side ", s - 1, ": largest difference of the ancestor's mean ", maximum(abs, a["mean"][:, s, q] .- b.mean[:, s, q]),
                        ", of its covariance ", maximum(abs, Ca .- Cb), "; variances pydyn ", round.(diag(Ca), digits=5), " JDyn ", round.(diag(Cb), digits=5))
            end
        end
        big = [(s, n) for n in 1:1000 for s in 1:2 if dm[s, n] > 1e-3]
        if !isempty(big) || any(>(1e-3), dz)
            if !isempty(big)
                s, n = argmax(i -> dm[i...], big)
                println("    largest: particle ", n, " side ", s - 1, ": log evidence pydyn ", la[s, n], " JDyn ", lb[s, n], "; mean pydyn ",
                        round.(a["mean"][:, s, n], digits=5), " JDyn ", round.(b.mean[:, s, n], digits=5),
                        "; other side log evidence ", la[3-s, n], " / ", lb[3-s, n])
                println("    first by particle number: ", first(big, 3))
            end
            break
        end
    end
end
compare(ARGS[1], ARGS[2])
