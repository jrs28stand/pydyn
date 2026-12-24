# The particle filter's spread over seeds under other settings:  julia pfremedy.jl MODEL NSEEDS VARIANT...
# variants: base, iter40 (longer search), blind30, defensive30, wide (dof 3, scale 2), nobound (the bound moved out of reach),
# order1.  1,000 particles, dataset 1, ME 1%, truth.  One JSON line per variant in data/pf_remedy.jsonl.
include(joinpath(@__DIR__, "portlib.jl"))
const KW = Dict("base" => (;), "iter40" => (; iterations=40), "blind30" => (; blind=0.3), "defensive30" => (; defensive=0.3),
                "wide" => (; dof=3.0, scale=2.0), "nobound" => (;), "order1" => (;), "me5" => (;), "n4000" => (;))
function remedy(name, nseeds, variant)
    data, var = observed(name, 1, variant == "me5" ? 0.05 : 0.01)
    if name in ("swlev", "nklev")                  # levels observed: the SAME error variances as in the growth-rate case
        var = 0.01 .* Float64.(design(name == "swlev" ? "sw" : "nkbase")["var"])
        a = readdlm(joinpath(HERE, "data", "$(name)_1.csv"), ',', Float64; skipstart=1)
        p = length(var)
        data = a[:, 1:p] .+ a[:, p+2:end] .* sqrt.(var)'
    end
    if variant == "nobound"                       # the bound out of reach: the same data, a smooth (second-order) model
        txt = read(joinpath(HERE, FILES[name]), String)
        txt = replace(txt, "bind Rn < 1; relax Rn >= 1;" => "bind Rn < 0.5; relax Rn >= 0.5;", "rlb = 0.05;//1.05;" => "rlb = -50;")
        d = mktempdir(); write(joinpath(d, FILES[name]), txt)
        m = quiet(() -> JDyn.load(joinpath(d, FILES[name])))
        e = quiet(() -> JDyn.Estimation(m; data=data, nobs=size(data, 1), first_obs=1, mode_compute=0, mh_replic=0,
                                       obc_filter="particle", obc_method="news", obc_order=2))
    else
        e = estimation(name, variant == "order1" ? "c" : "d", data)
    end
    e.H0 .= Matrix(Diagonal(var))
    d = design(name)
    th = Float64.(d["truth"])[parameter_order(e, String.(d["names"]))]
    st = JDyn.obc_settings(e)
    tot, fail = Float64[], Int[]
    t0 = time()
    JDyn._with_milp_limit(st.sim.milp_time_limit) do
        quiet() do
            tr, Y, H, Q, _ = JDyn._sim_problem(e, th)
            rows = JDyn.sf_obs_rows(tr, e.obs_decl)
            for s in 1000:1000+nseeds-1
                r = JDyn.obc_particle_filter(tr, Y, H, Q; particles=variant == "n4000" ? 4000 : 1000, seed=s, obs_rows=rows, KW[variant]...)
                push!(tot, -r.LIK)
                push!(fail, maximum((n for (_, n) in r.failed_periods); init=0))
            end
        end
    end
    line = JSON.json(Dict("commit" => COMMIT, "model" => name, "variant" => variant, "seconds" => (time() - t0) / nseeds,
                          "ll" => tot, "worst_failed" => fail); allownan=true)
    println(line)
    open(io -> println(io, line), joinpath(HERE, "data", "pf_remedy.jsonl"), "a")
end
for v in ARGS[3:end]
    remedy(ARGS[1], parse(Int, ARGS[2]), v)
end
