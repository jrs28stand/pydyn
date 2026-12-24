# Port pilot, JDyn side (run from anywhere):  julia --project=<jdyn> port.jl injected | time MODEL METHOD n | seeds MODEL METHOD n | memory MODEL METHOD n
# methods a..e as in fit2.py.  Reads data/*.csv and design_*.json, and pydyn's draws (port_py.py export) for `injected`.
t0 = time(); using JDyn; const T_USING = time() - t0
using LinearAlgebra, Logging, Printf, JSON, MAT, DelimitedFiles

const HERE = @__DIR__
const WORK = get(ENV, "PORT_WORK", "/home/claude/obc/jwork")
const FILES = Dict("borrow" => "borrow.mod", "nkbase" => "nkbase.mod", "sw" => "swzlb.mod")

function load_copy(name)
    d = mktempdir()
    cp(joinpath(HERE, FILES[name]), joinpath(d, FILES[name]))
    with_logger(() -> JDyn.load(joinpath(d, FILES[name])), NullLogger())
end

design(name) = JSON.parsefile(joinpath(HERE, "data", "design_$name.json"))

function observed(name, k, share)
    a = readdlm(joinpath(HERE, "data", "$(name)_$k.csv"), ',', Float64; skipstart=1)
    p = (size(a, 2) - 1) ÷ 2
    var = share .* Float64.(design(name)["var"])
    a[:, 1:p] .+ a[:, p+2:end] .* sqrt.(var)', var
end

function problem(name, method; seed=nothing, particles=1000)
    data, var = observed(name, 1, 0.01)
    kw = if method == "b"
        name == "borrow" ? (obc_filter="piecewise_kalman", occbin=Dict("likelihood_periodic_solution" => true)) : (obc_filter="piecewise_kalman",)
    elseif method == "e"
        (obc_filter="enkf", obc_method="news", obc_order=2, obc_enkf_members=400, obc_enkf_seed=something(seed, 0))
    else
        (obc_filter="particle", obc_method="news", obc_order=method == "c" ? 1 : 2, obc_pf_particles=particles,
         obc_pf_seed=something(seed, 5001))
    end
    m = load_copy(name)
    e = with_logger(NullLogger()) do
        JDyn.Estimation(m; data=data, nobs=size(data, 1), first_obs=1, mode_compute=0, mh_replic=0, kw...)
    end
    e.H0 .= Matrix(Diagonal(var))
    d = design(name)
    # theta in the order of JDyn's estimation, by name (pydyn's "stderr ea" is JDyn's stderr of ea)
    names = [replace(string(n), r"^(SE_|stderr )" => "stderr ") for n in e.names]
    th = [Float64(d["truth"][findfirst(==(n), String.(d["names"]))::Int]) for n in (n in d["names"] ? n : "stderr $n" for n in names)]
    e, th
end

quiet(f) = with_logger(f, NullLogger())

function rss()
    for l in eachline("/proc/self/status")
        startswith(l, "VmRSS") && return parse(Int, split(l)[2]) / 1024
    end
end

_vec(x) = x isa AbstractArray ? vec(Float64.(x)) : [Float64(x)]
function draws_of(d, method)
    N = size(d["initial"], 2)
    ns = size(d["initial"], 1)
    b = d["burnin"]
    burn = Dict(t - 1 => Matrix{Float64}(b[:, :, t]) for t in 1:size(b, 3))
    if method == "e"
        z = d["shocks"]
        T = size(z, 3)
        JDyn.InjectedDraws(N=N, initial=Matrix{Float64}(d["initial"]), burnin=burn,
            shocks=Dict(t - 1 => Matrix{Float64}(z[:, :, t]) for t in 1:T),
            measurement=Dict(t - 1 => Matrix{Float64}(d["measurement"][:, :, t]) for t in 1:T),
            proposal=Dict(t - 1 => (Matrix{Float64}(d["prop_eta"][:, :, t]), _vec(d["prop_chi"][:, t]), _vec(d["prop_un"][:, t])) for t in 1:T))
    else
        u0, eta, chi = _vec(d["u0"]), d["eta"], d["chi"]
        JDyn.InjectedDraws(N=N, initial=Matrix{Float64}(d["initial"]), burnin=burn,
            pf=Dict(t - 1 => (u0[t], Matrix{Float64}(eta[:, :, t]), _vec(chi[:, t])) for t in 1:length(u0)))
    end
end

function injected(name)
    ref = matread(joinpath(WORK, "draws", "$name.mat"))
    for method in ["b", "e", "c", "d"]
        try
            e, th = problem(name, method)
            r = ref[method]
            lik = if method == "b"
                quiet(() -> JDyn.log_likelihood_contributions(e, th))
            else
                st = JDyn.obc_settings(e)
                draws = draws_of(ref["draws_$method"], method)
                JDyn._with_milp_limit(st.sim.milp_time_limit) do
                    quiet() do
                        tr, Y, H, Q, _ = JDyn._sim_problem(e, th)
                        rows = JDyn.sf_obs_rows(tr, e.obs_decl)
                        res = method == "e" ? JDyn.enkf_filter(tr, Y, H, Q, st.sim.enkf; draws=draws, obs_rows=rows) :
                              JDyn.obc_particle_filter(tr, Y, H, Q; particles=1000, obs_rows=rows, draws=draws)
                        -res.lik
                    end
                end
            end
            diff = vec(lik) .- vec(r["lik"])
            @printf("%s %s injected: JDyn %.8f pydyn %.8f difference %.3g largest per period %.3g\n", name, method,
                    sum(lik), r["ll"], sum(lik) - r["ll"], maximum(abs, diff))
        catch err
            println(name, " ", method, " FAILED: ", first(sprint(showerror, err), 600))
        end
        flush(stdout)
    end
end

function run(mode, name, method, n)
    out = Dict{String,Any}("commit" => readchomp(`git -C $(pkgdir(JDyn)) rev-parse --short HEAD`), "port" => "jdyn", "model" => name, "method" => method, "using_s" => T_USING)
    t = time(); e, th = problem(name, method); out["setup_s"] = time() - t
    t = time(); ll = quiet(() -> JDyn.log_likelihood(e, th)); out["first"] = time() - t
    out["ll"] = ll
    if mode == "time"
        t = time()
        for i in 1:n
            quiet(() -> JDyn.log_likelihood(e, th .* (1 + 1e-9i)))
        end
        out["warm"], out["n"] = (time() - t) / n, n
    elseif mode == "seeds"
        out["seeds"] = map(0:n-1) do s
            e, th = problem(name, method; seed=1000 + s)
            try
                quiet(() -> JDyn.log_likelihood(e, th))
            catch err
                println(stderr, "seed ", 1000 + s, ": ", first(sprint(showerror, err), 200))
                NaN
            end
        end
    else
        mem = Float64[]
        for i in 1:n
            quiet(() -> JDyn.log_likelihood(e, th .* (1 + 1e-9i)))
            i % 20 == 0 && push!(mem, rss())
        end
        out["rss_mb"], out["peak_mb"] = mem, Sys.maxrss() / 2^20
    end
    println(JSON.json(out; allownan=true))
end

ARGS[1] == "injected" ? foreach(injected, length(ARGS) > 1 ? ARGS[2:end] : ["borrow", "nkbase", "sw"]) :
    run(ARGS[1], ARGS[2], ARGS[3], parse(Int, ARGS[4]))
