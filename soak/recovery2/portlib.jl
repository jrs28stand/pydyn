# Shared by port.jl and fit.jl: models, data and JDyn estimation objects.
# Port pilot, JDyn side (run from anywhere):  julia --project=<jdyn> port.jl injected | time MODEL METHOD n | seeds MODEL METHOD n | memory MODEL METHOD n
# methods a..e as in fit2.py.  Reads data/*.csv and design_*.json, and pydyn's draws (port_py.py export) for `injected`.
t0 = time(); using JDyn; const T_USING = time() - t0
using LinearAlgebra, Logging, Printf, JSON, MAT, DelimitedFiles

const HERE = @__DIR__
const WORK = get(ENV, "PORT_WORK", "/home/claude/obc/jwork")
const FILES = Dict("borrow" => "borrow.mod", "nkbase" => "nkbase.mod", "sw" => "swzlb.mod", "swlev" => "swzlb_levels.mod", "nklev" => "nkbase_levels.mod")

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

function estimation(name, method, data; seed=nothing, particles=1000)
    kw = if method == "b"
        name == "borrow" ? (obc_filter="piecewise_kalman", occbin=Dict("likelihood_periodic_solution" => true)) : (obc_filter="piecewise_kalman",)
    elseif method == "e"
        (obc_filter="enkf", obc_method="news", obc_order=2, obc_enkf_members=400, obc_enkf_seed=something(seed, 0))
    else
        (obc_filter="particle", obc_method="news", obc_order=method == "c" ? 1 : 2, obc_pf_particles=particles,
         obc_pf_seed=something(seed, 5001))
    end
    m = load_copy(name)
    with_logger(NullLogger()) do
        JDyn.Estimation(m; data=data, nobs=size(data, 1), first_obs=1, mode_compute=0, mh_replic=0, kw...)
    end
end

"For each of JDyn's parameters its place in pydyn's list of names (pydyn's \"stderr ea\" is JDyn's stderr of ea)."
function parameter_order(e, names)
    mine = [replace(string(n), r"^(SE_|stderr )" => "stderr ") for n in e.names]
    [findfirst(==(n in names ? n : "stderr $n"), names)::Int for n in mine]
end

quiet(f) = with_logger(f, NullLogger())
const COMMIT = readchomp(`git -C $(pkgdir(JDyn)) rev-parse --short HEAD`)

function problem(name, method; seed=nothing, particles=1000)
    data, var = observed(name, 1, 0.01)
    e = estimation(name, method, data; seed=seed, particles=particles)
    e.H0 .= Matrix(Diagonal(var))
    d = design(name)
    e, Float64.(d["truth"])[parameter_order(e, String.(d["names"]))]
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

