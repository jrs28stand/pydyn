# Julia driver for fit2.py's methods b, c, d, e: same datasets, parameters, transforms, optimiser and result format.
#   julia --project=<jdyn> fit.jl MODELS DATASETS METHODS [CASES] [variant]      -> data/fits_jl.jsonl
include(joinpath(@__DIR__, "portlib.jl"))
using Random

const UNIT = Set(["RHO", "RHOM", "h", "thetap", "thetaw", "chi", "gammmaR", "rhod", "rhophi", "chabb", "cprobw", "cprobp",
                  "cindw", "cindp", "czcap", "crr", "crhoa", "crhob", "crhog", "crhoqs"])
const ABOVE1 = Set(["gammmaPI", "crpi"])
const TOP = 0.999
const BHHH = get(ENV, "BHHH", "1") == "1"      # curvature from the outer product at every step, no BFGS update
const FIXED = Dict("borrow" => String[], "nkbase" => ["sigma_mu"], "sw" => ["csigl"])       # as models.py

to_x(nm, th) = [n in UNIT ? log(t / (TOP - t)) : n in ABOVE1 ? log(t - 1) : log(t) for (n, t) in zip(nm, th)]
function to_th(nm, x)
    th, dth = zeros(length(x)), zeros(length(x))
    for (i, (n, v0)) in enumerate(zip(nm, x))
        v = clamp(v0, -14.0, 10.0)
        if n in UNIT
            s = 1 / (1 + exp(-v))
            th[i], dth[i] = TOP * s, TOP * s * (1 - s)
        else
            th[i], dth[i] = n in ABOVE1 ? 1 + exp(v) : exp(v), exp(v)
        end
    end
    th, dth
end

mutable struct Cache
    f
    path::String
    d::Dict{Vector{Float64},Union{Nothing,Vector{Float64}}}
    seconds::Float64
    n::Int
    fail::Int
end
function Cache(f, path)
    c = Cache(f, path, Dict(), 0.0, 0, 0)
    if isfile(path)
        for line in eachline(path)
            r = try JSON.parse(line) catch; continue end
            c.d[Float64.(r["x"])] = r["l"] === nothing ? nothing : Float64.(r["l"])
            c.seconds += r["s"]; c.n += 1; c.fail += r["l"] === nothing
        end
    end
    c
end
function (c::Cache)(x)
    haskey(c.d, x) && return c.d[x]
    t = time()
    l = c.f(x)
    l !== nothing && !all(isfinite, l) && (l = nothing)
    s = time() - t
    c.d[copy(x)] = l
    c.seconds += s; c.n += 1; c.fail += l === nothing
    open(c.path, "a") do io
        println(io, JSON.json(Dict("x" => x, "l" => l, "s" => s)))
    end
    l
end

function scores(ev, x, l, h; central=false)
    S = zeros(length(x), length(l))
    for i in eachindex(x)
        d = zeros(length(x)); d[i] = h[i]
        up = ev(x .+ d)
        dn = central || up === nothing ? ev(x .- d) : nothing
        if up !== nothing && dn !== nothing      # as optim2.scores: the smaller one-sided difference (likelihood jumps)
            f, g = (up .- l) ./ h[i], (l .- dn) ./ h[i]
            S[i, :] = ifelse.(abs.(f) .< abs.(g), f, g)
        elseif up !== nothing
            S[i, :] = (up .- l) ./ h[i]
        elseif dn !== nothing
            S[i, :] = (l .- dn) ./ h[i]
        end
    end
    S
end

# optim2.maximise
function maximise(ev, x0, h; B0=nothing, tol=0.01, cap=0.5, max_iter=80, log=s -> nothing)
    x = copy(x0)
    l = ev(x)
    l === nothing && return (status="no likelihood at the start",)
    S = scores(ev, x, l, h)
    fresh(S) = B0 === nothing ? S * S' : copy(B0)
    B, new, lam, status, it = fresh(S), true, 1e-3, "iteration limit", 0
    while it < max_iter
        it += 1
        g = vec(sum(S, dims=2))
        D = diag(B) .+ 1e-6 * max(maximum(diag(B)), 1.0)
        d = (B + lam * Diagonal(D)) \ g
        gain = 0.5 * dot(g, (B + 1e-8 * Diagonal(D)) \ g)
        log(@sprintf("it %2d ll %.3f predicted gain %.3g damping %.1g evals %d", it, sum(l), gain, lam, ev.n))
        if gain < tol
            new && (status = "ok"; break)
            B, new = fresh(S), true
            continue
        end
        d .*= min(1.0, cap / maximum(abs, d))
        ln = ev(x .+ d)
        if ln !== nothing && sum(ln) > sum(l)
            Sn = scores(ev, x .+ d, ln, h)
            y = g .- vec(sum(Sn, dims=2))
            Bd = B * d
            sBs, sy = dot(d, Bd), dot(d, y)
            if sy > 1e-10 && sBs > 0 && !BHHH
                B = B .- Bd * Bd' ./ sBs .+ y * y' ./ sy
                new = false
            end
            x, l, S = x .+ d, ln, Sn
            BHHH && (B = fresh(S))
            lam = max(lam / 4, 1e-4)
        else
            lam *= 10
            if lam > 1e3
                new && (status = "no better point along the step"; break)
                B, new, lam = fresh(S), true, 1e-2
            end
        end
    end
    (status=status, x=x, ll=sum(l), l=l, iterations=it)
end

# optim2.polish: restarted Nelder-Mead for likelihoods with jumps (the piecewise filter)
function nelder_mead(f, x, width, maxfev)
    n = length(x)
    S = [copy(x)]
    for i in 1:n
        v = copy(x); v[i] += width; push!(S, v)
    end
    F = f.(S)
    used = n + 1
    while used < maxfev
        o = sortperm(F); S, F = S[o], F[o]
        (F[end] - F[1] < 0.01 && maximum(maximum(abs, s .- S[1]) for s in S) < 1e-4) && break
        c = sum(S[1:n]) / n
        r = 2c .- S[end]; fr = f(r); used += 1
        if fr < F[1]
            ex = 3c .- 2S[end]; fe = f(ex); used += 1
            S[end], F[end] = fe < fr ? (ex, fe) : (r, fr)
        elseif fr < F[n]
            S[end], F[end] = r, fr
        else
            k = fr < F[end] ? (c .+ 0.5 .* (r .- c)) : (c .+ 0.5 .* (S[end] .- c))
            fk = f(k); used += 1
            if fk < min(fr, F[end])
                S[end], F[end] = k, fk
            else
                for i in 2:n+1
                    S[i] = S[1] .+ 0.5 .* (S[i] .- S[1]); F[i] = f(S[i])
                end
                used += n
            end
        end
    end
    i = argmin(F)
    S[i], F[i]
end

function polish(ev, x; width=0.3, rounds=5, maxfev=100, tol=0.1, log=s -> nothing)
    f(z) = (l = ev(z); l === nothing ? 1e10 : -sum(l))
    best, gain = -f(x), 0.0
    for r in 1:rounds
        xn, fn = nelder_mead(f, x, width / r, maxfev * length(x))
        gain = -fn - best
        x, best = xn, -fn
        log(@sprintf("polish round %d ll %.3f gain %.3f evals %d", r, best, gain, ev.n))
        gain < tol && break
    end
    x, best, ev(x), gain
end

struct Prob
    method::String
    names::Vector{String}
    truth::Vector{Float64}
    full::Vector{Float64}
    free::Vector{Int}
    var::Vector{Float64}
    estimate_me::Bool
    R::Matrix{Float64}
    seed::Int
    particles::Int
    levels::Matrix{Float64}
    e
    order_in_e::Vector{Int}        # position in design order of each of JDyn's parameters
end

function Prob(name, k, method, case; seed2=false, particles=1000)
    data_me, told = split(case[3:end], "-")
    d = design(name)
    var = Float64.(d["var"])
    levels, _ = observed(name, k, parse(Float64, data_me) / 100)
    est_me = told == "est"
    R = est_me ? zeros(length(var), length(var)) :
        Matrix(Diagonal((told == "tiny" ? 0.001 : parse(Float64, told) / 100) .* var))
    method in ("c", "d") && told == "0" && error("the particle filter needs measurement error")
    seed = (method == "e" ? 0 : 5000 + k) + (seed2 ? 100000 : 0)
    e = estimation(name, method, levels; seed=seed, particles=particles)
    all_names = String.(d["names"])
    th0 = Float64.(d["truth"])
    free = [i for (i, n) in enumerate(all_names) if !(n in FIXED[name])]
    nm, tru = all_names[free], th0[free]
    if est_me
        nm = vcat(nm, ["me $v" for v in d["obs"]])
        share = parse(Float64, data_me) / 100
        tru = vcat(tru, sqrt.((share == 0 ? 0.001 : share) .* var))
    end
    Prob(method, nm, tru, th0, free, var, est_me, R, seed, particles, levels, e, parameter_order(e, all_names))
end

function (P::Prob)(x)
    th, _ = to_th(P.names, x)
    full = copy(P.full)
    full[P.free] = th[1:length(P.free)]
    R = P.estimate_me ? Matrix(Diagonal(th[length(P.free)+1:end] .^ 2)) : P.R
    P.e.H0 .= R
    try
        quiet(() -> -(-JDyn.log_likelihood_contributions(P.e, full[P.order_in_e])))
    catch err
        err isa InterruptException && rethrow()
        err isa OutOfMemoryError && rethrow()
        nothing
    end
end

function start(P::Prob, k, variant)
    xt = to_x(P.names, P.truth)
    variant == "truth" && return xt
    # numpy's generator is not available: the start is read from fit2.py's rule with Julia's own draws
    z = randn(Xoshiro(11_000 + k), length(xt))
    step = [n in UNIT ? 0.4 : 0.25 for n in P.names]
    if P.estimate_me
        n = length(P.free)
        xt[n+1:end] = to_x(P.names[n+1:end], sqrt.(0.02 .* P.var))
        step[n+1:end] .= 0
    end
    xt .+ step .* z
end

function fit(done, out, name, k, method, case, variant)
    key = "$name|$k|$method|$case|$variant"
    haskey(done, key) && return
    P = Prob(name, k, method, case; seed2=variant == "seed2")
    cache = joinpath(HERE, "cache"); mkpath(cache)
    ev = Cache(P, joinpath(cache, "jl_" * replace(key, "|" => "_") * ".jsonl"))
    n = length(P.names)
    say(s) = (println(key, " ", s); flush(stdout))
    B0, h = nothing, fill(1e-7, n)
    if variant == "from-e"
        src = done["$name|$k|e|$case|base"]
        x0 = Float64.(src["x"])
        B0 = reduce(hcat, [Float64.(c) for c in src["opg_x"]])
        se = sqrt.(abs.(diag(pinv(B0))))
        h = clamp.(0.5 .* se, 1e-3, 0.2)
    else
        x0 = start(P, k, variant)
        for _ in 1:5
            ev(x0) !== nothing && break
            x0 = (x0 .+ to_x(P.names, P.truth)) ./ 2
        end
        method in ("c", "d") && (h = fill(0.02, n))
    end
    t = time()
    r = maximise(ev, x0, h; B0=B0, tol=method in ("c", "d") ? 0.2 : 0.01, log=say)
    gradient_ll, polish_gain = nothing, nothing
    if haskey(r, :x) && (method == "b" || variant == "polish")
        gradient_ll = r.ll
        x, ll, l, polish_gain = polish(ev, r.x; log=say)
        r = merge(r, (x=x, ll=ll, l=l))
    end
    rec = Dict{String,Any}("gradient_ll" => gradient_ll, "polish_gain" => polish_gain, "key" => key, "model" => name, "dataset" => k, "method" => method, "case" => case, "variant" => variant,
                           "port" => "jdyn", "commit" => COMMIT, "names" => P.names, "truth" => P.truth, "status" => r.status)
    lt = ev(to_x(P.names, P.truth))
    rec["ll_truth"] = lt === nothing ? nothing : sum(lt)
    if haskey(r, :x)
        th, dth = to_th(P.names, r.x)
        rec["search"] = Dict("evals" => ev.n, "seconds" => ev.seconds, "iterations" => r.iterations)
        S = scores(ev, r.x, r.l, h; central=true)
        G = S * S'
        se = [G[i, i] > 1e-10 * maximum(diag(G)) ? sqrt(abs(pinv(G)[i, i])) * dth[i] : nothing for i in 1:n]
        merge!(rec, Dict("estimate" => th, "x" => r.x, "ll" => r.ll, "opg_x" => [G[:, i] for i in 1:n],
                         "score" => vec(sum(S, dims=2)), "se_opg" => se))
    end
    merge!(rec, Dict("evals" => ev.n, "failed_evals" => ev.fail, "seconds" => ev.seconds, "wall" => time() - t))
    open(out, "a") do io
        println(io, JSON.json(rec; allownan=true))
    end
    done[key] = JSON.parse(JSON.json(rec; allownan=true); allownan=true)
    say(string(r.status, " ll-truth ", lt === nothing || !haskey(r, :x) ? "-" : round(r.ll - sum(lt), digits=2),
               " evals ", ev.n, " s ", round(ev.seconds)))
end

function main(names, ks, methods, cases="me1-1", variant="base")
    out = joinpath(HERE, "data", "fits_jl.jsonl")
    done = Dict{String,Any}()
    for f in (joinpath(HERE, "data", "fits.jsonl"), out)          # from-e may start from either port's e fit
        isfile(f) || continue
        for line in eachline(f)
            r = try JSON.parse(line; allownan=true) catch; continue end
            (f == out || r["method"] == "e") && (done[r["key"]] = r)
        end
    end
    datasets = reduce(vcat, [(a = parse.(Int, split(s, "-")); collect(a[1]:a[end])) for s in split(ks, ",")])
    for k in datasets, name in split(names, ","), case in split(cases, ","), method in split(methods, "")
        method == "e" && variant == "base" && haskey(done, "$name|$k|e|$case|base") && continue
        fit(done, out, String(name), k, String(method), String(case), String(variant))
    end
end

main(ARGS...)
