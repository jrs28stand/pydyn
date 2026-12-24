# Does the order-2 particle filter's gradient search stop short?  Nelder-Mead (same draws) from where it stopped:
#   julia --project=<jdyn> polishd.jl MODEL EVALS_PER_PARAMETER        -> data/polish_d.jsonl
src = read(joinpath(@__DIR__, "fit.jl"), String)
include_string(Main, replace(src, r"\nmain\(ARGS\.\.\.\)\s*$" => "\n"), joinpath(@__DIR__, "fit.jl"))
name, per = ARGS[1], parse(Int, ARGS[2])
rows = [JSON.parse(l; allownan=true) for f in ("pilot_fits_jl.jsonl", "fits_jl.jsonl") for l in eachline(joinpath(HERE, "data", f))]
r = [r for r in rows if r["key"] == "$name|1|d|me1-1|from-e"][end]
P = Prob(name, 1, "d", "me1-1")
ev = Cache(P, joinpath(HERE, "cache", "polishd_$name.jsonl"))
x = Float64.(r["x"])
x2, ll, l, gain = polish(ev, x; width=0.1, rounds=1, maxfev=per, log=s -> (println(s); flush(stdout)))
th0, _ = to_th(P.names, x); th1, _ = to_th(P.names, x2)
open(joinpath(HERE, "data", "polish_d.jsonl"), "a") do io
    println(io, JSON.json(Dict("model" => name, "commit" => COMMIT, "ll_gradient" => r["ll"], "ll_polish" => ll, "evals" => ev.n, "seconds" => ev.seconds,
                               "names" => P.names, "gradient" => th0, "polish" => th1); allownan=true))
end
println("ll ", r["ll"], " -> ", ll, " evals ", ev.n, " move ", round.(th1 ./ th0 .- 1, digits=3))
