include(joinpath(@__DIR__, "portlib.jl"))
name = ARGS[1]
e, th = problem(name, "c")
JDyn._with_milp_limit(0.0) do
    tr = quiet(() -> JDyn._sim_problem(e, th))[1]
    open(joinpath(WORK, "p0_$(name)_jl.json"), "w") do io; println(io, JSON.json(Dict("P0" => vec(Matrix(tr.P0s)), "G" => vec(Matrix(tr.h.ghx[tr.h.sv, :])), "S" => vec(Matrix(tr.h.SigS))))); end
end
