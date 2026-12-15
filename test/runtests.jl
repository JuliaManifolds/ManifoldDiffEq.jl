using Test
using ManifoldDiffEq
using Manifolds, LieGroups
using LinearAlgebra
using RecursiveArrayTools
using DiffEqBase
using OrdinaryDiffEq, OrdinaryDiffEqExplicitRK

function test_solver_frozen(manifold_to_alg; expected_order = nothing, adaptive = false)
    expected_order !== nothing && @testset "alg_order" begin
        alg = manifold_to_alg(Sphere(2))
        @test alg_order(alg) == expected_order
    end

    M = Sphere(2)
    alg = manifold_to_alg(M)
    @testset "$alg on sphere" begin
        A = FrozenManifoldDiffEqOperator{Float64}() do u, p, t
            return cross(u, [1.0, 0.0, 0.0])
        end
        u0 = [0.0, 1.0, 0.0]
        prob = ManifoldODEProblem(A, u0, (0, 2.0), M)
        sol1 = if adaptive
            solve(prob, alg)
        else
            solve(prob, alg, dt = 1 / 8)
        end

        @test sol1(0.0) ≈ u0
        @test is_point(M, sol1(1.0); error = :error)
    end

    M = ProductManifold(Sphere(2), Euclidean(3))
    alg = manifold_to_alg(M)
    return @testset "$alg on product manifold" begin

        A = FrozenManifoldDiffEqOperator{Float64}() do u, p, t
            return ArrayPartition(cross(u.x[1], [1.0, 0.0, 0.0]), u.x[2])
        end
        u0 = ArrayPartition([0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
        prob = ManifoldODEProblem(A, u0, (0, 2.0), M)
        sol1 = if adaptive
            solve(prob, alg)
        else
            solve(prob, alg, dt = 1 / 8)
        end

        @test isapprox(M, sol1(0.0), u0)
        @test is_point(M, sol1(1.0); error = :error)
    end

end

function test_solver_lie(manifold_to_alg; expected_order = nothing)
    expected_order !== nothing && @testset "alg_order" begin
        action = GroupAction(SpecialOrthogonalGroup(3), Euclidean(3), LeftMultiplicationGroupAction())
        alg = manifold_to_alg(Sphere(2), action)
        @test alg_order(alg) == expected_order
    end

    return @testset "Sphere" begin
        M = Sphere(2)
        action = GroupAction(SpecialOrthogonalGroup(3), M, LeftMultiplicationGroupAction())

        A = LieManifoldDiffEqOperator{Float64}() do u, p, t
            return hat(SpecialOrthogonalGroup(3), Matrix(I(3)), cross(u, [1.0, 0.0, 0.0]))
        end
        u0 = [0.0, 1.0, 0.0]
        alg = manifold_to_alg(M, action)
        prob = ManifoldODEProblem(A, u0, (0, 2.0), M)
        sol1 = solve(prob, alg, dt = 1 / 8)

        @test sol1(0.0) ≈ u0
        @test is_point(M, sol1(1.0); error = :error)
    end

end

# constructing tableaus for comparison with DiffEq on the Euclidean space
function constructME(T::Type = Float64)
    A = fill(0, 1, 1)
    c = [0]
    α = [1]
    A = map(T, A)
    α = map(T, α)
    c = map(T, c)
    return (DiffEqBase.ExplicitRKTableau(A, c, α, 1))
end

function constructCG2(T::Type = Float64)
    A = [
        0 0
        1 // 2 0
    ]
    c = [0, 1 // 2]
    α = [0, 1]
    A = map(T, A)
    α = map(T, α)
    c = map(T, c)
    return (DiffEqBase.ExplicitRKTableau(A, c, α, 2))
end

function constructCG3(T::Type = Float64)
    A = [
        0 0 0
        3 // 4 0 0
        119 // 216 17 / 108 0
    ]
    c = [0, 3 // 4, 17 // 24]
    α = [13 // 51, -2 // 3, 24 // 17]
    A = map(T, A)
    α = map(T, α)
    c = map(T, c)
    return (DiffEqBase.ExplicitRKTableau(A, c, α, 3))
end

function constructCG4a(T::Type = Float64)
    c2 = 0.8177227988124852
    c3 = 0.3859740639032449
    c4 = 0.3242290522866937
    c5 = 0.8768903263420429
    a21 = 0.8177227988124852
    a31 = 0.3199876375476427
    a41 = 0.9214417194464946
    a51 = 0.3552358559023322
    a32 = 0.0659864263556022
    a42 = 0.4997857776773573
    a52 = 0.2390958372307326
    a43 = -1.0969984448371582
    a53 = 1.3918565724203246
    a54 = -1.1092979392113465
    b1 = 0.1370831520630755
    b2 = -0.018369853156402
    b3 = 0.739781398537078
    b4 = -0.1907142565505889
    b5 = 0.3322195591068374

    A = [
        0 0 0 0 0
        a21 0 0 0 0
        a31 a32 0 0 0
        a41 a42 a43 0 0
        a51 a52 a53 a54 0
    ]
    c = [0, c2, c3, c4, c5]
    α = [b1, b2, b3, b4, b5]
    A = map(T, A)
    α = map(T, α)
    c = map(T, c)
    return (DiffEqBase.ExplicitRKTableau(A, c, α, 4))
end

function constructRKMK4(T::Type = Float64)
    A = [
        0 0 0 0
        1 // 2 0 0 0
        0 1 // 2 0 0
        0 0 1 0
    ]
    c = [0, 1 // 2, 1 // 2, 1]
    α = [1 // 6, 1 // 3, 1 // 3, 1 // 6]
    A = map(T, A)
    α = map(T, α)
    c = map(T, c)
    return (DiffEqBase.ExplicitRKTableau(A, c, α, 3))
end

function compare_with_diffeq_frozen(manifold_to_alg, tableau)
    M = Euclidean(2)
    # damped harmonic oscillator d^2u/dt^2 + c du/dt + ku = 0
    k = -0.25
    c = 1
    f(u, p, t) = [-c * u[1] - k * u[2], u[1]]
    A = FrozenManifoldDiffEqOperator{Float64}(f)
    u0 = [-1.0, 1.0]
    alg = manifold_to_alg(M)
    tspan = (0, 2.0)
    dt = 1 / 8
    prob_frozen = ManifoldODEProblem(A, u0, tspan, M)
    sol_frozen = solve(prob_frozen, alg, dt = dt)

    alg_diffeq = OrdinaryDiffEqExplicitRK.ExplicitRK(tableau)
    prob_diffeq = ODEProblem(A, u0, tspan)
    sol_diffeq = solve(prob_diffeq, alg_diffeq; dt = dt, adaptive = false)

    return @test isapprox(sol_frozen.u, sol_diffeq.u)
end

function compare_with_diffeq_lie(manifold_to_alg, tableau)
    M = Euclidean(2)
    # damped harmonic oscillator d^2u/dt^2 + c du/dt + ku = 0
    k = -0.25
    c = 1
    f(u, p, t) = [-c * u[1] - k * u[2], u[1]]
    action = GroupAction(TranslationGroup(2), Euclidean(2), AdditionGroupAction())

    A = LieManifoldDiffEqOperator{Float64}(f)
    u0 = [-1.0, 1.0]
    alg = manifold_to_alg(M, action)
    tspan = (0, 2.0)
    dt = 1 / 8
    prob_lie = ManifoldODEProblem(A, u0, tspan, M)
    sol_lie = solve(prob_lie, alg, dt = dt)

    alg_diffeq = OrdinaryDiffEqExplicitRK.ExplicitRK(tableau)
    prob_diffeq = ODEProblem(A, u0, tspan)
    sol_diffeq = solve(prob_diffeq, alg_diffeq; dt = dt, adaptive = false)

    return @test isapprox(sol_lie.u, sol_diffeq.u)
end


@testset "ManifoldDiffEq" begin
    manifold_to_alg_me = M -> ManifoldDiffEq.ManifoldEuler(M, ExponentialRetraction())
    test_solver_frozen(manifold_to_alg_me; expected_order = 1)
    # not sure why that is broken
    #compare_with_diffeq_frozen(manifold_to_alg_me, constructME())

    manifold_to_alg_cg2 = M -> ManifoldDiffEq.CG2(M, ExponentialRetraction())
    test_solver_frozen(manifold_to_alg_cg2; expected_order = 2)
    compare_with_diffeq_frozen(manifold_to_alg_cg2, constructCG2())

    manifold_to_alg_cg23 = M -> ManifoldDiffEq.CG2_3(M, ExponentialRetraction())
    test_solver_frozen(manifold_to_alg_cg23; expected_order = 2, adaptive = true)

    manifold_to_alg_cg3 = M -> ManifoldDiffEq.CG3(M, ExponentialRetraction())
    test_solver_frozen(manifold_to_alg_cg3; expected_order = 3)
    compare_with_diffeq_frozen(manifold_to_alg_cg3, constructCG3())

    manifold_to_alg_cg4a = M -> ManifoldDiffEq.CG4a(M, ExponentialRetraction())
    test_solver_frozen(manifold_to_alg_cg4a; expected_order = 4)
    compare_with_diffeq_frozen(manifold_to_alg_cg4a, constructCG4a())

    manifold_to_alg_lie_euler =
        (M, action) -> ManifoldDiffEq.ManifoldLieEuler(ExponentialRetraction(), action)
    test_solver_lie(manifold_to_alg_lie_euler; expected_order = 1)
    # not sure why that is broken
    #compare_with_diffeq_lie(manifold_to_alg_lie_euler, constructME())

    manifold_to_alg_rkmk4 =
        (M, action) -> ManifoldDiffEq.RKMK4(ExponentialRetraction(), action)
    test_solver_lie(manifold_to_alg_rkmk4; expected_order = 4)
    compare_with_diffeq_lie(manifold_to_alg_rkmk4, constructRKMK4())

    @testset "abstol and reltol" begin
        M = Sphere(2)
        alg = ManifoldDiffEq.CG2_3(M, ExponentialRetraction())
        A = FrozenManifoldDiffEqOperator{Float64}() do u, p, t
            return cross(u, [1.0, 0.0, 0.0])
        end
        u0 = [0.0, 1.0, 0.0]
        prob = ManifoldODEProblem(A, u0, (0, 2.0), M)
        sol = solve(prob, alg; abstol = 0.1, reltol = 0.3)
    end

    @testset "limiters" begin
        M = Sphere(2)
        A = FrozenManifoldDiffEqOperator{Float64}() do u, p, t
            return cross(u, [1.0, 0.0, 0.0])
        end
        u0 = [0.0, 1.0, 0.0]
        prob = ManifoldODEProblem(A, u0, (0, 1.0), M)
        dt = 1 / 8
        nsteps = 8

        action = GroupAction(SpecialOrthogonalGroup(3), M, LeftMultiplicationGroupAction())
        A_lie = LieManifoldDiffEqOperator{Float64}() do u, p, t
            return hat(SpecialOrthogonalGroup(3), Matrix(I(3)), cross(u, [1.0, 0.0, 0.0]))
        end
        prob_lie = ManifoldODEProblem(A_lie, u0, (0, 1.0), M)

        # (problem, algorithm, number of stages)
        cases = [
            (prob, manifold_to_alg_me(M), 1),
            (prob, manifold_to_alg_cg2(M), 2),
            (prob, manifold_to_alg_cg23(M), 3),
            (prob, manifold_to_alg_cg3(M), 3),
            (prob, manifold_to_alg_cg4a(M), 5),
            (prob_lie, manifold_to_alg_lie_euler(M, action), 1),
            (prob_lie, manifold_to_alg_rkmk4(M, action), 4),
        ]
        for (pr, alg, nstages) in cases
            @testset "$(nameof(typeof(alg)))" begin
                @test ManifoldDiffEq.OrdinaryDiffEqCore.has_stage_limiter(alg)
                sol_ref = solve(pr, alg; dt = dt, adaptive = false)

                # stage limiter is called once per stage
                ncalls = Ref(0)
                counting_limiter!(u, integrator, p, t) = (ncalls[] += 1; nothing)
                sol = solve(pr, alg; dt = dt, adaptive = false, stage_limiter = counting_limiter!)
                @test ncalls[] == nstages * nsteps
                @test sol.u ≈ sol_ref.u

                # stage limiter modifies stage points
                freeze!(u, integrator, p, t) = copyto!(u, u0)
                sol = solve(pr, alg; dt = dt, adaptive = false, stage_limiter = freeze!)
                @test all(u -> u ≈ u0, sol.u)

                # step limiter is called once per accepted step and modifies the solution
                ncalls[] = 0
                sol = solve(pr, alg; dt = dt, adaptive = false, step_limiter = counting_limiter!)
                @test ncalls[] == nsteps
                @test sol.u ≈ sol_ref.u
                sol = solve(pr, alg; dt = dt, adaptive = false, step_limiter = freeze!)
                @test all(u -> u ≈ u0, sol.u)

                # projection does not change a solution that stays on the manifold
                project_limiter!(u, integrator, p, t) = embed_project!(M, u, u)
                sol = solve(
                    pr, alg; dt = dt, adaptive = false,
                    stage_limiter = project_limiter!, step_limiter = project_limiter!,
                )
                @test sol.u ≈ sol_ref.u
            end
        end

        @testset "adaptive CG2_3" begin
            alg = manifold_to_alg_cg23(M)
            project_limiter!(u, integrator, p, t) = embed_project!(M, u, u)
            sol_ref = solve(prob, alg)
            sol = solve(prob, alg; stage_limiter = project_limiter!, step_limiter = project_limiter!)
            @test sol.t ≈ sol_ref.t
            @test sol.u ≈ sol_ref.u
        end
    end

    @testset "vector transport times" begin
        # Records every evaluation of the vector field and every vector transport, to check
        # that `t_from` is the time at which the transported vector was evaluated and that
        # vectors transported to an intermediate stage point use the time of that stage.
        struct RecordingTransport <: ManifoldDiffEq.AbstractVectorTransportOperator
            log::Vector{Any}
        end
        function (vto::RecordingTransport)(M, p, X, q, params, t_from, t_to)
            push!(vto.log, (:vt, copy(X), t_from, t_to))
            return vector_transport_to(M, p, X, q)
        end

        M = Sphere(2)
        u0 = [0.0, 1.0, 0.0]
        dt = 0.25
        # (algorithm, number of stages, solver keyword arguments)
        cases = [
            (manifold_to_alg_cg2(M), 2, (; adaptive = false)),
            (manifold_to_alg_cg23(M), 3, (; adaptive = false)),
            # large tolerances so that the single step is accepted; covers the error estimate
            (manifold_to_alg_cg23(M), 3, (; adaptive = true, abstol = 1.0e3, reltol = 1.0e3)),
            (manifold_to_alg_cg3(M), 3, (; adaptive = false)),
            (manifold_to_alg_cg4a(M), 5, (; adaptive = false)),
        ]
        for (alg, nstages, kwargs) in cases
            @testset "$(nameof(typeof(alg))), $(kwargs)" begin
                log = Any[]
                A = FrozenManifoldDiffEqOperator{Float64}(
                    function (u, p, t)
                        X = (1 + t) * cross(u, [1.0, 0.0, 0.0])
                        push!(log, (:f, copy(X), t))
                        return X
                    end,
                    RecordingTransport(log),
                )
                # a single step from 0 to dt
                prob = ManifoldODEProblem(A, u0, (0.0, dt), M)
                sol = solve(prob, alg; dt = dt, kwargs...)
                @test sol.t ≈ [0.0, dt]
                # skip the initial FSAL evaluation
                events = log[2:end]
                @test count(e -> e[1] === :f, events) == nstages
                last_f = findlast(e -> e[1] === :f, events)
                n_final = 0
                for (i, e) in enumerate(events)
                    e[1] === :vt || continue
                    _, X, t_from, t_to = e
                    src = findlast(ev -> ev[1] === :f && isapprox(ev[2], X), events[1:(i - 1)])
                    @test src !== nothing && events[src][3] ≈ t_from
                    if i < last_f
                        # transport to an intermediate stage point
                        next_f = findnext(ev -> ev[1] === :f, events, i + 1)
                        @test events[next_f][3] ≈ t_to
                    else
                        # transport during the final update from t to t + dt
                        n_final += 1
                        @test t_to ≈ dt
                    end
                end
                @test n_final > 0
            end
        end
    end

    @testset "saveat" begin
        M = Sphere(2)
        alg = ManifoldDiffEq.CG2_3(M, ExponentialRetraction())
        A = FrozenManifoldDiffEqOperator{Float64}() do u, p, t
            return cross(u, [1.0, 0.0, 0.0])
        end
        u0 = [0.0, 1.0, 0.0]
        prob = ManifoldODEProblem(A, u0, (0, 2.0), M)
        saveat = [0.0, 0.2, 2.0]
        sol = solve(prob, alg; saveat = saveat)
        @test sol.t ≈ saveat
    end
end
