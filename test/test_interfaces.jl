using EcologicalInterfaces: EcologicalInterfaces, AbstractEcologicalAction, NoIntervention,
                            no_intervention, with_parameters, apply_action, simulate, outcome,
                            parameter_draws, draw_weights
using LinearAlgebra: Diagonal
using Random: Xoshiro

@testset "EcologicalInterfaces adapter" begin
    prob = uniform_problem(; last_year = 2006)

    @testset "with_parameters (AshDiebackProblem)" begin
        p2 = with_parameters(prob, (beta_0 = 40.0, D = 10.0))
        @test p2.p.beta_0 == 40.0
        @test p2.p.D == 10.0
        @test p2.p.S_sat == prob.p.S_sat
        # Original problem must not be mutated
        @test prob.p.beta_0 == THETA_HOST[3]
        @test prob.p.D == THETA_HOST[5]

        # Settings update via NamedTuple (e.g. cap_exponent)
        p3 = with_parameters(prob, (beta_0 = 30.0, cap_exponent = 0.5))
        @test p3.p.beta_0 == 30.0
        @test p3.settings.cap_exponent == 0.5
        @test prob.settings.cap_exponent == 0.0

        # Vector / AshDiebackParameters draw
        θ_new = copy(THETA_HOST)
        θ_new[3] = 50.0
        p4 = with_parameters(prob, θ_new)
        @test p4.p.beta_0 == 50.0
    end

    @testset "apply_action, simulate, outcome (AshDiebackProblem)" begin
        @test apply_action(prob, nothing) === prob
        @test apply_action(prob, no_intervention) === prob
        @test apply_action(prob, NoIntervention()) === prob

        # Callable action
        p_fn = apply_action(prob, p -> with_parameters(p, (beta_0 = 15.0,)))
        @test p_fn.p.beta_0 == 15.0

        # NamedTuple action
        p_nt = apply_action(prob, (beta_0 = 12.0,))
        @test p_nt.p.beta_0 == 12.0

        # AbstractIntervention subtypes AbstractEcologicalAction
        fell = Fell(; years = 2003:2006, rate = 0.5)
        @test fell isa AbstractEcologicalAction
        hp_iv = apply_action(prob, fell)
        @test hp_iv isa HostProblem
        @test hp_iv.interventions == [fell]

        # Vector of interventions
        litter = ReduceLitter(; years = 2003:2006, effect = 0.4)
        hp_ivs = apply_action(prob, [fell, litter])
        @test hp_ivs isa HostProblem
        @test length(hp_ivs.interventions) == 2

        # Simulate and outcome
        sol = simulate(prob; rng = Xoshiro(1))
        @test sol isa AshDiebackSolution
        out1 = outcome(sol)
        out2 = outcome(prob, sol)
        @test out1 == out2
        @test out1 isa NamedTuple
        @test all(isfinite, values(out1))
        @test 0.0 <= out1.mean_prevalence <= 1.0
        @test 0.0 <= out1.weighted_prevalence <= 1.0
        @test out1.infected_host >= 0.0
        @test out1.uninfected_host >= 0.0
        @test out1.infected_host + out1.uninfected_host ≈ sum(prob.data.ash_density)

        @test_throws ArgumentError apply_action(prob, :unknown_action)
    end

    @testset "HostProblem adapter verbs" begin
        ash = HostClass(:ash; share = 1.0, mortality = 0.2)
        vax = vaccinated_class(ash; efficacy = 0.8)
        host = HostDynamics([ash, vax]; regeneration_rate = 0.05)
        hp = HostProblem(prob, host)

        # with_parameters updates both problem and host without mutation
        hp2 = with_parameters(hp, (beta_0 = 35.0, regeneration_rate = 0.2))
        @test hp2.prob.p.beta_0 == 35.0
        @test hp2.host.regeneration_rate == 0.2
        @test hp.prob.p.beta_0 == THETA_HOST[3]
        @test hp.host.regeneration_rate == 0.05

        @test apply_action(hp, nothing) === hp
        @test apply_action(hp, no_intervention) === hp

        # Single intervention & vector of interventions (non-mutating)
        v = Vaccinate(; from = :ash, to = :vaccinated_ash, years = 2002:2006, rate = 0.5)
        p_plant = PlantStock(; class = :ash, years = 2003:2006, rate = 0.2)
        f = Fell(; years = 2003:2006, rate = 0.3)
        r = ReduceLitter(; years = 2002:2006, effect = 0.5)

        hp_v = apply_action(hp, v)
        @test isempty(hp.interventions)
        @test hp_v.interventions == [v]

        hp_all = apply_action(hp, [v, p_plant, f, r])
        @test length(hp_all.interventions) == 4

        # NamedTuple action
        hp_nt = apply_action(hp, (interventions = [r], regeneration_rate = 0.1))
        @test hp_nt.interventions == [r]
        @test hp_nt.host.regeneration_rate == 0.1

        # Callable action
        hp_fn = apply_action(hp, h -> apply_action(h, r))
        @test hp_fn.interventions == [r]

        # Simulate & outcome: vaccination reduces disease deaths compared to no intervention
        sol_base = simulate(hp; rng = Xoshiro(42))
        sol_vax = simulate(hp_v; rng = Xoshiro(42))
        @test sol_base isa HostSolution
        out_base = outcome(hp, sol_base)
        out_vax = outcome(hp_v, sol_vax)
        @test out_base == outcome(sol_base)
        @test all(isfinite, values(out_base))
        @test all(isfinite, values(out_vax))
        @test out_base.live_host ≈ out_base.healthy + out_base.infected
        @test out_vax.applied_area > 0.0
        @test out_base.applied_area == 0.0
        @test out_vax.dead <= out_base.dead

        @test_throws ArgumentError apply_action(hp, :unknown_action)
    end

    @testset "parameter_draws and draw_weights" begin
        target = GaussianTarget(MvNormal([1.0, 2.0], [1.0 0.0; 0.0 1.0]))
        res = amis(Xoshiro(11), target, [0.0, 0.0], Matrix(Diagonal([4.0, 4.0]));
                   iterations = 2, samples = 20, threaded = false)
        draws = parameter_draws(res)
        w = draw_weights(res)
        @test draws isa NamedTuple
        @test keys(draws) == (:p1, :p2)
        @test length(draws.p1) == 40
        @test length(w) == 40
        @test all(>=(0), w)
        @test sum(w) ≈ 1.0

        named = parameter_draws(res; names = [:beta_0, :D])
        @test keys(named) == (:beta_0, :D)

        # AMIS + AshDiebackPosterior naming
        θ = REFERENCE["loglikelihood"]["parameters"][2]
        post = AshDiebackPosterior(AshDiebackProblem(DATA, θ), reduced_model_prior_ranges())
        # 5-dim synthetic AMISResult matching reduced_model_prior_ranges()
        X5 = repeat(θ[post.free], 1, 5)
        res5 = AMISResult([X5], [zeros(5)], [fill(0.2, 5)], [θ[post.free]], [Matrix(Diagonal(ones(5)))])
        draws5 = parameter_draws(res5, post)
        @test keys(draws5) == Tuple(free_parameters(post))
        @test draw_weights(res5) ≈ fill(0.2, 5)

        # GammaMHTransition chain
        chain = [GammaMHTransition(θ[post.free], -10.0, true) for _ in 1:4]
        cdraws = parameter_draws(chain, post)
        cw = draw_weights(chain)
        @test keys(cdraws) == Tuple(free_parameters(post))
        @test length(cdraws.beta_0) == 4
        @test cw ≈ fill(0.25, 4)
    end
end
