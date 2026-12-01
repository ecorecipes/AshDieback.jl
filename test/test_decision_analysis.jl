using DecisionAnalysis: DecisionAnalysis, DecisionProblem, ImportanceSampling,
                        MaxExpectedUtility,
                        Maximin, MinimaxRegret, OutcomeTable, SampleAverage, SampleBelief,
                        ScenarioSet, SummaryStatistics, VOIEstimate, action_labels, decide,
                        evpi, evsi, expected_utility_estimates, no_intervention, outcomes,
                        payoff_table, run_counts, simulate_study, study_loglikelihood,
                        study_posterior
using LinearAlgebra: Diagonal
using Random: Xoshiro

@testset "DecisionAnalysis extension" begin
    prob = uniform_problem(; last_year=2008)
    ash = HostClass(:ash; share=1.0, mortality=0.25)
    vax = vaccinated_class(ash; efficacy=0.85)
    tol = HostClass(:tolerant; share=0.0, susceptibility=0.2, mortality=0.05)
    host = HostDynamics([ash, vax, tol]; regeneration_rate=0.05)
    hp = HostProblem(prob, host)

    @testset "target_cells and AshManagementAction" begin
        all_mask = target_cells(hp)
        @test size(all_mask) == size(prob.data.ash_density)
        @test all(all_mask)
        sub_mask = target_cells(hp; x_range=1:2, y_range=1:2)
        @test count(sub_mask) == 4
        @test !sub_mask[3, 3]
        @test target_cells(prob; min_density=1.0) == falses(size(prob.data.ash_density))

        v_act = AshManagementAction(Vaccinate(; from=:ash, to=:vaccinated_ash,
                                              years=2002:2008, rate=0.5,
                                              cells=sub_mask);
                                    name=:targeted_vax, unit_cost=0.4,
                                    fixed_cost=0.25)
        mp = DecisionAnalysis.apply_action(hp, v_act)
        @test mp isa ManagedHostProblem
        sol_mp = DecisionAnalysis.simulate(mp; rng=Xoshiro(7))
        out_mp = DecisionAnalysis.outcome(mp, sol_mp)
        @test out_mp.management_cost ≈ 0.25 + 0.4 * sum(sol_mp.applied)
        @test out_mp.applied_area > 0.0
        @test isempty(hp.interventions)

        @test_throws ArgumentError AshManagementAction(:bad,
                                                       [Fell(; years=2002:2008, rate=0.3)];
                                                       unit_costs=[1.0, 2.0])
        @test_throws ArgumentError AshManagementAction(Fell(; years=2002:2008, rate=0.3);
                                                       unit_cost=-0.1)
    end

    @testset "DecisionAnalysis.outcomes, expected utility, EVPI, and robust rules" begin
        sub_mask = target_cells(hp; x_range=1:2)
        actions = [:bau => no_intervention,
                   :vaccinate => AshManagementAction(Vaccinate(; from=:ash,
                                                               to=:vaccinated_ash,
                                                               years=2002:2008, rate=0.55);
                                                     name=:vaccinate, unit_cost=0.15,
                                                     fixed_cost=0.10),
                   :targeted_vax => AshManagementAction(Vaccinate(; from=:ash,
                                                                  to=:vaccinated_ash,
                                                                  years=2002:2008,
                                                                  rate=0.55,
                                                                  cells=sub_mask);
                                                        name=:targeted_vax, unit_cost=0.15,
                                                        fixed_cost=0.05),
                   :plant_tolerant => AshManagementAction(PlantStock(; class=:tolerant,
                                                                     years=2003:2008,
                                                                     rate=0.25);
                                                          name=:plant_tolerant,
                                                          unit_cost=0.12,
                                                          fixed_cost=0.05),
                   :fell_litter => AshManagementAction(:fell_litter,
                                                       AbstractIntervention[Fell(;
                                                                                 years=2003:2008,
                                                                                 rate=0.3),
                                                                            ReduceLitter(;
                                                                                         years=2002:2008,
                                                                                         effect=0.6)];
                                                       unit_costs=[0.08, 0.04],
                                                       fixed_cost=0.08)]

        # Parameter draws spanning low to high spore pressure
        draws = (beta_0=[4.0, 10.0, 18.0, 28.0, 42.0, 60.0],
                 r_symp=[1500.0, 1200.0, 1000.0, 900.0, 800.0, 700.0])

        tbl1 = outcomes(hp, actions, draws; replicates=2, seed=2026, on_error=:throw)
        tbl2 = outcomes(hp, actions, draws; replicates=2, seed=2026, on_error=:throw)
        @test tbl1 isa OutcomeTable
        @test run_counts(tbl1) == (runs=60, ok=60, failed=0, absent=0)
        @test tbl1.values == tbl2.values
        @test action_labels(tbl1) ==
              [:bau, :vaccinate, :targeted_vax, :plant_tolerant, :fell_litter]

        u = ash_utility(; metric=:live_host, benefit_weight=1.0, cost_weight=1.0)
        pt = payoff_table(tbl1, u)
        dp = DecisionProblem(pt, SampleBelief(tbl1); baseline=:bau)
        @test dp isa DecisionProblem

        eu_res = decide(dp, MaxExpectedUtility())
        @test !isempty(eu_res.chosen)
        @test all(isfinite, eu_res.scores)
        eu_est = expected_utility_estimates(dp)
        @test length(eu_est) == 5
        @test all(e -> isfinite(e.value) && isfinite(e.standard_error), eu_est)
        @test [e.value for e in eu_est] ≈ eu_res.scores atol = 1e-12

        v_evpi = evpi(dp)
        @test isfinite(v_evpi) && v_evpi >= -1e-12
        v_evpi_est = evpi(dp, SampleAverage())
        @test v_evpi_est isa VOIEstimate
        @test v_evpi_est.value ≈ v_evpi atol = 1e-10

        # Robust decision rules over deep uncertainty
        dp_robust = DecisionProblem(pt, ScenarioSet(DecisionAnalysis.state_labels(tbl1));
                                    baseline=:bau)
        mm_res = decide(dp_robust, Maximin())
        mr_res = decide(dp_robust, MinimaxRegret())
        @test !isempty(mm_res.chosen)
        @test !isempty(mr_res.chosen)
        @test all(isfinite, mr_res.scores)

        # Convenience builder matches direct pipeline and handles AshDiebackProblem lifting
        dp_conv = ash_decision_problem(hp, actions, draws; utility=u, seed=2026,
                                       baseline=:bau)
        @test dp_conv.payoff.Q ≈ dp.payoff.Q atol = 1e-12

        dp_lifted = ash_decision_problem(prob,
                                         [:bau => no_intervention,
                                          :litter => ReduceLitter(; years=2002:2008,
                                                                  effect=0.5)],
                                         draws; metric=:live_host, seed=11,
                                         baseline=:bau)
        @test dp_lifted isa DecisionProblem
        @test all(isfinite, dp_lifted.payoff.Q)
    end

    @testset "ash_sample_belief from AMISResult and GammaMHTransition" begin
        θ = REFERENCE["loglikelihood"]["parameters"][2]
        post = AshDiebackPosterior(AshDiebackProblem(DATA, θ), reduced_model_prior_ranges())
        X5 = repeat(θ[post.free], 1, 6)
        res5 = AMISResult([X5], [zeros(6)], [[0.1, 0.2, 0.3, 0.15, 0.15, 0.1]],
                          [θ[post.free]], [Matrix(Diagonal(ones(5)))])
        bel_amis = ash_sample_belief(res5, post)
        @test bel_amis isa SampleBelief
        @test length(bel_amis) == 6
        @test sum(bel_amis.weights) ≈ 1.0
        @test keys(bel_amis.draws) == Tuple(free_parameters(post))

        chain = [GammaMHTransition(θ[post.free], -10.0, true) for _ in 1:4]
        bel_mh = ash_sample_belief(chain, post)
        @test bel_mh isa SampleBelief
        @test length(bel_mh) == 4
        @test bel_mh.weights ≈ fill(0.25, 4)
    end

    @testset "ash_survey_study EVSI (SummaryStatistics and ImportanceSampling)" begin
        # 24 draws spanning low to high transmission so action choice varies across draws
        rng_d = Xoshiro(99)
        n_draws = 24
        beta_vals = collect(range(2.0, 55.0; length=n_draws))
        draws = (; beta_0=beta_vals,
                 r_symp=900.0 .+ 300.0 .* rand(rng_d, n_draws))

        actions = [:bau => no_intervention,
                   :vaccinate => AshManagementAction(Vaccinate(; from=:ash,
                                                               to=:vaccinated_ash,
                                                               years=2002:2008, rate=0.7);
                                                     name=:vaccinate, unit_cost=0.25,
                                                     fixed_cost=0.4)]
        dp = ash_decision_problem(hp, actions, draws;
                                  utility=ash_utility(; metric=:live_host,
                                                      benefit_weight=1.0,
                                                      cost_weight=1.0),
                                  seed=42, baseline=:bau)
        v_evpi = evpi(dp)
        @test v_evpi >= 0.0

        study = ash_survey_study(hp; cells=target_cells(hp; x_range=1:2, y_range=1:2),
                                 years=[2004, 2006], trees_per_quadrat=40)
        θ1 = (; beta_0=beta_vals[1], r_symp=draws.r_symp[1])
        d1 = simulate_study(Xoshiro(12), study, θ1)
        d2 = simulate_study(Xoshiro(12), study, θ1)
        @test d1.counts == d2.counts
        @test size(d1.counts) == (4, 2)
        ll = study_loglikelihood(study, d1, θ1)
        @test isfinite(ll) && ll <= 0.0

        ss = SummaryStatistics(dp, study; seed=101)
        e_ss = evsi(dp, ss)
        @test e_ss isa VOIEstimate
        @test isfinite(e_ss.value)
        @test e_ss.value >= -1e-6

        is_study = ImportanceSampling(dp, study; seed=101, datasets=12)
        e_is = evsi(dp, is_study)
        @test e_is isa VOIEstimate
        @test isfinite(e_is.value)
        @test e_is.value >= -1e-6
        @test e_is.value <= v_evpi + 0.5

        @test_throws ArgumentError study_posterior(Xoshiro(1), study, d1, (;))
    end
end
