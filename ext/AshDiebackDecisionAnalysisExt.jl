"""
    AshDiebackDecisionAnalysisExt

Weak-dependency extension bridging `AshDieback.jl` (CeCILL v2.1) with `DecisionAnalysis.jl`
(MIT). The core `EcologicalInterfaces` adapter verbs (`with_parameters`, `apply_action`,
`simulate`, `outcome`, `parameter_draws`, `draw_weights`) are implemented directly in
`AshDieback.jl`; this extension adds `DecisionAnalysis` convenience builders
(`ash_sample_belief`, `ash_utility`, `ash_decision_problem`) and the binomial quadrat
surveillance study design (`ash_survey_study` / `AshSurveyStudy <: AbstractStudyDesign`) for
EVSI computation.

Licence boundary: `AshDieback.jl` consumes the MIT-licensed `DecisionAnalysis.jl` strictly as
an optional weak dependency; `DecisionAnalysis.jl` carries no reference to `AshDieback.jl`.
"""
module AshDiebackDecisionAnalysisExt

using AshDieback: AshDieback, AMISResult, AbstractDiffusionAlgorithm, AbstractIntervention,
                  AshDiebackPosterior, AshDiebackProblem, AshDiebackSolution,
                  AshManagementAction, GammaMHTransition, HostProblem, HostSolution,
                  ManagedHostProblem, SparseCrankNicolson, constant_host, host_years, solve,
                  survey_years, symptom_share
using DecisionAnalysis: DecisionAnalysis, AbstractRegression, AbstractStudyDesign,
                        DecisionProblem, FunctionUtility, SampleBelief, SplineRegression,
                        SummaryStatistics, outcomes, payoff_table
using Distributions: Binomial
using EcologicalInterfaces: AbstractUtility, NoIntervention, draw_weights, parameter_draws,
                            with_parameters
using Random: AbstractRNG, Xoshiro

# ─── SampleBelief & utility builders ──────────────────────────────────────────

function _ash_sample_belief(source::SampleBelief, ::Nothing; names=nothing, labels=nothing)
    return source
end

function _ash_sample_belief(res::AMISResult, post::Union{Nothing,AshDiebackPosterior};
                            names=nothing, labels=nothing)
    draws = post === nothing ? parameter_draws(res; names) : parameter_draws(res, post)
    weights = draw_weights(res)
    return labels === nothing ? SampleBelief(draws; weights) :
           SampleBelief(draws; weights, labels)
end

function _ash_sample_belief(chain::AbstractVector{GammaMHTransition},
                            post::Union{Nothing,AshDiebackPosterior};
                            names=nothing, labels=nothing)
    draws = post === nothing ? parameter_draws(chain; names) : parameter_draws(chain, post)
    weights = draw_weights(chain)
    return labels === nothing ? SampleBelief(draws; weights) :
           SampleBelief(draws; weights, labels)
end

function _ash_sample_belief(source, ::Union{Nothing,AshDiebackPosterior};
                            names=nothing, labels=nothing)
    return labels === nothing ? SampleBelief(source) : SampleBelief(source; labels)
end

function _ash_utility(; metric::Symbol=:live_host, benefit_weight::Real=1.0,
                      cost_weight::Real=1.0, fn=nothing)
    bw = Float64(benefit_weight)
    cw = Float64(cost_weight)
    isfinite(bw) ||
        throw(ArgumentError("benefit_weight must be finite, got $benefit_weight"))
    (isfinite(cw) && cw >= 0.0) ||
        throw(ArgumentError("cost_weight must be finite and nonnegative, got $cost_weight"))
    if fn !== nothing
        return FunctionUtility(o -> Float64(fn(o)); name=:ash_custom)
    end
    return FunctionUtility(; name=metric) do o
        haskey(o, metric) ||
            throw(ArgumentError("outcome $(keys(o)) has no field :$metric"))
        cost = haskey(o, :management_cost) ? Float64(o.management_cost) : 0.0
        return bw * Float64(getproperty(o, metric)) - cw * cost
    end
end

function _normalise_actions(actions)
    if actions isa NamedTuple
        return Pair{Symbol,Any}[Symbol(k) => v for (k, v) in pairs(actions)]
    elseif actions isa AbstractDict
        return Pair{Symbol,Any}[Symbol(k) => v for (k, v) in pairs(actions)]
    end
    out = Pair{Symbol,Any}[]
    for (i, item) in enumerate(actions)
        if item isa Pair
            push!(out, Symbol(first(item)) => last(item))
        elseif item isa NoIntervention
            push!(out, :no_intervention => item)
        elseif item isa AshManagementAction
            push!(out, item.name => item)
        else
            push!(out, Symbol(:action_, i) => item)
        end
    end
    return out
end

function _needs_host_lift(act_pairs)
    for (_, act) in act_pairs
        if act isa AbstractIntervention || act isa AshManagementAction ||
           (act isa AbstractVector && any(x -> x isa AbstractIntervention, act))
            return true
        end
    end
    return false
end

function _ash_decision_problem(prob, actions, draws;
                               utility=nothing, metric::Symbol=:live_host,
                               benefit_weight::Real=1.0, cost_weight::Real=1.0,
                               replicates::Integer=1, seed::Integer=1,
                               baseline=nothing, feasible=nothing,
                               belief=nothing, post=nothing)
    act_pairs = _normalise_actions(actions)
    isempty(act_pairs) && throw(ArgumentError("actions must be non-empty"))
    base_prob = if prob isa AshDiebackProblem && _needs_host_lift(act_pairs)
        HostProblem(prob, constant_host())
    else
        prob
    end
    sample_bel = _ash_sample_belief(draws, post)
    tbl = outcomes(base_prob, act_pairs, sample_bel;
                   replicates=Int(replicates), seed=Int(seed), on_error=:throw)
    u = if utility === nothing
        default_metric = base_prob isa AshDiebackProblem && metric === :live_host ?
                         :uninfected_host : metric
        _ash_utility(; metric=default_metric, benefit_weight, cost_weight)
    elseif utility isa AbstractUtility
        utility
    else
        FunctionUtility(o -> Float64(utility(o)); name=:ash_custom)
    end
    pt = payoff_table(tbl, u)
    bel = belief === nothing ? SampleBelief(tbl) : belief
    base_sym = baseline === nothing ? nothing : Symbol(baseline)
    return DecisionProblem(pt, bel; feasible, baseline=base_sym)
end

# ─── Binomial quadrat surveillance study (EVSI) ───────────────────────────────

struct AshSurveyData
    counts::Matrix{Int}
    n_trees::Int
end

struct AshSurveyStudy{P,A<:AbstractDiffusionAlgorithm} <: AbstractStudyDesign
    prob::P
    quadrats::Vector{Tuple{Int,Int}}
    years::Vector{Int}
    trees_per_quadrat::Int
    alg::A
end

_ash_data(prob::AshDiebackProblem) = prob.data
_ash_data(hp::HostProblem) = hp.prob.data
_ash_data(mp::ManagedHostProblem) = mp.problem.prob.data

_ash_survey_years(prob::AshDiebackProblem) = collect(survey_years(prob.settings))
_ash_survey_years(hp::HostProblem) = collect(survey_years(hp.prob.settings))
_ash_survey_years(mp::ManagedHostProblem) = collect(survey_years(mp.problem.prob.settings))

function _ash_survey_study(prob;
                           quadrats=nothing,
                           cells=nothing,
                           years=nothing,
                           trees_per_quadrat::Integer=30,
                           alg::AbstractDiffusionAlgorithm=SparseCrankNicolson())
    prob isa Union{AshDiebackProblem,HostProblem,ManagedHostProblem} ||
        throw(ArgumentError("prob must be an AshDiebackProblem, HostProblem, or ManagedHostProblem; got $(typeof(prob))"))
    trees_per_quadrat >= 1 ||
        throw(ArgumentError("trees_per_quadrat must be at least 1, got $trees_per_quadrat"))
    data = _ash_data(prob)
    ash = data.ash_density
    nx, ny = size(ash)

    qs = if quadrats !== nothing
        out = Tuple{Int,Int}[(Int(q[1]), Int(q[2])) for q in quadrats]
        for (i, j) in out
            (1 <= i <= nx && 1 <= j <= ny) ||
                throw(ArgumentError("quadrat ($i, $j) out of grid bounds ($nx, $ny)"))
        end
        out
    elseif cells !== nothing
        size(cells) == (nx, ny) ||
            throw(ArgumentError("cells mask has size $(size(cells)), expected ($nx, $ny)"))
        Tuple{Int,Int}[(i, j) for j in 1:ny for i in 1:nx if cells[i, j] && ash[i, j] > 0]
    else
        Tuple{Int,Int}[(i, j) for j in 1:ny for i in 1:nx if ash[i, j] > 0]
    end
    isempty(qs) && throw(ArgumentError("ash_survey_study selected no quadrats with ash"))

    avail = _ash_survey_years(prob)
    ys = years === nothing ? [last(avail)] : Int[Int(y) for y in years]
    isempty(ys) && throw(ArgumentError("years must be non-empty"))
    for y in ys
        y in avail ||
            throw(ArgumentError("survey year $y not in problem survey years $(first(avail)):$(last(avail))"))
    end
    return AshSurveyStudy(prob, qs, ys, Int(trees_per_quadrat), alg)
end

function _survey_probabilities(s::AshSurveyStudy, θ)
    p_θ = with_parameters(s.prob, θ)
    sol = p_θ isa ManagedHostProblem ? solve(p_θ.problem, s.alg) : solve(p_θ, s.alg)
    nq = length(s.quadrats)
    ny = length(s.years)
    Q = Matrix{Float64}(undef, nq, ny)
    if sol isa AshDiebackSolution
        syears = survey_years(sol.prob.settings)
        for (yj, yr) in enumerate(s.years)
            l = yr - first(syears) + 1
            for (qi, (i, j)) in enumerate(s.quadrats)
                Q[qi, yj] = clamp(Float64(sol.symptoms[i, j, l]), 0.0, 1.0)
            end
        end
    else
        hyears = host_years(sol)
        qshare = symptom_share(sol)
        for (yj, yr) in enumerate(s.years)
            l = yr - first(hyears) + 1
            for (qi, (i, j)) in enumerate(s.quadrats)
                Q[qi, yj] = clamp(Float64(qshare[i, j, l]), 0.0, 1.0)
            end
        end
    end
    return Q
end

function DecisionAnalysis.simulate_study(rng::AbstractRNG, s::AshSurveyStudy, θ)
    Q = _survey_probabilities(s, θ)
    n = s.trees_per_quadrat
    counts = Matrix{Int}(undef, size(Q)...)
    @inbounds for idx in eachindex(Q)
        counts[idx] = rand(rng, Binomial(n, Q[idx]))
    end
    return AshSurveyData(counts, n)
end

function DecisionAnalysis.study_loglikelihood(s::AshSurveyStudy, data::AshSurveyData, θ)
    size(data.counts) == (length(s.quadrats), length(s.years)) ||
        throw(ArgumentError("survey data shape $(size(data.counts)) does not match study " *
                            "($(length(s.quadrats)), $(length(s.years)))"))
    Q = _survey_probabilities(s, θ)
    n = data.n_trees
    ll = 0.0
    @inbounds for idx in eachindex(Q)
        k = data.counts[idx]
        q = Q[idx]
        if q <= 0.0
            k == 0 || return -Inf
        elseif q >= 1.0
            k == n || return -Inf
        else
            k > 0 && (ll += k * log(q))
            k < n && (ll += (n - k) * log1p(-q))
        end
    end
    return ll
end

function _ash_survey_summary(data::AshSurveyData)
    props = Float64.(data.counts) ./ Float64(data.n_trees)
    mean_prop = sum(props) / length(props)
    if size(props, 2) > 1
        late_prop = sum(view(props, :, size(props, 2))) / size(props, 1)
        return (; mean_prevalence=mean_prop, late_prevalence=late_prop)
    end
    return (; mean_prevalence=mean_prop)
end

function DecisionAnalysis.SummaryStatistics(belief::Union{SampleBelief,DecisionProblem},
                                            design::AshSurveyStudy;
                                            seed::Union{Nothing,Integer}=nothing,
                                            regression::AbstractRegression=SplineRegression())
    seed === nothing && throw(ArgumentError("give `seed`"))
    rng = Xoshiro(seed)
    b = belief isa SampleBelief ? belief : belief.belief
    n = length(b.weights)
    cols = b.draws
    ks = keys(cols)
    summaries = map(1:n) do i
        θ = NamedTuple{ks}(Tuple(getfield(cols, k)[i] for k in ks))
        return _ash_survey_summary(DecisionAnalysis.simulate_study(rng, design, θ))
    end
    return SummaryStatistics(summaries; regression)
end

function DecisionAnalysis.study_posterior(::AbstractRNG, ::AshSurveyStudy, data, prior;
                                          draws::Integer=1000)
    throw(ArgumentError("AshSurveyStudy has no closed-form conjugate posterior; use " *
                        "SummaryStatistics or ImportanceSampling"))
end

end # module AshDiebackDecisionAnalysisExt
