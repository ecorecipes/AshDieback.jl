# Management action wrappers, spatial targeting helpers, and DecisionAnalysis.jl
# weak-dependency extension entry points.
#
# Licence boundary: AshDieback.jl is distributed under CeCILL v2.1. It consumes the MIT-licensed
# EcologicalInterfaces.jl (direct dependency) and DecisionAnalysis.jl (optional weak dependency);
# neither MIT package references AshDieback.jl.

"""
    AshManagementAction(name, interventions; unit_costs = zeros(length(interventions)),
                        fixed_cost = 0.0)
    AshManagementAction(interventions; name = :managed, unit_costs = zeros(length(interventions)),
                        fixed_cost = 0.0)
    AshManagementAction(iv::AbstractIntervention; name = Symbol(nameof(typeof(iv))),
                        unit_cost = 0.0, fixed_cost = 0.0)

A costed management action wrapping one or more [`AbstractIntervention`](@ref)s for decision
analysis.

- `interventions`: interventions applied sequentially each year (empty for a baseline action).
- `unit_costs`: cost per unit treated area for each intervention in `interventions`, matching
  the rows of `HostSolution.applied`.
- `fixed_cost`: fixed implementation or setup cost paid regardless of treated area.

When passed to `EcologicalInterfaces.apply_action` on a [`HostProblem`](@ref) (or
[`AshDiebackProblem`](@ref)), returns a [`ManagedHostProblem`](@ref) whose `outcome` records
`management_cost = fixed_cost + sum(unit_costs[i] * sum(applied_i))` alongside all standard
host-solution outcomes.
"""
struct AshManagementAction <: AbstractEcologicalAction
    name::Symbol
    interventions::Vector{AbstractIntervention}
    unit_costs::Vector{Float64}
    fixed_cost::Float64
    function AshManagementAction(name::Symbol,
                                 interventions::AbstractVector{<:AbstractIntervention},
                                 unit_costs::AbstractVector{<:Real},
                                 fixed_cost::Real)
        ivs = collect(AbstractIntervention, interventions)
        uc = collect(Float64, unit_costs)
        length(uc) == length(ivs) ||
            throw(ArgumentError("unit_costs length ($(length(uc))) must match interventions length ($(length(ivs)))"))
        all(c -> isfinite(c) && c >= 0.0, uc) ||
            throw(ArgumentError("unit_costs must be finite and nonnegative, got $uc"))
        fc = Float64(fixed_cost)
        (isfinite(fc) && fc >= 0.0) ||
            throw(ArgumentError("fixed_cost must be finite and nonnegative, got $fixed_cost"))
        return new(name, ivs, uc, fc)
    end
end

function AshManagementAction(name::Symbol,
                             interventions::AbstractVector{<:AbstractIntervention};
                             unit_costs::AbstractVector{<:Real}=zeros(Float64,
                                                                      length(interventions)),
                             fixed_cost::Real=0.0)
    return AshManagementAction(name, interventions, unit_costs, fixed_cost)
end

function AshManagementAction(interventions::AbstractVector{<:AbstractIntervention};
                             name::Symbol=:managed,
                             unit_costs::AbstractVector{<:Real}=zeros(Float64,
                                                                      length(interventions)),
                             fixed_cost::Real=0.0)
    return AshManagementAction(name, interventions, unit_costs, fixed_cost)
end

function AshManagementAction(iv::AbstractIntervention;
                             name::Symbol=Symbol(nameof(typeof(iv))),
                             unit_cost::Real=0.0,
                             fixed_cost::Real=0.0)
    return AshManagementAction(name, AbstractIntervention[iv], Float64[Float64(unit_cost)],
                               fixed_cost)
end

"""
    ManagedHostProblem(problem::HostProblem; unit_costs = zeros(length(problem.interventions)),
                       fixed_cost = 0.0, cost_offset = 0)

A [`HostProblem`](@ref) annotated with intervention unit costs and a fixed implementation cost.
Returned by `EcologicalInterfaces.apply_action(hp, action::AshManagementAction)`. Calling
`EcologicalInterfaces.outcome` on its solution evaluates `management_cost` from `sol.applied`
in addition to every standard [`HostSolution`](@ref) outcome field.
"""
struct ManagedHostProblem{P<:HostProblem}
    problem::P
    unit_costs::Vector{Float64}
    fixed_cost::Float64
    cost_offset::Int
    function ManagedHostProblem(problem::P,
                                unit_costs::AbstractVector{<:Real},
                                fixed_cost::Real,
                                cost_offset::Integer) where {P<:HostProblem}
        uc = collect(Float64, unit_costs)
        off = Int(cost_offset)
        off >= 0 || throw(ArgumentError("cost_offset must be nonnegative, got $off"))
        off + length(uc) <= length(problem.interventions) ||
            throw(ArgumentError("cost_offset ($off) + length(unit_costs) ($(length(uc))) " *
                                "exceeds number of interventions ($(length(problem.interventions)))"))
        all(c -> isfinite(c) && c >= 0.0, uc) ||
            throw(ArgumentError("unit_costs must be finite and nonnegative, got $uc"))
        fc = Float64(fixed_cost)
        (isfinite(fc) && fc >= 0.0) ||
            throw(ArgumentError("fixed_cost must be finite and nonnegative, got $fixed_cost"))
        return new{P}(problem, uc, fc, off)
    end
end

function ManagedHostProblem(problem::HostProblem;
                            unit_costs::AbstractVector{<:Real}=zeros(Float64,
                                                                     length(problem.interventions)),
                            fixed_cost::Real=0.0,
                            cost_offset::Integer=0)
    return ManagedHostProblem(problem, unit_costs, fixed_cost, cost_offset)
end

"""
    target_cells(source; min_density = 0.0, x_range = nothing, y_range = nothing) -> BitMatrix

Build a spatial targeting mask for [`Vaccinate`](@ref), [`PlantStock`](@ref), [`Fell`](@ref),
[`ReduceLitter`](@ref), or [`ash_survey_study`](@ref). `source` may be a [`PEOCData`](@ref),
[`AshDiebackProblem`](@ref), [`HostProblem`](@ref), or [`ManagedHostProblem`](@ref).

Selects quadrats `(i, j)` where `ash_density[i, j] > min_density` and, when supplied,
`i in x_range` and `j in y_range`.
"""
function target_cells(data::PEOCData;
                      min_density::Real=0.0,
                      x_range::Union{Nothing,AbstractUnitRange{<:Integer}}=nothing,
                      y_range::Union{Nothing,AbstractUnitRange{<:Integer}}=nothing)
    (isfinite(min_density) && min_density >= 0.0) ||
        throw(ArgumentError("min_density must be finite and nonnegative, got $min_density"))
    ash = data.ash_density
    nx, ny = size(ash)
    mask = falses(nx, ny)
    xs = x_range === nothing ? (1:nx) : x_range
    ys = y_range === nothing ? (1:ny) : y_range
    for j in ys, i in xs
        if 1 <= i <= nx && 1 <= j <= ny && ash[i, j] > min_density
            mask[i, j] = true
        end
    end
    return mask
end

target_cells(prob::AshDiebackProblem; kwargs...) = target_cells(prob.data; kwargs...)
target_cells(hp::HostProblem; kwargs...) = target_cells(hp.prob.data; kwargs...)
target_cells(mp::ManagedHostProblem; kwargs...) = target_cells(mp.problem; kwargs...)

# ─── DecisionAnalysis weak-dependency extension entry points ──────────────────
# Dispatched through Base.get_extension to avoid method overwriting and piracy.

const _NEEDS_DA = "requires DecisionAnalysis.jl: load it first with `using DecisionAnalysis`"

function _require_da_ext(fn::Symbol)
    ext = Base.get_extension(AshDieback, :AshDiebackDecisionAnalysisExt)
    ext === nothing && throw(ArgumentError("$fn $_NEEDS_DA"))
    return ext
end

"""
    ash_sample_belief(source, post = nothing; names = nothing, labels = nothing)

Convert an [`AMISResult`](@ref), a vector of [`GammaMHTransition`](@ref)s, or a Tables.jl
table of parameter draws into a `DecisionAnalysis.SampleBelief`. Importance weights from
[`AMISResult`](@ref) are preserved and normalised automatically; when `post`
([`AshDiebackPosterior`](@ref)) is supplied, free parameter names are attached via
[`free_parameters`](@ref). Requires `using DecisionAnalysis`.
"""
function ash_sample_belief(source, post=nothing; names=nothing, labels=nothing)
    ext = _require_da_ext(:ash_sample_belief)
    return ext._ash_sample_belief(source, post; names, labels)
end

"""
    ash_utility(; metric = :live_host, benefit_weight = 1.0, cost_weight = 1.0, fn = nothing)

Construct a `DecisionAnalysis.FunctionUtility` (subtyping `EcologicalInterfaces.AbstractUtility`)
for ash dieback management outcomes.

By default, evaluates `benefit_weight * o[metric] - cost_weight * o.management_cost` (using
`0.0` for `management_cost` when absent). Pass `fn = o -> ...` for a custom scalar objective.
Requires `using DecisionAnalysis`.
"""
function ash_utility(; metric::Symbol=:live_host, benefit_weight::Real=1.0,
                     cost_weight::Real=1.0, fn=nothing)
    ext = _require_da_ext(:ash_utility)
    return ext._ash_utility(; metric, benefit_weight, cost_weight, fn)
end

"""
    ash_decision_problem(prob, actions, draws; utility = nothing, metric = :live_host,
                         benefit_weight = 1.0, cost_weight = 1.0, replicates = 1,
                         seed = 1, baseline = nothing, feasible = nothing,
                         belief = nothing, post = nothing)

Build a `DecisionAnalysis.DecisionProblem` for an [`AshDiebackProblem`](@ref),
[`HostProblem`](@ref), or [`ManagedHostProblem`](@ref) by running `DecisionAnalysis.outcomes`
across `actions` and parameter `draws` with seeded common random numbers (CRN).

`draws` may be a `DecisionAnalysis.SampleBelief`, an [`AMISResult`](@ref), a
[`GammaMHTransition`](@ref) chain, or any Tables.jl table of parameter draws. When `prob` is an
[`AshDiebackProblem`](@ref) and `actions` includes any [`AbstractIntervention`](@ref) or
[`AshManagementAction`](@ref), `prob` is lifted to `HostProblem(prob, constant_host())` so
baseline and intervention runs share an identical outcome schema. Requires
`using DecisionAnalysis`.
"""
function ash_decision_problem(prob, actions, draws;
                              utility=nothing, metric::Symbol=:live_host,
                              benefit_weight::Real=1.0, cost_weight::Real=1.0,
                              replicates::Integer=1, seed::Integer=1,
                              baseline=nothing, feasible=nothing,
                              belief=nothing, post=nothing)
    ext = _require_da_ext(:ash_decision_problem)
    return ext._ash_decision_problem(prob, actions, draws; utility, metric, benefit_weight,
                                     cost_weight, replicates, seed, baseline, feasible,
                                     belief, post)
end

"""
    ash_survey_study(prob; quadrats = nothing, cells = nothing, years = nothing,
                     trees_per_quadrat = 30, alg = SparseCrankNicolson())

Construct an `AshSurveyStudy <: DecisionAnalysis.AbstractStudyDesign` representing binomial
ash-dieback symptom surveillance across targeted `quadrats` (or boolean mask `cells`) and
survey `years`, inspecting `trees_per_quadrat` trees per quadrat-year visit.

Supports `DecisionAnalysis.simulate_study`, exact binomial
`DecisionAnalysis.study_loglikelihood` (for `ImportanceSampling` EVSI), and
`DecisionAnalysis.SummaryStatistics` (for regression-based EVSI). Requires
`using DecisionAnalysis`.
"""
function ash_survey_study(prob; quadrats=nothing, cells=nothing, years=nothing,
                          trees_per_quadrat::Integer=30,
                          alg::AbstractDiffusionAlgorithm=SparseCrankNicolson())
    ext = _require_da_ext(:ash_survey_study)
    return ext._ash_survey_study(prob; quadrats, cells, years, trees_per_quadrat, alg)
end
