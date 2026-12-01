# EcologicalInterfaces.jl adapter verbs for AshDiebackProblem, HostProblem, AMISResult,
# and GammaMHTransition chains.

function _update_parameters(p::AshDiebackParameters, θ::NamedTuple)
    base = if hasproperty(θ, :p) && θ.p isa Union{AshDiebackParameters,AbstractVector}
        AshDiebackParameters(θ.p)
    else
        p
    end
    vals = map(parameter_names()) do k
        return hasproperty(θ, k) ? getproperty(θ, k) : getfield(base, k)
    end
    return AshDiebackParameters(promote(vals...)...)
end

function _update_settings(s::ModelSettings, θ::NamedTuple)
    base = (hasproperty(θ, :settings) && θ.settings isa ModelSettings) ? θ.settings : s
    fnames = fieldnames(ModelSettings)
    any(k -> hasproperty(θ, k), fnames) || return base
    return ModelSettings(;
                         (k => (hasproperty(θ, k) ? getproperty(θ, k) : getfield(base, k))
                          for k in fnames)...)
end

function _update_host(host::HostDynamics, θ::NamedTuple)
    base = (hasproperty(θ, :host) && θ.host isa HostDynamics) ? θ.host : host
    fnames = fieldnames(HostDynamics)
    any(k -> hasproperty(θ, k), fnames) || return base
    classes = hasproperty(θ, :classes) ? θ.classes : base.classes
    return HostDynamics(classes;
                        background_mortality=hasproperty(θ, :background_mortality) ?
                                             θ.background_mortality :
                                             base.background_mortality,
                        juvenile_years=hasproperty(θ, :juvenile_years) ? θ.juvenile_years :
                                       base.juvenile_years,
                        juvenile_mortality_factor=hasproperty(θ,
                                                              :juvenile_mortality_factor) ?
                                                  θ.juvenile_mortality_factor :
                                                  base.juvenile_mortality_factor,
                        juvenile_inoculum=hasproperty(θ, :juvenile_inoculum) ?
                                          θ.juvenile_inoculum : base.juvenile_inoculum,
                        regeneration_rate=hasproperty(θ, :regeneration_rate) ?
                                          θ.regeneration_rate : base.regeneration_rate,
                        heritability=hasproperty(θ, :heritability) ? θ.heritability :
                                     base.heritability)
end

function _coerce_interventions(x)
    x === nothing && return AbstractIntervention[]
    x isa NoIntervention && return AbstractIntervention[]
    x isa AbstractIntervention && return AbstractIntervention[x]
    if x isa AbstractVector
        return collect(AbstractIntervention, x)
    end
    throw(ArgumentError("interventions must be an AbstractIntervention, vector of interventions, NoIntervention, or nothing; got $(typeof(x))"))
end

# ─── with_parameters ──────────────────────────────────────────────────────────

function EcologicalInterfaces.with_parameters(prob::AshDiebackProblem, θ::NamedTuple)
    p_new = _update_parameters(prob.p, θ)
    s_new = _update_settings(prob.settings, θ)
    return remake(prob; p=p_new, settings=s_new)
end

function EcologicalInterfaces.with_parameters(prob::AshDiebackProblem,
                                              θ::Union{AshDiebackParameters,
                                                       AbstractVector{<:Real}})
    return remake(prob; p=AshDiebackParameters(θ))
end

function EcologicalInterfaces.with_parameters(hp::HostProblem, θ::NamedTuple)
    prob_new = EcologicalInterfaces.with_parameters(hp.prob, θ)
    host_new = _update_host(hp.host, θ)
    return HostProblem(prob_new, host_new; interventions=copy(hp.interventions))
end

function EcologicalInterfaces.with_parameters(hp::HostProblem,
                                              θ::Union{AshDiebackParameters,
                                                       AbstractVector{<:Real}})
    prob_new = EcologicalInterfaces.with_parameters(hp.prob, θ)
    return HostProblem(prob_new, hp.host; interventions=copy(hp.interventions))
end

function EcologicalInterfaces.with_parameters(mp::ManagedHostProblem, θ)
    hp_new = EcologicalInterfaces.with_parameters(mp.problem, θ)
    return ManagedHostProblem(hp_new, mp.unit_costs, mp.fixed_cost, mp.cost_offset)
end

# ─── apply_action ─────────────────────────────────────────────────────────────

EcologicalInterfaces.apply_action(prob::AshDiebackProblem, ::Nothing) = prob
EcologicalInterfaces.apply_action(prob::AshDiebackProblem, ::NoIntervention) = prob

function EcologicalInterfaces.apply_action(prob::AshDiebackProblem,
                                           action::AbstractIntervention)
    return HostProblem(prob, constant_host(); interventions=AbstractIntervention[action])
end

function EcologicalInterfaces.apply_action(prob::AshDiebackProblem,
                                           action::AshManagementAction)
    hp = HostProblem(prob, constant_host(); interventions=copy(action.interventions))
    return ManagedHostProblem(hp, action.unit_costs, action.fixed_cost, 0)
end

function EcologicalInterfaces.apply_action(prob::AshDiebackProblem,
                                           actions::AbstractVector{<:AbstractIntervention})
    isempty(actions) && return prob
    return HostProblem(prob, constant_host();
                       interventions=collect(AbstractIntervention, actions))
end

function EcologicalInterfaces.apply_action(prob::AshDiebackProblem, action::NamedTuple)
    prob_new = EcologicalInterfaces.with_parameters(prob, action)
    if hasproperty(action, :host) || hasproperty(action, :interventions) ||
       any(k -> hasproperty(action, k), fieldnames(HostDynamics))
        host_new = _update_host(constant_host(), action)
        ivs = hasproperty(action, :interventions) ?
              _coerce_interventions(action.interventions) :
              AbstractIntervention[]
        return HostProblem(prob_new, host_new; interventions=ivs)
    end
    return prob_new
end

function EcologicalInterfaces.apply_action(prob::AshDiebackProblem, action::Function)
    return action(prob)
end

function EcologicalInterfaces.apply_action(prob::AshDiebackProblem, action)
    applicable(action, prob) && return action(prob)
    throw(ArgumentError("unsupported action of type $(typeof(action)) for AshDiebackProblem"))
end

EcologicalInterfaces.apply_action(hp::HostProblem, ::Nothing) = hp
EcologicalInterfaces.apply_action(hp::HostProblem, ::NoIntervention) = hp

function EcologicalInterfaces.apply_action(hp::HostProblem, action::AbstractIntervention)
    return HostProblem(hp.prob, hp.host;
                       interventions=vcat(hp.interventions, AbstractIntervention[action]))
end

function EcologicalInterfaces.apply_action(hp::HostProblem, action::AshManagementAction)
    offset = length(hp.interventions)
    hp_new = HostProblem(hp.prob, hp.host;
                         interventions=vcat(hp.interventions, action.interventions))
    return ManagedHostProblem(hp_new, action.unit_costs, action.fixed_cost, offset)
end

function EcologicalInterfaces.apply_action(hp::HostProblem,
                                           actions::AbstractVector{<:AbstractIntervention})
    return HostProblem(hp.prob, hp.host;
                       interventions=vcat(hp.interventions,
                                          collect(AbstractIntervention, actions)))
end

function EcologicalInterfaces.apply_action(hp::HostProblem, action::NamedTuple)
    prob_new = EcologicalInterfaces.with_parameters(hp.prob, action)
    host_new = _update_host(hp.host, action)
    ivs = if hasproperty(action, :interventions)
        _coerce_interventions(action.interventions)
    else
        copy(hp.interventions)
    end
    return HostProblem(prob_new, host_new; interventions=ivs)
end

function EcologicalInterfaces.apply_action(hp::HostProblem, action::Function)
    return action(hp)
end

function EcologicalInterfaces.apply_action(hp::HostProblem, action)
    applicable(action, hp) && return action(hp)
    throw(ArgumentError("unsupported action of type $(typeof(action)) for HostProblem"))
end

EcologicalInterfaces.apply_action(mp::ManagedHostProblem, ::Nothing) = mp
EcologicalInterfaces.apply_action(mp::ManagedHostProblem, ::NoIntervention) = mp

function EcologicalInterfaces.apply_action(mp::ManagedHostProblem,
                                           action::AshManagementAction)
    base_hp = mp.problem
    n_existing = length(base_hp.interventions)
    pad = zeros(Float64, max(0, n_existing - (mp.cost_offset + length(mp.unit_costs))))
    hp_new = HostProblem(base_hp.prob, base_hp.host;
                         interventions=vcat(base_hp.interventions, action.interventions))
    return ManagedHostProblem(hp_new, vcat(mp.unit_costs, pad, action.unit_costs),
                              mp.fixed_cost + action.fixed_cost, mp.cost_offset)
end

function EcologicalInterfaces.apply_action(mp::ManagedHostProblem, action)
    hp_new = EcologicalInterfaces.apply_action(mp.problem, action)
    hp_new isa ManagedHostProblem && return hp_new
    return ManagedHostProblem(hp_new, mp.unit_costs, mp.fixed_cost, mp.cost_offset)
end

# ─── simulate ─────────────────────────────────────────────────────────────────

function EcologicalInterfaces.simulate(prob::AshDiebackProblem;
                                       rng::AbstractRNG=Random.default_rng(),
                                       alg::AbstractDiffusionAlgorithm=SparseCrankNicolson())
    return solve(prob, alg)
end

function EcologicalInterfaces.simulate(hp::HostProblem;
                                       rng::AbstractRNG=Random.default_rng(),
                                       alg::AbstractDiffusionAlgorithm=SparseCrankNicolson())
    return solve(hp, alg)
end

function EcologicalInterfaces.simulate(mp::ManagedHostProblem;
                                       rng::AbstractRNG=Random.default_rng(),
                                       alg::AbstractDiffusionAlgorithm=SparseCrankNicolson())
    return solve(mp.problem, alg)
end

# ─── outcome ──────────────────────────────────────────────────────────────────

function EcologicalInterfaces.outcome(sol::AshDiebackSolution)
    d = sol.prob.data
    ash = d.ash_density
    q_final = view(sol.symptoms, :, :, size(sol.symptoms, 3))
    f_final = view(sol.fungi, :, :, size(sol.fungi, 3))

    n_ash = 0
    total_ash = 0.0
    infected_host = 0.0
    sum_q = 0.0
    sum_f = 0.0
    infected_quadrats = 0
    for i in eachindex(ash)
        a = ash[i]
        a > 0 || continue
        n_ash += 1
        total_ash += a
        q = clamp(Float64(q_final[i]), 0.0, 1.0)
        infected_host += q * a
        sum_q += q
        sum_f += Float64(f_final[i])
        q > 0.01 && (infected_quadrats += 1)
    end
    uninfected_host = max(0.0, total_ash - infected_host)
    mean_prevalence = n_ash > 0 ? sum_q / n_ash : 0.0
    weighted_prevalence = total_ash > 0 ? infected_host / total_ash : 0.0
    mean_fungi = n_ash > 0 ? sum_f / n_ash : 0.0

    return (; mean_prevalence, weighted_prevalence, infected_host, uninfected_host,
            mean_fungi, infected_quadrats=Float64(infected_quadrats))
end

function EcologicalInterfaces.outcome(::AshDiebackProblem, sol::AshDiebackSolution)
    return EcologicalInterfaces.outcome(sol)
end

function EcologicalInterfaces.outcome(sol::HostSolution)
    T = size(sol.healthy, 4)
    ash = sol.prob.prob.data.ash_density

    healthy_adults = sum(view(sol.healthy, :, :, :, T))
    symptomatic_adults = sum(view(sol.symptomatic, :, :, :, T))
    healthy_juveniles = sum(view(sol.juvenile_healthy, :, :, :, T))
    symptomatic_juveniles = sum(view(sol.juvenile_symptomatic, :, :, :, T))

    healthy = Float64(healthy_adults + healthy_juveniles)
    infected = Float64(symptomatic_adults + symptomatic_juveniles)
    live = healthy + infected
    dead = Float64(sum(view(sol.disease_deaths, :, :, T)))
    applied_area = Float64(sum(sol.applied))

    q_final = view(symptom_share(sol), :, :, T)
    n_ash = count(>(0), ash)
    mean_prevalence = n_ash > 0 ?
                      sum(q_final[i] for i in eachindex(ash) if ash[i] > 0) / n_ash : 0.0
    adults = healthy_adults + symptomatic_adults
    weighted_prevalence = adults > 0 ? Float64(symptomatic_adults / adults) : 0.0
    initial_host = Float64(sum(ash))
    surviving_fraction = initial_host > 0 ? live / initial_host : 0.0

    return (; healthy, infected, live_host=live, dead, surviving_fraction,
            mean_prevalence=Float64(mean_prevalence), weighted_prevalence, applied_area,
            management_cost=0.0)
end

function EcologicalInterfaces.outcome(::HostProblem, sol::HostSolution)
    return EcologicalInterfaces.outcome(sol)
end

function EcologicalInterfaces.outcome(mp::ManagedHostProblem, sol::HostSolution)
    base = EcologicalInterfaces.outcome(sol)
    var_cost = 0.0
    for i in eachindex(mp.unit_costs)
        row = mp.cost_offset + i
        var_cost += mp.unit_costs[i] * sum(view(sol.applied, row, :))
    end
    return merge(base, (; management_cost=mp.fixed_cost + var_cost))
end

# ─── parameter_draws & draw_weights ───────────────────────────────────────────

function _resolve_draw_names(d::Integer, names)
    if names !== nothing
        syms = Tuple(Symbol(n) for n in names)
        length(syms) == d ||
            throw(ArgumentError("expected $d parameter names, got $(length(syms))"))
        return syms
    elseif d == length(parameter_names())
        return parameter_names()
    else
        return Tuple(Symbol(:p, i) for i in 1:d)
    end
end

function EcologicalInterfaces.parameter_draws(res::AMISResult; names=nothing)
    isempty(res.samples) && return NamedTuple()
    X, _, _ = amis_draws(res)
    d = size(X, 1)
    syms = _resolve_draw_names(d, names)
    return NamedTuple{syms}(Tuple(collect(Float64, view(X, i, :)) for i in 1:d))
end

function EcologicalInterfaces.parameter_draws(res::AMISResult, post::AshDiebackPosterior)
    return EcologicalInterfaces.parameter_draws(res; names=free_parameters(post))
end

function EcologicalInterfaces.draw_weights(res::AMISResult)
    isempty(res.weights) && return Float64[]
    w = collect(Float64, reduce(vcat, res.weights))
    s = sum(w)
    return s > 0 ? w ./ s : w
end

function EcologicalInterfaces.parameter_draws(chain::AbstractVector{GammaMHTransition};
                                              names=nothing)
    isempty(chain) && return NamedTuple()
    d = length(chain[1].params)
    syms = _resolve_draw_names(d, names)
    return NamedTuple{syms}(Tuple(Float64[t.params[i] for t in chain] for i in 1:d))
end

function EcologicalInterfaces.parameter_draws(chain::AbstractVector{GammaMHTransition},
                                              post::AshDiebackPosterior)
    return EcologicalInterfaces.parameter_draws(chain; names=free_parameters(post))
end

function EcologicalInterfaces.draw_weights(chain::AbstractVector{GammaMHTransition})
    n = length(chain)
    n == 0 && return Float64[]
    return fill(1.0 / n, n)
end
