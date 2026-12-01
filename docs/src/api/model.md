# Model

```@meta
CurrentModule = AshDieback
```

## Parameters and settings

```@docs
AshDiebackParameters
parameter_names
ModelSettings
saturate
persistence
simulated_years
survey_years
temperature_effect
```

## Problem and solution

```@docs
AshDiebackProblem
CommonSolve.solve
SciMLBase.remake(::AshDiebackProblem)
AshDiebackSolution
initial_fungi
symptom_probability
```

## A changing host

```@docs
HostClass
HostDynamics
constant_host
HostProblem
HostSolution
host_years
live_host
symptom_share
```

## Interventions

```@docs
AbstractIntervention
Vaccinate
vaccinated_class
PlantStock
Fell
ReduceLitter
```

## Decision analysis

`AshDieback.jl` implements the `EcologicalInterfaces.jl` adapter verbs (`with_parameters`,
`apply_action`, `simulate`, `outcome`, `parameter_draws`, `draw_weights`) and provides an
optional weak-dependency extension for `DecisionAnalysis.jl` (MIT). Because `AshDieback.jl`
(CeCILL v2.1) consumes the MIT-licensed interface and decision packages without either MIT
package referencing `AshDieback.jl`, the CeCILL v2.1 / MIT licence boundary is preserved.

```@docs
AshManagementAction
ManagedHostProblem
target_cells
ash_sample_belief
ash_utility
ash_decision_problem
ash_survey_study
```

## Diffusion

```@docs
AbstractDiffusionAlgorithm
SparseCrankNicolson
DenseCrankNicolson
neumann_laplacian
```

## Likelihood

```@docs
loglikelihood
peoc_loglikelihood
BinomialTerms
```
