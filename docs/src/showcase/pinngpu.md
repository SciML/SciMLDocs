# [GPU-Accelerated Physics-Informed Neural Network (PINN) PDE Solvers](@id pinngpu)

Machine learning is all the rage. Everybody thinks physics is cool.

Therefore, using machine learning to solve physics equations? 🧠💥

So let's be cool and use a physics-informed neural network (PINN) to solve the Heat
Equation. Let's be even cooler by using GPUs (ironically, creating even more heat, but
it's the heat equation so that's cool).

## Step 1: Import Libraries

To solve PDEs using neural networks, we will use the
[NeuralPDE.jl package](https://docs.sciml.ai/NeuralPDE/stable/). This package uses
ModelingToolkit's symbolic `PDESystem` as an input, and it generates an
[Optimization.jl](https://docs.sciml.ai/Optimization/stable/) `OptimizationProblem` which,
when solved, gives the weights of the neural network that solve the PDE. In the end, our
neural network `NN` satisfies the PDE equations and is thus the solution to the PDE! Thus
our packages look like:

```@example pinn
# High Level Interface
import NeuralPDE
import ModelingToolkit as MTK
using ModelingToolkit: @parameters, @variables, Differential, PDESystem
using DomainSets: Interval

# Optimization Libraries
import Optimization as OPT
import OptimizationOptimisers: Adam
import Zygote

# Machine Learning Libraries and Helpers
import Lux
import LuxCUDA
import CUDA
import SymbolicIndexingInterface as SII

# Standard Libraries
import Printf

# Plotting
import Plots
```

## Problem Setup

Let's solve the 2+1-dimensional Heat Equation. This is the PDE:

```math
∂_t u(x, y, t) = ∂^2_x u(x, y, t) + ∂^2_y u(x, y, t) \, ,
```

with the initial and boundary conditions:

```math
\begin{align*}
u(x, y, 0) &= e^{x+y} \cos(x + y)      \, ,\\
u(0, y, t) &= e^{y}   \cos(y + 4t)     \, ,\\
u(2, y, t) &= e^{2+y} \cos(2 + y + 4t) \, ,\\
u(x, 0, t) &= e^{x}   \cos(x + 4t)     \, ,\\
u(x, 2, t) &= e^{x+2} \cos(x + 2 + 4t) \, ,
\end{align*}
```

on the space and time domain:

```math
x \in [0, 2] \, ,\ y \in [0, 2] \, , \ t \in [0, 2] \, ,
```

with physics-informed neural networks.

## Step 2: Define the PDESystem

First, let's use ModelingToolkit's `PDESystem` to represent the PDE. To do this, basically
just copy-paste the PDE definition into Julia code. This looks like:

```@example pinn
@parameters t x y
@variables u(..)
Dxx = Differential(x)^2
Dyy = Differential(y)^2
Dt = Differential(t)
t_min = 0.0
t_max = 2.0
x_min = 0.0
x_max = 2.0
y_min = 0.0
y_max = 2.0

# 2D PDE
eq = Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y))

analytic_sol_func(t, x, y) = exp(x + y) * cos(x + y + 4t)
# Initial and boundary conditions
bcs = [
    u(t_min, x, y) ~ analytic_sol_func(t_min, x, y),
    u(t, x_min, y) ~ analytic_sol_func(t, x_min, y),
    u(t, x_max, y) ~ analytic_sol_func(t, x_max, y),
    u(t, x, y_min) ~ analytic_sol_func(t, x, y_min),
    u(t, x, y_max) ~ analytic_sol_func(t, x, y_max),
]

# Space and time domains
domains = [
    t ∈ Interval(t_min, t_max),
    x ∈ Interval(x_min, x_max),
    y ∈ Interval(y_min, y_max),
]

MTK.@named pde_system = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])
```

!!! note
    
    We used the wildcard form of the variable definition `@variables u(..)` which then
    requires that we always specify what the dependent variables of `u` are. This is because in the boundary conditions we change from using `u(t,x,y)` to
    more specific points and lines, like `u(t,x_max,y)`.

## Step 3: Define the Lux Neural Network

Now let's define the neural network that will act as our solution.
We will use a simple multi-layer perceptron, like:

```@example pinn
inner = 25
chain = Lux.Chain(
    Lux.Dense(3, inner, Lux.σ),
    Lux.Dense(inner, inner, Lux.σ),
    Lux.Dense(inner, inner, Lux.σ),
    Lux.Dense(inner, inner, Lux.σ),
    Lux.Dense(inner, 1)
)
```

## Step 4: Discretize the PDE via a PINN Training Strategy

`discretize` turns the PDE into an `OptimizationProblem`. We ask for Zygote as the automatic
differentiation backend because it can differentiate the loss when its arrays are on the GPU:

```@example pinn
CUDA.functional() && CUDA.reclaim() # hide
GC.gc() # hide
strategy = NeuralPDE.GridTraining(0.1)
discretization = NeuralPDE.PhysicsInformedNN(chain, strategy)
prob = NeuralPDE.discretize(pde_system, discretization; adtype = OPT.AutoZygote())
typeof(prob.u0)
```

## Step 5: Place it on the GPU.

Just plop it on that sucker. `discretize` always builds the problem with CPU arrays, even if
the initial parameters of the neural network are on the GPU. The training runs where the
arrays of the problem are, so we move all of them: the neural network parameters `u0`, and
the collocation points `xs` and quadrature weights `w` of every equation and boundary
condition. A strategy without quadrature weights, like `GridTraining`, has `w === nothing`.

```@example pinn
# Use the GPU if there is one, and otherwise stay on the CPU
const to_device = CUDA.functional() ? CUDA.CuArray : Array

blocks = NeuralPDE.pinn_metadata(prob).blocks
device_data = [
    key => to_device(SII.getp(prob, key)(prob))
        for block in blocks for key in (block.xs, block.w) if key !== nothing
]
prob = OPT.remake(prob; u0 = to_device(prob.u0), p = device_data)
typeof(prob.u0)
```

The output shows that the parameters are now a `CuArray`, so the loss and its gradient are
computed on the GPU. On a machine without a GPU it shows a `Vector`, and the page runs on the
CPU.

!!! note
    
    `CuArray` keeps the `Float64` numbers of the problem. `CUDA.cu` would convert them to
    `Float32`, which is not accurate enough for the finite differences that `discretize` set
    up for `Float64`.

## Step 6: Solve the Optimization Problem

```@example pinn
callback = function (state, l)
    println("Current loss is: $l")
    return false
end

res = OPT.solve(prob, Adam(0.01); callback, maxiters = 2500);
```

We then use the `remake` function to rebuild the PDE problem to start a new
optimization at the optimized parameters, and continue with a lower learning rate. The
optimized parameters are in `res.original_sol.u`, and they are still on the GPU:

```@example pinn
prob = OPT.remake(prob, u0 = res.original_sol.u)
res = OPT.solve(prob, Adam(0.001); callback, maxiters = 2500);
typeof(res.original_sol.u)
```

## Step 7: Inspect the PINN's Solution

Finally, we inspect the solution. Calling `res` evaluates the trained neural network and
returns the values on the CPU:

```julia
ts = t_min:0.05:t_max
xs = x_min:0.1:x_max
ys = y_min:0.1:y_max
u_real = [analytic_sol_func(t, x, y) for t in ts, x in xs, y in ys]
u_predict = res(ts, xs, ys; dv = u(t, x, y))
u_error = abs.(u_predict .- u_real)

function plot_(u_predict, u_real, u_error)
    # Animate
    anim = Plots.@animate for (i, t_i) in enumerate(ts)
        @info "Animating frame $i..."
        title = Printf.@sprintf("predict, t = %.3f", t_i)
        p1 = Plots.plot(xs, ys, u_predict[i, :, :]', st = :surface, label = "", title = title)
        p2 = Plots.plot(xs, ys, u_real[i, :, :]', st = :surface, label = "", title = "real")
        p3 = Plots.plot(xs, ys, u_error[i, :, :]', st = :contourf, label = "", title = "error")
        Plots.plot(p1, p2, p3)
    end
    return Plots.gif(anim, "3pde.gif", fps = 10)
end

plot_(u_predict, u_real, u_error)
```

![3pde](https://user-images.githubusercontent.com/12683885/129949743-9471d230-c14f-4105-945f-6bc52677d40e.gif)
