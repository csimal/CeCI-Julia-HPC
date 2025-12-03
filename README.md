# CéCI Training Days: Julia for HPC

Julia is a recent (2012) programming language created at the MIT with the aim to provide performance on par with the likes of C and Fortran, with the ease of use of languages like Python and Matlab. The goal of this advanced session is to go deeper into the various tools for High Performance Computing in Julia, from multi-threaded to distributed computing, as well as the necessary tools to work with them, such as benchmarking and profiling code.

Contents:

- Benchmarking and Profiling Julia code
- Performance Tips
- Interop with other languages
- Parallelism in the Standard Library
- Packages for HPC

See [here](https://github.com/csimal/CeCI-Intro-Julia) for the repo of the introductory session on Julia, and [here](https://github.com/csimal/GrayScott-Julia) for an example codebase showcasing the various tricks presented here.

## Running the examples in this repo

You'll first need to install Julia on your computer. To do that, the easiest way is to use [juliaup](https://github.com/JuliaLang/juliaup) to install the latest version.

To run the notebooks, you'll at least need a Jupyter installation. The easiest way for that would be to install [VSCode](https://code.visualstudio.com/) (or its fully open source fork [VSCodium](https://vscodium.com/)), and then install the [Julia Extension](https://www.julia-vscode.org/docs/dev/gettingstarted/) along with the [Jupyter extension](https://github.com/microsoft/vscode-jupyter) (Both of these are available from the Plugin tab in VSCode)

Alternatively, you can just install Jupyter (via `pip`) and install the Julia Jupyter kernel. To do that, launch Julia in a terminal and enter the following line
```julia-repl
] add IJulia
```
Once the package is installed, you'll be able to select Julia as a kernel in Jupyter notebooks.

The examples and exercises use several packages. To install them, open a terminal in the main folder, run the Julia REPL and enter the following lines
```julia-repl
] activate .

instantiate
```
The first line will activate the local package environment, which contains a list of all the packages needed. The second line will install those packages. This may take a few minutes.

## Learning Julia

### Webpages

- Official Manual https://docs.julialang.org/en/v1/
- https://julialang.org/learning/
- Noteworthy Differences from other languages https://docs.julialang.org/en/v1/manual/noteworthy-differences/

## Links included in the slides

- Profiling https://docs.julialang.org/en/v1/manual/profile/
- Performance Tips https://docs.julialang.org/en/v1/manual/performance-tips/
- PackageCompiler.jl https://julialang.github.io/PackageCompiler.jl/dev/index.html
- StaticArrays.jl https://juliaarrays.github.io/StaticArrays.jl/stable/
- PythonCall.jl https://juliapy.github.io/PythonCall.jl/stable/
- RCall.jl https://juliainterop.github.io/RCall.jl/stable/gettingstarted/
- Multi-threading https://docs.julialang.org/en/v1.9/manual/multi-threading/
- Distributed Computing https://docs.julialang.org/en/v1.9/manual/distributed-computing/
- Dagger.jl https://juliaparallel.org/Dagger.jl/dev/
- Transducers.jl https://juliafolds.github.io/Transducers.jl/dev/
- LoopVectorization.jl https://github.com/JuliaSIMD/LoopVectorization.jl
- CUDA.jl https://cuda.juliagpu.org/stable/
- KernelAbstractions.jl https://juliagpu.github.io/KernelAbstractions.jl/stable/
- https://juliagpu.github.io/KernelAbstractions.jl/stable/examples/matmul/
- Porting a Fluid simulation solver to GPU https://b-fg.github.io/2023/05/07/waterlily-on-gpu.html
- Tullio.jl https://github.com/mcabbott/Tullio.jl
- MPI.jl https://juliaparallel.org/MPI.jl/stable/
- ClusterManagers.jl https://github.com/JuliaParallel/ClusterManagers.jl
- DrWatson.jl https://juliadynamics.github.io/DrWatson.jl/dev/
- libblastrampoline https://github.com/JuliaLinearAlgebra/libblastrampoline
- Reactant.jl https://github.com/EnzymeAD/Reactant.jl



## Details about this repository

This repository is licensed under the Creative Commons CC0 Universal License.

The slides were made with [Typst](https://typst.app/). Demos were made using Jupyter notebooks.

All demos use Julia 1.12.2.