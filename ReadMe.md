This project implements and investigates numerical schemes for solving
the one-dimensional shallow-water equations. The aim is to compare
different numerical approaches in terms of their accuracy, stability and
conservation properties.

The code considers linearised and nonlinear shallow-water equations. It
includes co-located and staggered grid arrangements, as well as a
conservative finite-volume formulation. Numerical experiments are used
to assess the accuracy, stability and conservation properties of the
schemes.

GOVERNING EQUATIONS

The linearised shallow-water equations are

    dh/dt + H du/dx = 0

    du/dt + g dh/dx = 0

where h is the surface height perturbation, u is the horizontal
velocity, H is the mean fluid depth and g is gravitational acceleration.

The nonlinear equations are also implemented in advective form:

    dh/dt + d[(H+h)u]/dx = 0

    du/dt + u du/dx + g dh/dx = 0

A conservative formulation is implemented using the total depth D = H +
h and depth-integrated momentum m = Du.

NUMERICAL SCHEMES

The project includes the following numerical schemes:

1.  Linear co-located scheme: Surface height and velocity are both
    defined at cell centres and advanced using a forward-backward
    time-stepping method.

2.  Linear staggered scheme: Surface height is defined at cell centres
    and velocity at cell faces. A forward-backward time-stepping method
    is used.

3.  Nonlinear advective scheme: The nonlinear shallow-water equations
    are solved on a staggered grid, with height at cell centres and
    velocity at cell faces.

4.  Nonlinear conservative scheme: The equations are written in
    conservative form and solved using a finite-volume method with
    Rusanov numerical fluxes and forward Euler time integration.

All schemes use periodic boundary conditions.

NUMERICAL EXPERIMENTS

The code includes experiments to investigate the behaviour of the
numerical schemes.

1.  Linear evolution The linear schemes are tested by evolving an
    initial cosine-bell height perturbation. The results are compared
    after one wave revolution to assess how accurately the schemes
    reproduce the initial condition.

2.  Computational mode The co-located and staggered schemes are compared
    using a grid-scale perturbation to investigate the computational
    mode associated with centred spatial differences.

3.  Nonlinear evolution The nonlinear advective and conservative schemes
    are tested by evolving an initial height perturbation and examining
    the resulting height and velocity fields.

4.  Convergence A grid-refinement study assesses how the numerical error
    changes as the spatial resolution increases. Numerical solutions are
    compared against a higher-resolution reference solution, and
    observed convergence rates are calculated.

5.  Conservation The nonlinear schemes are compared in terms of their
    ability to conserve total mass and horizontal momentum. Conservation
    errors are calculated throughout the simulation and plotted against
    time.

6.  Stability The stability of each numerical scheme is investigated by
    varying the Courant number. Numerical solutions are monitored for
    non-finite values, unphysical water depths and excessive growth.

INITIAL CONDITIONS AND PHYSICAL PARAMETERS

The simulations use a cosine-bell initial height perturbation, with zero
initial velocity. The perturbation is initially confined to the central
third of the periodic domain.

The default physical parameters used in the experiments are:

    Mean depth, H:                         10,000 m
    Gravitational acceleration, g:         10 m s^-2
    Domain length, L:                      8.0 x 10^6 m
    Wave speed, c = sqrt(gH):              316.23 m s^-1

The spatial resolution, perturbation amplitude, simulation duration and
Courant number can be adjusted in the experiment settings.

The timestep is calculated using the Courant condition. For the
nonlinear schemes, the timestep is updated according to the maximum
local wave speed.

PROJECT FILES

The project is organised into the following Python modules:

    shallowwater.py
        Main script for running the shallow-water experiments.

    timestep.py
        Timestep implementation for the linear co-located scheme.

    staggeredTimestep.py
        Timestep implementation for the linear staggered scheme.

    nonlinearTimestep.py
        Timestep implementation for the nonlinear advective scheme.

    conservativeTimestep.py
        Timestep implementation for the nonlinear conservative scheme.

    initialconditions.py
        Defines initial conditions for the co-located simulations.

    staggeredInitialConditions.py
        Defines initial conditions for staggered-grid simulations.

    diagnostics.py
        Calculates diagnostic quantities, including mass and momentum.

    experiments.py
        Contains the linear numerical experiments.

    NLexperiments.py
        Contains the nonlinear evolution experiments.

    convergenceTest.py
        Performs the grid-convergence experiments.

    conservationTest.py
        Tests mass and momentum conservation.

    stability.py
        Performs the Courant-number stability tests.

REQUIREMENTS

The code requires Python 3 and the following Python libraries:

    NumPy
    Matplotlib

RUNNING THE CODE

Open a terminal in the project directory and run:

    python shallowwater.py

The main script controls which experiments are executed. Individual
experiments can be enabled or disabled within that script.

OUTPUT

The experiments generate plots to compare the numerical schemes and
assess their performance. These include:

-   Height and velocity evolution.
-   Computational mode comparisons.
-   Nonlinear solution evolution.
-   Grid-convergence plots.
-   Mass and momentum conservation errors.
-   Stability as a function of Courant number.

Figures are saved in the plots/ directory, if figure saving is enabled
in the relevant experiment. Numerical results and diagnostic values may
also be printed to the terminal.

NOTES

-   All simulations use periodic boundary conditions.
-   The Courant number is calculated from the timestep and spatial grid
    spacing.
-   Nonlinear simulations use an adaptive timestep based on the maximum
    local wave speed.
-   Stability limits identified by the experiments are empirical and
    depend on the grid resolution, initial conditions and simulation
    duration.