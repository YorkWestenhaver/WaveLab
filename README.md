# WaveLab

A nonlinear wave laboratory for the Mac. It solves Schrödinger-type field equations on the GPU in one to four dimensions and lets you watch, poke and measure them as they run: rogue waves, soliton collisions, collapse, a wave field in an expanding universe, and gravity pulling a quantum fluid into a cosmic web. A second page simulates water itself, five ways: from the spectral ocean that games and films use to particles that splash.

Native Swift and Metal. No Python, no web view, one small dependency for typesetting.

![A one-dimensional Akhmediev breather with its space-time waterfall, energy exchange and live spectrum](docs/akhmediev.jpg)

## What it does

- **Three models, one solver.** Cubic NLS, a cosmological NLS (confining cavity or expanding box) and self-gravitating Schrödinger–Poisson, each in every dimension it supports.
- **Real expansion.** The cosmological models are written in comoving coordinates with a scale factor $a(t)$. Wavelengths stretch, dispersion redshifts and focusing dilutes, and you can watch it in physical or comoving coordinates.
- **Side by side.** Run two presets next to each other under one clock and compare them directly.
- **Grid sizes from 256 to 2048 points in 1D, up to 1024² in 2D, 256³ in 3D and 64⁴ in 4D.** The time step follows the grid automatically.
- **Typeset mathematics.** Every equation in the interface is real LaTeX set in an OpenType math font. Select any term to read what it does and to highlight the curve it controls.
- **Live instruments.** Energy against time with the conservation error, the dispersion relation with the measured spectrum over it, and the frequencies in the complex plane.
- **Export.** PNG stills and HEVC video of the stage, with an option that writes one video frame per simulation frame so heavy grids still play back smoothly.
- **Time runs both ways.** The integrator is symmetric, so you can reverse it and watch a rogue wave un-form.

## The Hubble stretch

![Two expanding boxes side by side: slow expansion on the left grows rogue peaks, fast expansion on the right stretches the wave flat](docs/hubble-compare.jpg)

For a field $\psi$ in a box that expands as $a(t) = e^{Ht}$, write $\chi = a^{d/2}\psi$ in comoving coordinates. Then $\int |\chi|^2$ is conserved and

$$i\,\partial_t\chi + a^{-2}\nabla^2\chi + g\,a^{-d}|\chi|^2\chi = 0 .$$

Two things follow, and the app shows both.

1. The peak modulational growth rate is $gA^2a^{-d}$, so its time integral is finite: at most $gA^2/(dH)$ e-folds of growth are ever available. A ripple of depth $\varepsilon$ needs about $\ln(1/\varepsilon)$ of them. On the left above, $H = 0.12$ leaves 26 e-folds and rogue peaks form; on the right, $H = 2$ leaves 1.6 and the wave is stretched flat before anything can grow.
2. The unstable band ends at a comoving wavenumber $k_c \propto a^{1-d/2}$. It widens in one dimension, holds in two and closes in three.

## Gravity

![A three-dimensional Schrödinger–Poisson run at 128³: two dense halos joined by a filament](docs/cosmic-web.jpg)

The gravity model is the Schrödinger–Poisson system used for ultralight ("fuzzy") dark matter, static or in a matter-dominated expanding box:

$$i\,\partial_t\chi + \frac{1}{2a^2}\nabla^2\chi - a^{2-d}\,G\,\Phi\,\chi - \frac{c_s^2}{\rho_0 a^{d}}\,(|\chi|^2-\rho_0)\,\chi = 0, \qquad \nabla^2\Phi = 4\pi\,(|\chi|^2-\rho_0).$$

Random initial fluctuations below the Jeans wavenumber collapse into halos and filaments. The Poisson equation is solved in Fourier space once per stage, inside the same GPU pass that applies the kinetic term.

Four dimensions work too. The view is a three-dimensional slice you can slide along the fourth axis.

![Two four-dimensional runs on a 32⁴ lattice, shown as three-dimensional slices](docs/four-dimensions.jpg)

## Water

![One wind sea in the linear FFT ocean and in the nonlinear spectral method, side by side](docs/water-ocean.jpg)

The Water page runs five water methods on shared scenarios. A scenario is a starting setup defined once, so two panes can show the same problem solved by two methods: above, one wind sea as linear waves and with the waves acting on each other. Each method carries a label saying what it is for: `GAME` for what a game engine runs, `ACCURATE` for what a wave study runs.

| Method | Label | What it solves | Work per step |
|---|---|---|---|
| FFT Ocean | `GAME` | Linear waves, each turning at its own frequency (Tessendorf, 2001) | $O(N\log N)$ per frame, for any time step |
| Shallow Water | `GAME` | Depth and momentum over a bed, with wet and dry fronts | $O(N)$ |
| Stable Fluids | `GAME` | Incompressible flow carrying ink (Stam, 1999) | $O(N\log N)$ periodic, $O(N)$ with walls |
| HOS Waves | `ACCURATE` | The ocean's waves acting on each other, to third order in steepness | $O(N\log N)$, 28 transforms |
| Particles | `GAME` | Position-based fluids in a slice of a tank (Macklin and Müller, 2013) | $O(N)$ |

### FFT ocean

$$i\,\partial_t\zeta = \omega(|\nabla|)\,\zeta, \qquad \eta = \mathrm{Re}\,\zeta, \qquad \omega^2 = g\,k\tanh(kh).$$

- **Any time step is exact.** The state is one complex amplitude per wavevector, and a step is one phase rotation per amplitude. Time runs backwards too.
- **A wind sea from its spectrum.** Amplitudes are drawn from a JONSWAP spectrum with $\cos^{2s}$ directional spreading. The chart shows the measured spectrum against the curve it was drawn from.
- **Depth is live.** Lower it and the long waves slow to $\sqrt{gh}$.
- **Drawn as a block of sea.** The surface is shifted sideways along the particle orbits, which sharpens the crests, and foam appears where that shift folds the surface over.

### Shallow water

![A tsunami steepening onto a coast and a wave wrapping an island](docs/water-shallow.jpg)

$$h_t + \nabla\cdot(h\mathbf{u}) = 0, \qquad (h\mathbf{u})_t + \nabla\cdot\big(h\,\mathbf{u}\otimes\mathbf{u} + \tfrac12 g h^2 I\big) = -g\,h\,\nabla b.$$

- **Scheme:** the central-upwind flux of Kurganov and Petrova (2007) on limited linear profiles, with a two-stage SSP Runge–Kutta step. At the faces it uses the hydrostatic reconstruction of Audusse et al. (2004), so a lake with a shoreline stays at rest and the depth never goes negative.
- **Step:** Courant number 0.2 on the largest wave speed, which the measurement pass reduces on the GPU every frame.
- **Six scenarios:** a dam break with the exact solution drawn dashed over the measured surface, a bore through a gap, a drop in a pond, waves onto a beach, a wave past an island and a tsunami onto a coast.
- **Drawn with its bed:** sand shows through shallow water, and foam appears where the flow converges into a bore.

### Stable Fluids

![A vortex street behind a cylinder, drawn as two inks](docs/water-fluids.jpg)

$$\partial_t\mathbf{u} + (\mathbf{u}\cdot\nabla)\mathbf{u} = -\nabla p + \nu\nabla^2\mathbf{u}, \qquad \nabla\cdot\mathbf{u} = 0.$$

- **Advection:** semi-Lagrangian with a MacCormack correction, on a staggered grid. A step is two half steps with a reflection between them (Zehnder et al., 2018), which keeps the energy that plain advect-then-project loses.
- **Periodic boxes:** projection and diffusion are exact in k-space, through the same transform as the wave models.
- **Walls and obstacles:** a multigrid pressure solver, written as its own type (`PressureSolver`) for other grid methods to reuse.
- **Five scenarios:** flow past a cylinder with a live Strouhal number, decaying turbulence with its energy spectrum, colliding vortex pairs, a jet and Taylor–Green vortices.
- **Drawn from above** as two inks, or as vorticity with velocity streaks. Dragging stirs the fluid.

### High-order spectral waves

$$\eta_t = (1+|\nabla\eta|^2)\,W - \nabla\phi\cdot\nabla\eta, \qquad \phi_t = -g\,\eta - \tfrac12|\nabla\phi|^2 + \tfrac12(1+|\nabla\eta|^2)\,W^2.$$

These are Zakharov's equations for the surface height $\eta$ and the potential at the surface $\phi$. The vertical velocity $W$ comes from the expansion of West et al. (1987) to third order.

- **The linear part is exact.** The state is the ocean's own complex amplitude, advanced by fourth-order Runge–Kutta with an integrating factor, so small waves reproduce the FFT ocean for any step.
- **A step is 28 transforms,** each carrying two real fields, dealiased by the $2/(M+1)$ rule.
- **It starts from the ocean's states,** so the compare pane shows linear beside nonlinear from one start. Two scenarios are its own: a steep Stokes wave that keeps its shape, and a wave train whose faint ripple grows into a rogue wave. The Akhmediev breather on the Simulation page is the envelope of that same event.
- **It cannot follow a wave that overturns.** The run stops with a message when a face reaches 60°. Below that, a filter at the top of the band stands in for whitecaps.

### Particles

![A dam break in shallow water and in particles, side by side](docs/water-particles.jpg)

Each step predicts every particle's position under gravity, finds its neighbours, and moves particles apart until none is denser than water at rest, $\rho_i \le \rho_0$. Velocities follow from the displacement.

- **Neighbours** come from a counting-sort cell index on the GPU, rebuilt every step and written as its own type (`CellIndex`) for other particle methods to reuse.
- **Five scenarios:** a dam break, a drop into a pool, a sloshing tank, two dams and a fountain.
- **Drawn as a body of water,** not as dots: a smoothed field with a lit edge, foam where fast water is thin, and spray.
- **Two dimensions:** a vertical slice of a tank. Dragging pushes the water.

## Build and run

Requires macOS 15 or later on Apple silicon, and the Swift 6 toolchain that ships with Xcode.

```bash
# Run the test suite: 74 tests on the real GPU
swift test

# Run from the command line
swift run -c release WaveLabApp

# Or build an app bundle at build/WaveLab.app
bash scripts/build_app.sh
open build/WaveLab.app
```

Launch arguments pick the starting point:

```bash
open build/WaveLab.app --args -model jeans_gravity -dimension 3 -grid 128 -preset cosmic_web
open build/WaveLab.app --args -model cosmo_nls -preset ds_hubble -compare ds_frozen
open build/WaveLab.app --args -page water -method linear_ocean -scenario drop -compare wave_group
open build/WaveLab.app --args -page water -method shallow_water -scenario dam_break -compare dam_break -compareMethod particles
```

`-appearance dark` or `-appearance light` overrides the system appearance. `-background YES` launches without taking focus, with the window behind every other, for captures.

### Controls

| | |
|---|---|
| Space | Play or pause |
| S | Single step |
| R | Reset |
| B | Run time backwards |
| C | Open or close the second pane |
| 1 – 4 | Dimension |
| Click or drag (1D) | Add a pulse to the field |
| Drag, scroll, right-click (2D – 4D) | Orbit, zoom, add a pulse |
| Drag, scroll, right-click (Water, surface views) | Orbit, zoom, drop a bump |
| Drag, click (Stable Fluids, Particles) | Stir or push the water; a puff or a burst |

Video goes to `Movies/WaveLab` and stills to `Pictures/WaveLab`.

## How it works

### The integrator

Each model has the form $i\,\partial_t\psi = \omega(-i\nabla)\,\psi + V(|\psi|^2, x, \Phi)\,\psi$. The first term is diagonal in Fourier space and the second in real space, so each can be applied exactly as a phase rotation. One step is a fourth-order Yoshida composition of three Strang steps.

- **Time-dependent coefficients are integrated exactly.** In an expanding box every coefficient is a power of $a(t)$, and each stage uses the closed-form integral of its coefficient over that stage. The step stays symmetric in time and fourth order; both are tested.
- **The time step follows the grid.** A split step on a uniform background is unstable for lattice modes whose linear phase turns by more than $\pi$ in one stage (Weideman and Herbst, 1986). WaveLab takes the largest step under that bound, which scales as the grid spacing squared and relaxes as an expanding box redshifts the lattice.
- **Collapse is detected, not hidden.** When a peak narrows to the grid spacing, measured as the share of mass beyond two thirds of the Nyquist wavenumber, the run stops and says so. A finer grid follows the collapse further.

### The transform

The FFT is written for this solver rather than taken from a library.

- **Fused passes.** A linear stage on a rank-$r$ lattice is $2r - 1$ passes over memory instead of $2r + 2$: the last axis is transformed, multiplied by the dispersion phase and transformed back inside threadgroup memory, and the nonlinear phase rides on the first load and the last store.
- **No tables of wavenumbers or positions.** Every axis is a power of two, so a site's coordinates are shifts and masks of its index and $k^2$ is computed where it is needed.
- **Exactly invertible in single precision.** A forward pass is decimation in frequency and leaves its axis in bit-reversed order; an inverse pass is decimation in time and undoes it butterfly by butterfly. Every rotation, in the butterflies and in the physics, is three shears. A shear has determinant exactly one whatever its rounded coefficient is, so each rotation preserves phase-space area and rounding adds only unbiased noise. With ordinary (cos, sin) rotations the same code drifted twenty to seventy times more over ten thousand steps.
- **Initial conditions on the GPU.** Random seeds are built in Fourier space from a power spectrum and transformed back, so they are isotropic and a 256³ field appears at once.

### Step cost

Milliseconds per step, measured on an Apple M5 Max with `swift test --filter PerformanceTests`:

| Lattice | Sites | NLS | Gravity |
|---|---:|---:|---:|
| 512 | 512 | 0.021 | 0.038 |
| 2048 | 2 048 | 0.036 | 0.067 |
| 256² | 65 536 | 0.064 | 0.124 |
| 1024² | 1 048 576 | 0.67 | 1.29 |
| 64³ | 262 144 | 0.17 | 0.32 |
| 128³ | 2 097 152 | 1.26 | 2.35 |
| 256³ | 16 777 216 | 13.4 | 26.1 |
| 16⁴ | 65 536 | 0.096 | 0.18 |
| 32⁴ | 1 048 576 | 0.64 | 1.24 |

One display frame of each water method at normal speed, measured the same way:

| Method | Size | Steps a frame | Frame |
|---|---:|---:|---:|
| FFT ocean | 512² | 1 | 0.21 |
| | 1024² | 1 | 0.54 |
| Shallow water, dam break | 512² | 7 | 0.35 |
| | 1024² | 13 | 2.34 |
| Stable Fluids, cylinder in a walled tunnel | 512 × 256 | 2 | 0.45 |
| | 1024 × 512 | 3 | 1.45 |
| HOS waves, wind sea | 512² | 1 | 1.25 |
| | 1024² | 1 | 4.23 |
| Particles, dam break | 65 536 | 27 | 1.85 |
| | 262 144 | 53 | 11.86 |

Because the stable step shrinks with the grid spacing squared, doubling the resolution in three dimensions costs about thirty-two times more per unit of simulated time. At display speed a 64³ run uses a few percent of the GPU and 128³ most of it; 256³ reaches a few percent of display speed. The app never stalls on a heavy grid: the simulation runs on its own queue, the display stays at 60 frames per second, and a badge shows the share of display speed the simulation is reaching.

### Layout

```
Sources/WaveLabCore/          the solvers, with no dependencies beyond Metal
  Lattice.swift               power-of-two periodic lattices of rank 1 to 4
  ModelDescription.swift      what the interface knows about anything it simulates
  Solver.swift                what a runner drives
  Runner.swift                runs a solver without blocking the caller
  GPUContext.swift            device, queue, cache of compiled kernel libraries
  FFTPlan.swift               encodes transforms for any client of the FFT core
  Kernels/FFTCore.metal       the transform, compiled with each client's source
  Kernels/WaveKernels.metal   the wave models' client: physics hooks, diagnostics, seeding
  WaveModel.swift             the protocol a wave model implements
  Simulation.swift            one wave field on one lattice
  ScaleFactor.swift           a(t) laws and their closed-form integrals
  Models/                     one file per wave model
  CellIndex.swift             counting-sort neighbour grid for particle methods
  Water/                      water methods, scenarios and the simulation around them
  Water/Ocean/                the FFT ocean and the starting states it shares
  Water/ShallowWater/         shallow water over a bed
  Water/Fluids/               Stable Fluids
  Water/PressureSolver.swift  multigrid pressure solve for walled grids
  Water/HOS/                  high-order spectral waves
  Water/Particles/            position-based fluids
  Kernels/Water/              the kernel files of the water methods
Sources/WaveLabApp/           the SwiftUI and Metal application
  Stage.swift                 the sessions on stage and their transport, for any page
  Rendering/                  the stage renderer and one drawer per view
  Shaders/                    one shader file per view, on a shared Common.metal
  Views/                      the page layout and the pieces pages share
  Water/                      the Water page
  Notes/                      the Notes page
Tests/WaveLabCoreTests/       physics, numerics and typesetting tests
```

### Adding a model

A model is one Swift type. It describes itself to the interface (equation terms in LaTeX, parameters, presets) and supplies the physics as a few Metal functions, which are compiled into the FFT kernels so they cost no extra pass:

```metal
// omega(k) times the stage length
static inline float wl_linear_phase(float k2, constant float* c) {
    return c[0] * k2;
}

// phase added in real space: psi <- psi * exp(i * phase)
static inline float wl_nonlinear(float rho, float r2, float aux, constant float* c) {
    return c[1] * rho;
}

static inline float wl_potential_density(float rho, float r2, float aux, constant float* c) {
    return -0.5f * c[1] * rho * rho;
}
```

plus two more for its initial conditions. The matching Swift packs the coefficients, multiplying each by the power of $a(t)$ it scales with:

```swift
func coefficients(_ p: ParameterValues, dimension: Int, weight: ScaleWeight) -> [Float] {
    [Float(p["beta"] * weight.one), Float(p["g"] * weight.one)]
}
```

A model with a non-local field, such as gravity, also defines a source and a Fourier-space filter and gets the solve for free. Any dispersion $\omega(k)$ and any local or filtered nonlinearity fits; equations that are second order in time do not. Register the type in `ModelRegistry.standard` and it appears in the app with typeset equations, sliders, presets, charts and every view.

### Adding a water method

A water method is one Swift type conforming to `WaterMethod`, a solver conforming to `WaterSolver`, and a kernel file under `Kernels/Water/`. The method describes itself the same way a wave model does and lists the scenarios it supports as its presets. The solver encodes its steps and its measurement into command buffers; the clock, frame pacing, charts, sidebar and compare panes are shared. Add the type to `WaterRegistry.standard` and it appears on the Water page.

A spectral method compiles its kernel file as a client of `FFTCore.metal` and gets the transform through `FFTPlan`; a method on a grid or on particles compiles its own files with `GPUContext.library(files:)`. A method whose state no existing view can draw adds a `WaterView`, a drawer with its shader file, and one entry in the `waterViews` table, which also says what the pointer does over that view.

## What is tested

`swift test` runs on the GPU and checks, among other things:

- a plane wave's phase against the exact answer in every rank, with unequal axes;
- energy and mass conservation through a rogue wave, and in three and four dimensions;
- fourth-order convergence, with and without expansion;
- time reversibility in an expanding box;
- the phase of a free wave against $k^2\int a^{-2}\,dt$;
- a displaced packet in the cavity returning after one period at $\sqrt{2}\,\Omega$;
- whether a rogue wave forms on either side of the growth budget;
- the Jeans growth rate against the dispersion relation in one, two and three dimensions;
- that every preset of every model runs in every dimension it supports;
- the variance of a wind sea against the integral of its spectrum, and its energy over twenty seconds;
- a wave group's speed against half the phase speed;
- that a drop starts with all its energy as height and ends with half;
- that in shallow water nothing outruns $\sqrt{gh}$;
- that the ocean returns to its starting surface when time is reversed;
- a shallow-water dam break against Stoker's and Ritter's exact solutions, a lake at rest over an island, and volume through bores and floods;
- that a centred drop in shallow water stays exactly symmetric;
- a Taylor–Green vortex against its analytic decay, the divergence left after projection, and a Strouhal number of $0.2 \pm 0.04$ behind the cylinder;
- the multigrid pressure solver's convergence on a stream past a cylinder;
- a Stokes wave's shape and speed over forty periods, and the growth rate of a Benjamin–Feir sideband against theory;
- the nonlinear wave method against the linear ocean at small amplitude, and its energy through a rogue-wave focus;
- that the particle cell index finds exactly the neighbours a brute-force search finds, in two and three dimensions;
- a pool of particles at rest, a blob in free fall, and a dam-break front that never outruns $2\sqrt{g h_0}$;
- that every formula the interface shows typesets.

## Limits

- Single precision. Energy holds to about $10^{-5}$ of the terms that cancel over ten thousand steps.
- Periodic boxes with power-of-two extents.
- Expansion laws with closed-form integrals: static, de Sitter and power law.
- The interface runs at most two simulations at once.
- Shallow water drives thin water too weakly on slopes steeper than its depth per cell.
- Walls in Stable Fluids are a staircase of cells, so accuracy at an obstacle is first order.
- HOS waves stops at breaking, and its wind seas lose a few percent of their energy to the filter over minutes.
- Particles run in two dimensions only, and the water is slightly compressible: about half a percent dense at rest.

## Acknowledgements

Mathematics is typeset with [SwiftMath](https://github.com/mgriebling/SwiftMath) in Latin Modern Math.

References: J. A. C. Weideman and B. M. Herbst, *Split-step methods for the solution of the nonlinear Schrödinger equation*, SIAM J. Numer. Anal. 23 (1986); H. Yoshida, *Construction of higher order symplectic integrators*, Phys. Lett. A 150 (1990).

Water: J. Tessendorf, *Simulating ocean water*, SIGGRAPH course notes (2001); A. Kurganov and G. Petrova, *A second-order well-balanced positivity preserving central-upwind scheme for the Saint-Venant system*, Commun. Math. Sci. 5 (2007); E. Audusse et al., *A fast and stable well-balanced scheme with hydrostatic reconstruction for shallow water flows*, SIAM J. Sci. Comput. 25 (2004); J. Stam, *Stable fluids*, SIGGRAPH (1999); J. Zehnder, R. Narain and B. Thomaszewski, *An advection-reflection solver for detail-preserving fluid simulation*, ACM Trans. Graph. 37 (2018); B. J. West et al., *A new numerical method for surface hydrodynamics*, J. Geophys. Res. 92 (1987); M. Macklin and M. Müller, *Position based fluids*, ACM Trans. Graph. 32 (2013).

## Licence

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
