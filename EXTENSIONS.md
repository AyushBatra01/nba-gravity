# NBA Gravity Extensions

This file lists possible extensions to the current gravity model that may be implemented in future versions. 

## Version 2

### Multi-Game Support — Complete

The workflow now loads multiple extracted JSON games, removes duplicate games, and fits player gravity values jointly. Output includes core-team players and their used offensive event/moment counts. A run with concentrated coverage of a few teams produced promising results in an initial rough eye test. Low-sample noise and formal validation remain covered by the extensions below.

Link to other 7z files: https://github.com/sealneaward/nba-movement-data/tree/master

### Efficiency Improvements — Complete

The main efficiency improvements are implemented. Geometry optimization now scores prediction errors directly using cached arrays instead of rebuilding normal-equation matrices. It can also use a fixed random subset of moments throughout the alternating fit, while gravity fitting and the returned loss still use the full dataset.

Preprocessing now computes each defender-offender squared distance once per moment and reuses it across candidate matchups. Timestamp filtering also happens before constructing moment and player objects, avoiding unnecessary work on discarded frames.

#### Potential Further Improvements

Further optimizations are lower priority and should be guided by benchmarks. Caching would likely provide more modest speedups; batching may offer a larger benefit but adds complexity.

- Prepare each moment's six gravity values once per geometry optimization, avoiding repeated dictionary lookups and array creation while gravity is fixed.
- Cache each moment's season-level player indices and matrix insertion indices, which are reused across full-data gravity fits.
- Score geometry moments in batches with NumPy to reduce Python calls per evaluation. This would require additional array handling and is worth considering if geometry scoring remains a bottleneck.

### Sample-Size-Aware Gravity — Complete

For now, the existing shared ridge penalty to control noisy player estimates will be retained before introducing more complex regularization.

Ridge regression can be interpreted as zero-centered partial pooling: player gravities share a common prior distribution centered at zero. Even with one shared penalty, players with less information in the design matrix are naturally shrunk more toward zero, while strongly supported estimates are influenced more by the data. This keeps the linear solve simple and gives the regularization a clear mathematical interpretation.

The training objective now uses per-coordinate mean squared error plus `alpha * sum(gravity_values**2)`, so regularization does not automatically weaken as more training moments are added. Choose alpha using validation prediction error and inspect player-estimate stability to assess whether this adequately controls low-sample noise. Player-specific penalties remain a future option if the shared ridge approach proves insufficient.

### Train/Validation/Test Evaluation and Alpha Tuning — Fixed-Geometry Experiment Implemented

`scripts/tune_alpha.py` uses an explicit game list and a reproducible 70/20/10 split by whole games. It fits gravity across a logarithmic alpha grid with fixed geometry, reuses normal-equation terms, and selects alpha using unpenalized validation RMSE. Evaluation focuses on core-team offense, includes a zero-gravity baseline, and reports unseen-player coverage with a zero-gravity fallback.

Optional stability analysis compares core-player estimates from two fixed game-bootstrap samples across alphas. Results are saved to CSV. Optional final evaluation refits on training plus validation games before scoring the test set; keep test results separate from ongoing model choices.

The experiment is implemented; generalization and low-sample noise still need to be assessed from the results. Further work could add a shared-gravity baseline, cross-validation by game, and alpha tuning alongside learned geometry. Stability alone should not select alpha, since strong shrinkage can make all estimates consistently close to zero.

### Advanced Visualizations

Visualize how the model explains defender positioning for individual tracking moments.

The visualization could display each defender's baseline location from the inferred matchup, actual location, and predicted location after applying the fitted gravity values. Comparing these positions would make it easier to see what is driving the model's predictions, identify systematic errors, and decide which assumptions should be improved in later versions.

### Testing

Add tests for the parts of the pipeline that are easiest to accidentally break.

Good first targets are moment filtering, possession inference, matchup assignment, baseline construction, normal-equation construction, and the relationship between raw loss and RMSE. Small synthetic tracking moments would be enough for most of these tests.

This would make the project safer to extend, especially once future versions start changing model assumptions.

### Benchmarking

Add a benchmarking script in a dedicated directory outside `src` to measure how runtime scales with dataset size and fitting settings.

Measure fixed-parameter gravity fitting across different numbers of games or moments. For the alternating fit, also compare geometry sample sizes and iteration limits to understand how these settings affect runtime.

This is a lower-priority extension that would help identify bottlenecks and measure the impact of future efficiency improvements.

### Sanity Check Outputs

Create simple checks that the fitted gravity values resemble basketball reality.

Examples could include checking whether known high-usage offensive threats rank reasonably high, whether the ball's fitted gravity is sensible, whether low-minute players look overly extreme, and whether values are stable across nearby parameter choices.

This does not prove the model is correct, but it helps catch obvious failures before adding more complicated extensions.

## Version 3 and Beyond

### On-Ball vs Off-Ball Gravity

Estimate separate gravity values for when a player has the ball and when they are off the ball.

This would let the model distinguish players who bend the defense as ball handlers from players who create spacing without touching the ball. A simple version could add two coefficients per player: one active when the player is closest to the ball, and one active otherwise.

### Location-Dependent Gravity

Allow gravity to depend on where the offensive player is on the court.

For example, a shooter in the corner, above the break, or near the rim may pull defenders differently. A simple version could use court zones. A more flexible version could use smooth spatial basis functions.

This is more a more difficult extension, so it is not a priority. 

### Momentum and Offensive Motion

Include player velocity, especially movement toward the rim, as part of gravity.

This could help capture help-defense reactions. A player standing still at the three-point line and a player driving downhill may have the same location but very different defensive effects.

### Smoother Matchup Modeling

Replace hard defender-offender assignments with a smoother matchup model.

The current nearest-assignment approach creates discontinuities when matchups switch. A smoother approach could assign each defender partial responsibility for multiple offensive players, with weights based on distance, role, or defensive context.

This is mathematically cleaner and may make geometry optimization behave better.

### Defensive Principles

Add basketball context to the baseline defender position.

The current baseline is only a blend of matchup and rim. Real defenders also care about strong side vs weak side, help position, whether they are behind the play, ball pressure, rotations, and rim protection.

This is likely important if the model is meant to become interpretable rather than just fit tracking positions. This is also more difficult to determine from data alone, so it is a distant next step. 

### Defender Reactivity

Estimate a defensive trait for how strongly each defender responds to offensive gravity.

This is the "defensive mass" idea. The physics analogy is imperfect because gravitational mass and inertia cancel in Newtonian motion, but as a basketball model it could still make sense: some defenders may stay more attached to scheme while others react more aggressively to offensive threats.

A practical version might estimate defender-specific responsiveness or stiffness rather than calling it mass.

## General Goal

### Court Curvature Analogy

Treat offensive players as creating a court-level influence field, and model defenders as moving through that field.

In this framing:

- offensive player gravity creates "curvature" or pressure on the court
- ball/player position and momentum shape the field
- defenders move according to the resulting local defensive incentives

This more of a conceptual guide than a concrete implementation idea. 

### Ultimate Direction

Build a model of how defense reacts to offensive action.

Given the tracking data, players on the floor, ball location, and offensive movement, the goal is to estimate how much each offensive player changes defensive positioning. The current gravity model is a first version of that idea: baseline defensive positioning plus offensive influence.
