# PPO_SR.md — the brief

This file is the plan of record for the `ppo-sr` branch, reproduced verbatim as given.
Implementation notes, measured deviations and the reasons for them live in
`docs/ppo_sr_implementation.md`; results live in `docs/ppo_sr_results.md`.

---

Create a NEW Git branch dedicated to implementing and evaluating the Sibling Rivalry (SR) method from the following paper:

Paper:
"Keeping Your Distance: Solving Sparse Reward Tasks Using Self-Balancing Shaped Rewards"

NeurIPS 2019

Paper PDF:
https://proceedings.neurips.cc/paper/2019/file/64c26b2a2dcf068c49894bd07e0e6389-Paper.pdf

The goal is to implement PPO + Sibling Rivalry (PPO-SR) for our existing 2D continuous maze navigation environment and compare it against two dense-reward PPO baselines:

1. PPO + Euclidean distance reward
2. PPO + Geodesic distance reward
3. PPO + Sibling Rivalry

The goal is to determine whether Sibling Rivalry provides a meaningful advantage over ordinary dense rewards and geodesic dense rewards for continuous 2D obstacle navigation.

IMPORTANT: Do not modify the mathematical implementation of our existing PPO algorithm.

---

# 1. Create a new branch

First inspect the repository and understand the current architecture.

Then create a new branch:

```
git checkout -b ppo-sr
```

Before implementing anything, inspect:

* Existing PPO implementation
* Environment implementation
* State/observation representation
* Action space
* Maze representation
* Wall/obstacle representation
* Start and goal generation
* Episode termination
* Existing reward implementation
* Training loop
* Evaluation code
* Logging
* Checkpointing
* Configuration system

Reuse the existing architecture wherever possible.

Do not create unnecessary duplicate implementations.

---

# 2. Read and understand the paper

Read the paper carefully before implementing Sibling Rivalry.

Create:

```
docs/ppo_sr_implementation.md
```

Before or during implementation, document:

* The original sparse reward
* The normal dense distance reward
* How Sibling Rivalry works
* How sibling trajectories are generated
* How the closer and farther siblings are determined
* How the anti-goal is constructed
* The SR reward formulation
* The epsilon parameter / trajectory-selection rule
* Which trajectories are retained
* How SR interacts with PPO

Clearly separate:

1. Behavior directly reproduced from the paper
2. Adaptations required for our environment
3. Implementation assumptions

Do not invent a substantially different Sibling Rivalry algorithm.

---

# 3. Preserve the existing PPO implementation

This is critical.

Do NOT modify the core PPO optimization algorithm.

Do not change:

* PPO clipping objective
* Policy loss
* Value loss
* Entropy loss
* GAE
* Advantage calculation
* Optimizer
* Actor architecture
* Critic architecture
* Minibatching
* PPO hyperparameters

unless an existing architectural issue absolutely requires a refactor.

The purpose of this experiment is to compare different reward/trajectory mechanisms while keeping PPO itself fixed.

PPO-SR should operate around the existing PPO training pipeline.

---

# 4. Experiment 1: PPO + Euclidean dense reward

Implement a baseline using ordinary PPO with a dense Euclidean-distance reward.

The reward should be based on the Euclidean distance between the current agent position and the goal.

For example:

```
reward = -euclidean_distance(agent_position, goal_position)
```

If the existing environment already has a Euclidean dense reward, reuse it rather than creating a duplicate.

Document the exact reward definition.

Keep everything else fixed.

---

# 5. Experiment 2: PPO + Geodesic dense reward

Implement a second baseline using a dense reward based on geodesic distance.

The geodesic distance should represent the shortest collision-free path from the agent's current position to the goal while respecting the maze walls/obstacles.

Do NOT simply rename Euclidean distance as geodesic distance.

The implementation must actually account for obstacles.

Prefer a progress-based reward such as:

```
reward =
    previous_geodesic_distance
    - current_geodesic_distance
```

If another formulation is more consistent with the existing environment, use it and document it.

Determine the most appropriate method for computing geodesic distance based on the existing maze representation.

Possible approaches include:

* A*
* Dijkstra
* Visibility graph
* Precomputed shortest-path distances
* Another appropriate shortest-path method

Because the maze is static during an episode, cache or precompute geodesic information whenever possible.

The implementation must be computationally practical for RL training.

Also document:

* How geodesic distance is computed
* How obstacles are handled
* How continuous positions are mapped to the path representation, if necessary
* Whether the distance is exact or approximate
* Computational overhead

---

# 6. Experiment 3: PPO + Sibling Rivalry

Implement the Sibling Rivalry method from the paper.

The underlying PPO implementation must remain identical to the two baselines.

The intended difference is the trajectory/reward mechanism.

The basic process should be:

1. Start two trajectories from the same initial state and goal.
2. Use the same policy to generate both trajectories.
3. Compare their final distances to the goal.
4. Identify the closer and farther sibling.
5. Use the sibling's terminal state as the anti-goal.
6. Construct the Sibling Rivalry reward as described in the paper.
7. Apply the paper's trajectory-selection rules.
8. Feed the resulting trajectories into the existing PPO training pipeline.

Conceptually:

```
trajectory A -> terminal state A
trajectory B -> terminal state B
```

Compare:

```
distance(A_terminal, goal)
distance(B_terminal, goal)
```

The trajectory with the smaller distance is the closer sibling.

The other is the farther sibling.

For each trajectory, use the other sibling's terminal state as its anti-goal.

Implement the actual SR reward and selection mechanism according to the paper rather than using this conceptual description as a substitute for the paper's equations.

---

# 7. Keep the three experiments scientifically comparable

All three methods must use the same:

* Maze layouts
* Obstacle distributions
* Start-state distribution
* Goal distribution
* Observation space
* Action space
* Policy network
* Critic network
* PPO hyperparameters
* Episode horizon
* Training budget
* Evaluation protocol
* Random seeds

The only intended difference should be the reward/trajectory mechanism.

Do not independently tune PPO for each method unless absolutely necessary.

If any hyperparameter must differ, document exactly why.

---

# 8. Multiple maze difficulties

If the existing environment supports difficulty levels, create at least:

### Easy

Few obstacles and wide passages.

### Medium

Multiple obstacles and narrower passages.

### Hard

Multiple obstacles, narrow passages, and layouts where the shortest Euclidean direction strongly conflicts with the feasible route.

The hard environment is especially important because it should expose the local-optimum problem that motivates Sibling Rivalry.

Use the same maze distributions for all three algorithms.

---

# 9. Evaluation metrics

At minimum measure:

* Success rate
* Episode return
* Episode length
* Collision rate
* Final distance to goal
* Path length
* Training sample efficiency

Success rate should be:

```
successful_episodes / total_evaluation_episodes
```

Generate learning curves for:

```
Success Rate vs Environment Steps

Average Return vs Environment Steps

Collision Rate vs Environment Steps
```

If appropriate, also show:

```
Final Distance vs Environment Steps
```

Run multiple random seeds.

Prefer at least 5 seeds if computationally feasible.

Report mean and standard deviation across seeds.

---

# 10. Analyze the core research question

The main hypothesis is:

PPO + Euclidean distance reward can get trapped because Euclidean progress does not necessarily correspond to feasible progress through a maze.

Geodesic reward should reduce this problem because it explicitly incorporates obstacle geometry.

Sibling Rivalry should attempt to escape local optima through its anti-goal mechanism without explicitly providing geodesic information.

Therefore compare:

```
PPO + Euclidean
```

vs.

```
PPO + Geodesic
```

vs.

```
PPO + Sibling Rivalry
```

Do NOT assume beforehand which method will win.

The experiments should determine:

1. Does Euclidean PPO get trapped?
2. Does geodesic reward solve the problem?
3. Does PPO-SR solve the problem?
4. Which method reaches the highest success rate?
5. Which method learns fastest?
6. How does performance change with maze difficulty?
7. Does PPO-SR provide an advantage over simply providing geodesic information?
8. How much computational overhead does geodesic reward introduce?
9. How much additional computation does PPO-SR introduce?

---

# 11. Visualize trajectories

For the same maze, start, and goal, generate trajectory plots for all three methods.

Each visualization should show:

* Maze walls
* Obstacles
* Start
* Goal
* Agent trajectory

Include examples of:

1. PPO + Euclidean successfully navigating
2. PPO + Euclidean getting stuck
3. PPO + Geodesic navigation
4. PPO + Sibling Rivalry navigation

For PPO-SR, if practical, also visualize:

* Sibling trajectory A
* Sibling trajectory B
* Their terminal states
* The anti-goal
* The eventual successful trajectory

These visualizations are important for verifying that the algorithm is behaving as expected.

---

# 12. Add SR debugging information

Make SR-specific logging configurable.

When enabled, record:

* Terminal distance of sibling A
* Terminal distance of sibling B
* Which sibling is closer
* Which sibling is farther
* Anti-goal position
* Whether each trajectory was retained
* SR reward statistics

Do not log excessively at every timestep if it creates a major performance problem.

---

# 13. Unit tests

Add tests for the new functionality.

At minimum:

### Test 1: Euclidean reward

Verify that the Euclidean reward changes correctly with agent-goal distance.

### Test 2: Geodesic reward

Construct a maze where Euclidean distance and geodesic distance disagree.

For example, one point may be geometrically close to the goal but separated by a wall, while another point is farther away in Euclidean distance but has a shorter feasible route.

Verify that the geodesic implementation correctly identifies the shortest collision-free path.

### Test 3: Sibling comparison

Create two artificial trajectories with known terminal positions.

Verify that the trajectory with smaller terminal goal distance is correctly identified as the closer sibling.

### Test 4: Anti-goal

Verify that each trajectory uses the other sibling's terminal state as its anti-goal.

### Test 5: PPO compatibility

Verify that all three methods can execute the existing PPO training loop without changing PPO's optimization logic.

---

# 14. Experiment configuration

Create clean configurations for:

```
PPO + Euclidean

PPO + Geodesic

PPO + Sibling Rivalry
```

Use the existing project configuration conventions.

Each experiment must save:

* Configuration
* Random seed
* Training metrics
* Evaluation metrics
* Model checkpoint
* Final results

Use a consistent directory structure.

---

# 15. Run the experiments

Do not stop after implementing the code.

Actually run:

1. Unit tests
2. Small smoke tests
3. Full training experiments
4. Evaluation
5. Plot generation

If full experiments are computationally expensive, first run a smaller version to verify everything works, then run the intended experiments.

Record all results.

---

# 16. Final report

Create:

```
docs/ppo_sr_results.md
```

The report should contain:

## A. Methodology

Explain:

* PPO + Euclidean dense reward
* PPO + Geodesic dense reward
* PPO + Sibling Rivalry

## B. Environment

Describe:

* Continuous 2D state
* Continuous action
* Maze geometry
* Obstacles
* Start distribution
* Goal distribution
* Episode horizon
* Termination conditions

## C. Reward definitions

Give the exact mathematical or implementation definition of each reward.

## D. PPO configuration

Give all relevant PPO hyperparameters.

## E. Sibling Rivalry configuration

Give all SR-specific hyperparameters and selection rules.

## F. Results

Create a table like:

```
Method                  Success     Collision     Return     Length     Final Distance
PPO + Euclidean         ...         ...           ...        ...        ...
PPO + Geodesic          ...         ...           ...        ...        ...
PPO + SR                ...         ...           ...        ...        ...
```

Report mean and standard deviation across seeds.

## G. Learning curves

Include the generated plots.

## H. Qualitative trajectories

Include representative trajectory visualizations.

## I. Analysis

Explicitly answer:

* Does Euclidean PPO get trapped?
* Does geodesic reward solve the local-optimum problem?
* Does PPO-SR solve it?
* Which method achieves the highest success rate?
* Which method is most sample efficient?
* What happens as maze difficulty increases?
* Does SR outperform geodesic reward?
* What is the computational cost of each method?

## J. Paper fidelity

Clearly state:

* Which parts of the paper were reproduced exactly
* Which parts were adapted
* Why adaptations were necessary
* Any differences between the paper's Point Maze and our environment

Do not claim an exact reproduction if the environment differs materially.

---

# 17. Important research constraint

The purpose of this experiment is to establish a clean comparison:

```
PPO + Euclidean dense reward
          vs.
PPO + Geodesic dense reward
          vs.
PPO + Sibling Rivalry
```

on the SAME continuous 2D maze problem.

Do not modify PPO itself to improve one of the methods.

Do not introduce additional exploration mechanisms unless they are part of the original Sibling Rivalry implementation.

Do not silently tune one method more heavily than another.

Keep the comparison fair and reproducible.

---

# 18. Final response after implementation

When everything is finished, report:

1. Git branch name
2. Files added/modified
3. PPO-SR implementation summary
4. Exact reward definitions
5. Geodesic-distance implementation
6. SR implementation details
7. Unit-test results
8. Training configuration
9. Number of seeds
10. Final evaluation results
11. Generated plots
12. Important observations
13. Deviations from the paper
14. Known limitations
15. Whether PPO-SR actually outperformed Euclidean and geodesic PPO

Most importantly, do not simply report that the implementation works. Use the experiments to determine whether Sibling Rivalry actually provides an advantage on our 2D continuous maze environment.
