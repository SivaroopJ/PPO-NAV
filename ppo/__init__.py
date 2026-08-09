"""Your PPO implementation.

    core.py    ActorCritic, explained_variance          <- write this first
    buffer.py  compute_gae, RolloutBuffer               <- then this
    train.py   the loop                                 <- then this
    config.py  Args, YAML/CLI merging                   GIVEN
    utils.py   runtime, env construction, logging       GIVEN

Nothing is imported eagerly here: core/buffer/train raise NotImplementedError
until you write them, and `import ppo.config` should not drag that in.
"""
