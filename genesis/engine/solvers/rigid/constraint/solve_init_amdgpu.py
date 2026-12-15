"""AMDGPU fused, env-minor Jaref initialization and constraint update of the solve init above the cooperative bound.

Elsewhere, the final Jaref initialization and constraint update of func_solve_init_pre run one thread per env
(_func_initialize_Jaref_serial, then func_update_constraint_per_env). At large env counts that is a single wave64 per
SIMD walking long dependent per-env loops, which is latency bound. Here one dispatch covers both, 64 consecutive envs per
wave (the env-last constraint arrays keep the envs of a row in consecutive words) and K lanes per env:
- each lane owns the rows i_row = sub, sub + K, ...: their Jaref (same terms, same order), then their active flag and
  force (_func_update_efc_force_per_row, which only touches its own row on the pyramidal cone);
- after a block barrier, each lane owns the dofs i_d = sub, sub + K, ... of the dense J^T f gather (same row order per
  dof) of a single-island scene, or lane 0 runs the sparse scatter of the env;
- after a second barrier, lane 0 sums the cost in exactly the generic order.
The path is selected at compile time from the static rigid config. Every other configuration keeps the generic path.
"""

import genesis as gs
from genesis.utils.misc import get_gpu_core_count

# Lanes per env (the dispatch runs 64 envs per wave64, one wave per lane share)
K_LANES = 8
# Lanes in flight the dispatch aims for: WAVES_PER_SIMD wave64 per SIMD of every compute unit. K_LANES halves while the
# envs alone (n_envs * K) would exceed it, down to MIN_K_LANES.
WAVES_PER_SIMD = 8
MIN_K_LANES = 2


def k_lanes(jac):
    """Return the lanes per env of the fused pass, from the static env count of the env-last Jacobian."""
    n_envs = jac.shape[2]
    if not isinstance(n_envs, int) or isinstance(n_envs, bool):
        return K_LANES
    # get_gpu_core_count counts 64 lanes per compute unit on AMDGPU, which has 4 SIMDs per compute unit
    n_lanes_max = get_gpu_core_count() * 4 * WAVES_PER_SIMD
    k = K_LANES
    while k > MIN_K_LANES and n_envs * k > n_lanes_max:
        k //= 2
    return k


def is_jaref_update_fused(rigid_config):
    """Return whether the solve init runs the fused AMDGPU Jaref initialization and constraint update."""
    return (
        rigid_config.backend == gs.amdgpu
        and not rigid_config.requires_grad
        and not rigid_config.enable_parallel_init
        and not rigid_config.enable_cooperative_constraint_kernels
        and not rigid_config.enable_constraint_env_first
        and not rigid_config.sparse_solve
        and rigid_config.para_level >= gs.PARA_LEVEL.ALL
        and not rigid_config.enable_elliptic_friction
        and not rigid_config.enable_signorini_contact
    )
