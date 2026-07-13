from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def lin_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_lin_vel_xy",
) -> torch.Tensor:
    """Curriculum that expands linear velocity command ranges based on tracking quality.

    Threshold math (why 0.7 works):
        _episode_sums stores: sum_t(func_t * weight * dt)
        reward = mean(episode_sums) / max_episode_length_s
        For a full 1000-step episode with 90% tracking accuracy:
            reward = 0.9 * weight * 0.02 * 1000 / 20.0 = 0.9 * weight
            threshold = weight * 0.7 → 0.9 > 0.7  ✓ advances
        For a 600-step episode (60% survival) with perfect tracking:
            reward = 1.0 * weight * 0.02 * 600 / 20.0 = 0.6 * weight
            threshold = weight * 0.7 → 0.6 < 0.7  ✗ blocked
        This ensures the robot must BOTH survive long AND track well before advancing.

    The retreat mechanism prevents the curriculum from getting stuck at an
    unreachable difficulty level by shrinking back when performance is very poor.
    """
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s

    if env.common_step_counter % env.max_episode_length == 0:
        if reward > reward_term.weight * 0.7:
            # Good tracking with long episodes — expand ranges slowly
            delta_command = torch.tensor([-0.05, 0.05], device=env.device)
            ranges.lin_vel_x = torch.clamp(
                torch.tensor(ranges.lin_vel_x, device=env.device) + delta_command,
                limit_ranges.lin_vel_x[0],
                limit_ranges.lin_vel_x[1],
            ).tolist()
            ranges.lin_vel_y = torch.clamp(
                torch.tensor(ranges.lin_vel_y, device=env.device) + delta_command,
                limit_ranges.lin_vel_y[0],
                limit_ranges.lin_vel_y[1],
            ).tolist()
        elif reward < reward_term.weight * 0.2:
            # Poor tracking — retreat ranges (but never below initial ±0.1)
            new_x_lower = min(ranges.lin_vel_x[0] + 0.05, -0.1)
            new_x_upper = max(ranges.lin_vel_x[1] - 0.05, 0.1)
            ranges.lin_vel_x = [new_x_lower, new_x_upper]
            new_y_lower = min(ranges.lin_vel_y[0] + 0.05, -0.1)
            new_y_upper = max(ranges.lin_vel_y[1] - 0.05, 0.1)
            ranges.lin_vel_y = [new_y_lower, new_y_upper]

    return torch.tensor(ranges.lin_vel_x[1], device=env.device)


def ang_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_ang_vel_z",
) -> torch.Tensor:
    """Curriculum that expands angular velocity command ranges based on tracking quality.

    Uses the same threshold logic as lin_vel_cmd_levels — see its docstring.
    """
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s

    if env.common_step_counter % env.max_episode_length == 0:
        if reward > reward_term.weight * 0.7:
            delta_command = torch.tensor([-0.05, 0.05], device=env.device)
            ranges.ang_vel_z = torch.clamp(
                torch.tensor(ranges.ang_vel_z, device=env.device) + delta_command,
                limit_ranges.ang_vel_z[0],
                limit_ranges.ang_vel_z[1],
            ).tolist()
        elif reward < reward_term.weight * 0.2:
            new_lower = min(ranges.ang_vel_z[0] + 0.05, -0.1)
            new_upper = max(ranges.ang_vel_z[1] - 0.05, 0.1)
            ranges.ang_vel_z = [new_lower, new_upper]

    return torch.tensor(ranges.ang_vel_z[1], device=env.device)
