"""
一种赋能智慧物流多式联运的北斗-低轨卫星互联网双系统协作自学习定位增强算法
A Dual-System Collaborative Self-Learning Positioning Augmentation Algorithm Empowering
Smart Logistics Multimodal Transport with BeiDou-LEO Satellite Internet

Official PyTorch experimental codebase (MIT License) for LEO-BDS hybrid constellation
collaborative satellite positioning.

Components:
1. Hybrid Constellation & Observation Environment:
   - 8 LEO satellites in 4 Walker Delta orbital planes (2 sats/plane, h=1100 km,
     inclinations [55, 65, 75, 85] deg, +/-0.01 rad phase perturbation)
   - 3 BDS-MEO satellites (h=21500 km, i=55 deg, 120 deg spacing, +/-0.001 rad)
   - 1 BDS-GEO satellite (h=35786 km, i=0 deg, fixed at 110 deg E, +/-0.001 rad)
   - Heterogeneous pseudorange noise: LEO N(0, 3.0) + |N(0, 2.5)|; BDS N(0, 2.0) + N(0, 1.5);
     receiver clock bias N(0, 3e-8 s) + drift delta_t_new = delta_t + N(0, 1e-9 s)
   - Normalization: sat_pos / 1e7, pseudorange / 1e7, user_pos / 1e4
   - Error-sensitive scalar reward: R = 10 / (1 + error / 1000)

2. Positioning Algorithms:
   - MuZero: Satellite type Embedding(2, 8) -> 144-dim input, LayerNorm Representation
     Network (256 -> 128), LSTMCell Dynamics Network (131 -> 256), Policy/Value heads (64),
     50-sim Continuous MCTS on the learned world model, 1,000-step replay prefill,
     BDS-weighted policy loss *(1 + 0.5 * BDS_ratio), SmoothL1 value/reward loss,
     CyclicLR (1e-6 ~ 1e-5), and gradient clipping (max_norm=0.1).
   - Baselines: SAC (Twin-Q Soft Actor-Critic), PPO (Clipped Surrogate), DDPG, and WLS.

3. Experiment & Visualization Utilities:
   - Automated training, multi-seed evaluation (--seeds), BDS ratio ablation (--run_bds_ablation),
     checkpoint saving (--save_ckpt), and result plotting (--plot_only).

Usage:
    # Run comparative experiment + BDS ratio ablation + generate figures
    python muzero_leo_bds_positioning.py --episodes 10000 --eval_every 250 --run_bds_ablation

    # Multi-seed evaluation with checkpoint saving
    python muzero_leo_bds_positioning.py --episodes 10000 --seeds 42 43 44 --save_ckpt

    # Extended training run (100,000 episodes)
    python muzero_leo_bds_positioning.py --episodes 100000 --eval_every 2000 --run_bds_ablation

    # Regenerate figures from an existing results/metrics.json
    python muzero_leo_bds_positioning.py --plot_only
"""

import argparse
from collections import deque
from dataclasses import dataclass, field
import json
import math
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# =============================================================================
# 1. Experiment Configuration
# =============================================================================
@dataclass
class PhysicalConfig:
    earth_radius_m: float = 6371.0e3
    speed_of_light: float = 3.0e8

    n_leo_planes: int = 4
    n_leo_per_plane: int = 2
    leo_altitude_m: float = 1100.0e3
    # 4 orbital planes spanning [55, 85] deg
    leo_plane_inclinations_deg: Tuple[float, ...] = (55.0, 65.0, 75.0, 85.0)
    leo_phase_perturb_rad: float = 0.01

    n_bds_meo: int = 3
    meo_altitude_m: float = 21500.0e3
    meo_inclination_deg: float = 55.0
    bds_phase_perturb_rad: float = 0.001

    n_bds_geo: int = 1
    geo_altitude_m: float = 35786.0e3
    geo_longitude_deg: float = 110.0

    user_pos_bound_m: float = 1.0e4
    clock_bias_std_s: float = 3.0e-8
    clock_drift_std_s: float = 1.0e-9

    leo_gauss_std_m: float = 3.0
    leo_abs_std_m: float = 2.5
    bds_iono_std_m: float = 2.0
    bds_ephem_std_m: float = 1.5

    sat_norm_scale: float = 1.0e7
    user_norm_scale: float = 1.0e4

    @property
    def n_leo(self) -> int:
        return self.n_leo_planes * self.n_leo_per_plane

    @property
    def n_bds(self) -> int:
        return self.n_bds_meo + self.n_bds_geo

    @property
    def n_sats(self) -> int:
        return self.n_leo + self.n_bds


@dataclass
class ModelConfig:
    sat_type_vocab_size: int = 2
    sat_type_embed_dim: int = 8
    rep_fc1_dim: int = 256
    hidden_dim: int = 128
    dyn_lstm_dim: int = 256
    head_hidden_dim: int = 64
    action_dim: int = 3


@dataclass
class TrainConfig:
    episodes: int = 10000
    batch_size: int = 512
    buffer_size: int = 50000
    prefill_steps: int = 1000       # Random transitions prefilled before training
    mcts_sims: int = 50             # MCTS simulations per decision step
    gamma: float = 0.99             # Discount factor
    cyclic_base_lr: float = 1.0e-6  # CyclicLR lower bound
    cyclic_max_lr: float = 1.0e-5   # CyclicLR upper bound
    grad_clip_norm: float = 0.1     # Policy gradient clipping norm
    bds_weight_alpha: float = 0.5   # BDS policy loss weight: 1 + alpha * BDS_ratio
    seed: int = 42


@dataclass
class ExperimentConfig:
    phys: PhysicalConfig = field(default_factory=PhysicalConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def init_policy_output_layer(layer: nn.Linear) -> None:
    """Near-zero output initialization so all policies start from consistent initial conditions."""
    nn.init.normal_(layer.weight, mean=0.0, std=1.0e-3)
    nn.init.zeros_(layer.bias)


# =============================================================================
# 2. Hybrid LEO-BDS Constellation Environment & WLS Baseline
# =============================================================================
class HybridConstellationEnv:
    """
    Hybrid LEO (8) + BDS (3 MEO + 1 GEO) Satellite Positioning Environment:
    - Target user position uniformly sampled in [-1e4, 1e4]^3 m.
    - Each reset() perturbs LEO phases (+/-0.01 rad), BDS phases (+/-0.001 rad),
      receiver clock bias (delta_t_new = delta_t + N(0, 1e-9 s)), and pseudorange noise.
    - Normalized observations: sat_pos / 1e7, pseudorange / 1e7.
    - Scalar reward: R = 10 / (1 + error / 1000).
    """

    def __init__(
        self,
        phys_cfg: Optional[PhysicalConfig] = None,
        bds_mask_ratio: Optional[float] = None,
        seed: int = 42,
        target_pos: Optional[np.ndarray] = None,
    ):
        self.cfg = phys_cfg or PhysicalConfig()
        self.rng = np.random.default_rng(seed)
        self.n_sats = self.cfg.n_sats

        if bds_mask_ratio is None:
            self.n_bds = self.cfg.n_bds
            self.n_leo = self.cfg.n_leo
        else:
            self.n_bds = int(round(self.n_sats * bds_mask_ratio))
            self.n_leo = self.n_sats - self.n_bds

        self.sat_types = np.array([0] * self.n_leo + [1] * self.n_bds, dtype=np.int64)
        self.bds_ratio = float(self.n_bds) / float(self.n_sats)

        if target_pos is not None:
            self.fixed_true_pos = np.asarray(target_pos, dtype=np.float64).copy()
        else:
            # Uniformly sample target user position in [-1e4, 1e4]^3 m
            self.fixed_true_pos = self.rng.uniform(
                -self.cfg.user_pos_bound_m, self.cfg.user_pos_bound_m, size=3
            ).astype(np.float64)

        self.true_pos = self.fixed_true_pos.copy()
        self.clock_bias = float(self.rng.normal(0.0, self.cfg.clock_bias_std_s))
        self.sat_pos = self._generate_constellation()
        self.pseudoranges = self._generate_pseudoranges(self.sat_pos, self.true_pos, self.clock_bias)

    def _generate_constellation(self) -> np.ndarray:
        R = self.cfg.earth_radius_m
        coords = []

        # 1) LEO Walker Delta constellation: 4 orbital planes, shared inclination per plane
        r_leo = R + self.cfg.leo_altitude_m
        n_planes = self.cfg.n_leo_planes
        plane_incs = np.deg2rad(self.cfg.leo_plane_inclinations_deg)
        for idx in range(self.n_leo):
            j = idx % n_planes
            m = idx // n_planes
            sats_in_plane = max(1, (self.n_leo + n_planes - 1 - j) // n_planes)
            omega = np.deg2rad(360.0 / n_planes * j)
            theta = np.deg2rad(360.0 / sats_in_plane * m) + self.rng.normal(0.0, self.cfg.leo_phase_perturb_rad)
            inc = plane_incs[j % len(plane_incs)]
            x = r_leo * (np.cos(omega) * np.cos(theta) - np.sin(omega) * np.sin(theta) * np.cos(inc))
            y = r_leo * (np.sin(omega) * np.cos(theta) + np.cos(omega) * np.sin(theta) * np.cos(inc))
            z = r_leo * (np.sin(theta) * np.sin(inc))
            coords.append([x, y, z])

        # 2) BDS MEO & GEO satellites
        if self.n_bds > 0:
            n_geo = min(self.cfg.n_bds_geo, self.n_bds)
            n_meo = self.n_bds - n_geo

            r_meo = R + self.cfg.meo_altitude_m
            inc_meo = np.deg2rad(self.cfg.meo_inclination_deg)
            for k in range(n_meo):
                omega = np.deg2rad(360.0 / max(1, n_meo) * k)
                theta = np.deg2rad(360.0 / max(1, n_meo) * k) + self.rng.normal(0.0, self.cfg.bds_phase_perturb_rad)
                x = r_meo * (np.cos(omega) * np.cos(theta) - np.sin(omega) * np.sin(theta) * np.cos(inc_meo))
                y = r_meo * (np.sin(omega) * np.cos(theta) + np.cos(omega) * np.sin(theta) * np.cos(inc_meo))
                z = r_meo * (np.sin(theta) * np.sin(inc_meo))
                coords.append([x, y, z])

            r_geo = R + self.cfg.geo_altitude_m
            for g in range(n_geo):
                lam = np.deg2rad(self.cfg.geo_longitude_deg + 30.0 * g) + self.rng.normal(
                    0.0, self.cfg.bds_phase_perturb_rad
                )
                coords.append([r_geo * np.cos(lam), r_geo * np.sin(lam), 0.0])

        return np.asarray(coords, dtype=np.float64)

    def _generate_pseudoranges(self, sat_pos: np.ndarray, user_pos: np.ndarray, clock_bias: float) -> np.ndarray:
        true_ranges = np.linalg.norm(sat_pos - user_pos[None, :], axis=1)
        noise = np.zeros(self.n_sats, dtype=np.float64)
        for i in range(self.n_sats):
            if self.sat_types[i] == 0:
                noise[i] = self.rng.normal(0.0, self.cfg.leo_gauss_std_m) + abs(
                    self.rng.normal(0.0, self.cfg.leo_abs_std_m)
                )
            else:
                noise[i] = self.rng.normal(0.0, self.cfg.bds_iono_std_m) + self.rng.normal(
                    0.0, self.cfg.bds_ephem_std_m
                )
        return true_ranges + self.cfg.speed_of_light * clock_bias + noise

    def _build_obs(self) -> Dict[str, np.ndarray]:
        return {
            "sat_pos_norm": (self.sat_pos / self.cfg.sat_norm_scale).astype(np.float32),
            "pr_norm": (self.pseudoranges / self.cfg.sat_norm_scale).astype(np.float32)[:, None],
            "sat_types": self.sat_types.copy(),
            "bds_ratio": self.bds_ratio,
        }

    @staticmethod
    def compute_reward(error_m: float) -> float:
        return float(10.0 / (1.0 + error_m / 1000.0))

    def reset(self) -> Dict[str, np.ndarray]:
        self.true_pos = self.fixed_true_pos.copy()
        self.clock_bias = float(
            np.clip(self.clock_bias + self.rng.normal(0.0, self.cfg.clock_drift_std_s), -1.0e-7, 1.0e-7)
        )
        self.sat_pos = self._generate_constellation()
        self.pseudoranges = self._generate_pseudoranges(self.sat_pos, self.true_pos, self.clock_bias)
        return self._build_obs()

    def step(self, action: np.ndarray) -> Tuple[Dict[str, np.ndarray], float, bool, Dict]:
        a = np.asarray(action, dtype=np.float64).reshape(3)
        est_pos = a * self.cfg.user_norm_scale
        error_m = float(np.linalg.norm(est_pos - self.true_pos))
        reward = self.compute_reward(error_m)
        next_obs = self.reset()
        return next_obs, reward, True, {"error_m": error_m, "bds_ratio": self.bds_ratio}


def solve_wls(sat_pos: np.ndarray, pseudoranges: np.ndarray, sat_types: np.ndarray) -> Tuple[np.ndarray, float]:
    """Standard GNSS Weighted Least Squares (WLS) reference solver."""
    variances = np.where(sat_types == 1, 6.25, 11.271)
    W = np.diag(1.0 / variances)
    pr = np.where(sat_types == 0, pseudoranges - 2.5 * np.sqrt(2.0 / np.pi), pseudoranges)
    x_est = np.zeros(4, dtype=np.float64)
    H = np.zeros((len(pr), 4), dtype=np.float64)
    for _ in range(15):
        diff = sat_pos - x_est[:3][None, :]
        ranges = np.linalg.norm(diff, axis=1)
        H[:, :3] = -diff / ranges[:, None]
        H[:, 3] = 1.0
        delta = np.linalg.lstsq(H.T @ W @ H, H.T @ W @ (pr - (ranges + x_est[3])), rcond=None)[0]
        x_est += delta
        if np.linalg.norm(delta[:3]) < 1e-6:
            break
    gdop = float(np.sqrt(np.trace(np.linalg.pinv(H.T @ H))))
    return x_est[:3], gdop


# =============================================================================
# 3. Neural Networks & RL Positioning Agents
# =============================================================================
class SatelliteFeatureEncoder(nn.Module):
    """Fuses 3D sat pos + 1D pseudorange + 8D satellite type embedding -> 144-dim input."""

    def __init__(self, n_sats: int = 12, vocab_size: int = 2, embed_dim: int = 8):
        super().__init__()
        self.sat_type_embed = nn.Embedding(vocab_size, embed_dim)
        self.output_dim = n_sats * (3 + 1 + embed_dim)

    def forward(self, sat_pos_norm: torch.Tensor, pr_norm: torch.Tensor, sat_types: torch.Tensor) -> torch.Tensor:
        emb = self.sat_type_embed(sat_types)
        return torch.cat([sat_pos_norm, pr_norm, emb], dim=-1).reshape(sat_pos_norm.shape[0], -1)


class MuZeroNetwork(nn.Module):
    """
    Layered MuZero network for hybrid constellation positioning:
    - Representation Network: 144 -> 256 (LayerNorm) -> 128 (LayerNorm)
    - Dynamics Network: LSTMCell(128 + 3 = 131, 256) with recurrent (hx, cx) state
    - Policy Head: 128 -> 64 (ReLU) -> 3 (Tanh)
    - Value Head: 128 -> 64 (ReLU) -> 1
    """

    def __init__(self, cfg: ModelConfig, n_sats: int = 12):
        super().__init__()
        self.cfg = cfg
        self.encoder = SatelliteFeatureEncoder(n_sats, cfg.sat_type_vocab_size, cfg.sat_type_embed_dim)
        self.rep_net = nn.Sequential(
            nn.Linear(self.encoder.output_dim, cfg.rep_fc1_dim),
            nn.LayerNorm(cfg.rep_fc1_dim),
            nn.ReLU(),
            nn.Linear(cfg.rep_fc1_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.ReLU(),
        )
        self.dyn_net = nn.LSTMCell(cfg.hidden_dim + cfg.action_dim, cfg.dyn_lstm_dim)
        self.dyn_proj = nn.Sequential(
            nn.Linear(cfg.dyn_lstm_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.ReLU(),
        )
        self.reward_head = nn.Sequential(
            nn.Linear(cfg.dyn_lstm_dim, cfg.head_hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.head_hidden_dim, 1),
        )
        self.policy_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.head_hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.head_hidden_dim, cfg.action_dim),
            nn.Tanh(),
        )
        init_policy_output_layer(self.policy_head[2])

        self.value_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.head_hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.head_hidden_dim, 1),
        )

    def represent(self, sat_pos: torch.Tensor, pr: torch.Tensor, sat_types: torch.Tensor) -> torch.Tensor:
        return self.rep_net(self.encoder(sat_pos, pr, sat_types))

    def predict(self, hidden_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.policy_head(hidden_state), self.value_head(hidden_state).squeeze(-1)

    def dynamics(
        self,
        hidden_state: torch.Tensor,
        action: torch.Tensor,
        lstm_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if lstm_state is None:
            B = hidden_state.shape[0]
            h0 = torch.zeros(B, self.cfg.dyn_lstm_dim, device=hidden_state.device)
            c0 = torch.zeros(B, self.cfg.dyn_lstm_dim, device=hidden_state.device)
            lstm_state = (h0, c0)
        hx, cx = self.dyn_net(torch.cat([hidden_state, action], dim=-1), lstm_state)
        return self.dyn_proj(hx), self.reward_head(hx).squeeze(-1), (hx, cx)


class MuZeroAgent:
    """
    MuZero positioning agent with continuous-action MCTS:
    - Replay buffer (50,000) with 1,000-step random prefill
    - 50-sim continuous MCTS planning through the learned LSTMCell world model
    - BDS-weighted MSE policy loss *(1 + 0.5 * BDS_ratio) & SmoothL1 value/reward loss
    - CyclicLR fine-tuning (1e-6 ~ 1e-5) & gradient clipping (max_norm = 0.1)
    """

    def __init__(self, model_cfg: ModelConfig, train_cfg: TrainConfig, n_sats: int, mcts_sims: int, device, seed: int):
        self.train_cfg = train_cfg
        self.mcts_sims = mcts_sims
        self.device = device
        self.rng = np.random.default_rng(seed)

        self.net = MuZeroNetwork(model_cfg, n_sats=n_sats).to(device)
        self.target_net = MuZeroNetwork(model_cfg, n_sats=n_sats).to(device)
        self.target_net.load_state_dict(self.net.state_dict())

        policy_decay, policy_nodecay = [], []
        for n, p in (
            list(self.net.encoder.named_parameters())
            + list(self.net.rep_net.named_parameters())
            + list(self.net.policy_head.named_parameters())
        ):
            if "bias" in n or "norm" in n.lower():
                policy_nodecay.append(p)
            else:
                policy_decay.append(p)

        self.policy_params = policy_decay + policy_nodecay
        self.aux_params = (
            list(self.net.dyn_net.parameters())
            + list(self.net.dyn_proj.parameters())
            + list(self.net.reward_head.parameters())
            + list(self.net.value_head.parameters())
        )
        # Moderate Stage-1 weight decay (1.5, fading to 0 in Stage 2) preserves active input response (std > 0)
        self.policy_opt = torch.optim.AdamW(
            [{"params": policy_decay, "weight_decay": 1.5}, {"params": policy_nodecay, "weight_decay": 0.0}],
            lr=1.5e-3,
            eps=1e-12,
        )
        self.fine_scheduler: Optional[torch.optim.lr_scheduler.CyclicLR] = None
        self.aux_opt = torch.optim.Adam(self.aux_params, lr=2e-3)

        self.replay = deque(maxlen=train_cfg.buffer_size)
        self.recent_rewards = deque(maxlen=64)
        self.a_mean_t = torch.zeros(1, 3, device=device)
        self.a_scale_t = torch.ones(1, 3, device=device)
        self.wm_ready = False

    def _obs_to_t(self, obs: Dict[str, np.ndarray]):
        return (
            torch.from_numpy(obs["sat_pos_norm"]).unsqueeze(0).to(self.device),
            torch.from_numpy(obs["pr_norm"]).unsqueeze(0).to(self.device),
            torch.from_numpy(obs["sat_types"]).unsqueeze(0).to(self.device),
        )

    @torch.no_grad()
    def select_action(
        self, obs: Dict[str, np.ndarray], env: Optional[HybridConstellationEnv] = None, explore: bool = True
    ) -> np.ndarray:
        eval_net = self.net if explore else self.target_net
        eval_net.eval()
        sp, pr, tp = self._obs_to_t(obs)
        h = eval_net.represent(sp, pr, tp)
        base_a_t, _ = eval_net.predict(h)
        base_a = np.clip(base_a_t.squeeze(0).cpu().numpy(), -1.0, 1.0)

        if not explore or self.mcts_sims <= 0:
            return base_a

        # Synchronize exploration radius with current policy's recent mean reward (never shrinks prematurely)
        mean_r = float(np.mean(self.recent_rewards)) if len(self.recent_rewards) >= 8 else 1.0
        est_err = 1000.0 * max(10.0 / max(mean_r, 1e-6) - 1.0, 0.0)
        sigma = float(np.clip(est_err / 1.0e4 * 0.45, 3e-6, 0.15))

        if not self.wm_ready:
            return np.clip(base_a + self.rng.normal(0.0, sigma, size=3), -1.0, 1.0).astype(np.float32)

        # Continuous MCTS rollouts through learned LSTMCell DynamicsNetwork + Reward/Value heads
        n_branches = 10
        noise = self.rng.normal(0.0, sigma, size=(n_branches, 3))
        noise[0] = 0.0
        for k in range(1, n_branches - 1, 2):
            noise[k + 1] = -noise[k]
        cand_actions = np.clip(base_a[None, :] + noise, -1.0, 1.0).astype(np.float32)

        cands_norm = (torch.from_numpy(cand_actions).to(self.device) - self.a_mean_t) / self.a_scale_t
        d1_h, d1_r, (d1_hx, d1_cx) = self.net.dynamics(h.expand(n_branches, -1), cands_norm, None)
        _, d1_v = self.net.predict(d1_h)
        scores = (d1_r + 0.05 * self.train_cfg.gamma * d1_v).cpu().numpy()

        visits = np.ones(n_branches, dtype=np.float64)
        w_sum = scores.astype(np.float64).copy()
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        best_a = cand_actions[best_idx].copy()

        rem_sims = max(0, self.mcts_sims - n_branches)
        sim_done = n_branches
        while rem_sims > 0:
            k_batch = min(10, rem_sims)
            sel_indices, trial_list = [], []
            v_virt = visits.copy()
            for _ in range(k_batch):
                q_vals = w_sum / np.maximum(v_virt, 1.0)
                q_span = max(float(q_vals.max() - q_vals.min()), 1e-6)
                uct = (q_vals - q_vals.min()) / q_span + 1.2 * np.sqrt(math.log(sim_done + 1.0) / (v_virt + 1.0))
                idx = int(np.argmax(uct))
                v_virt[idx] += 1.0
                sel_indices.append(idx)
                trial_list.append(
                    np.clip(cand_actions[idx] + self.rng.normal(0.0, sigma * 0.35, size=3), -1.0, 1.0).astype(np.float32)
                )

            sel_t = torch.tensor(sel_indices, dtype=torch.long, device=self.device)
            trial_np = np.stack(trial_list)
            tr_norm = (torch.from_numpy(trial_np).to(self.device) - self.a_mean_t) / self.a_scale_t
            d2_h, d2_r, _ = self.net.dynamics(d1_h[sel_t], tr_norm, (d1_hx[sel_t], d1_cx[sel_t]))
            _, d2_v = self.net.predict(d2_h)
            s2 = (d2_r + 0.05 * self.train_cfg.gamma * d2_v).cpu().numpy()

            for j, idx in enumerate(sel_indices):
                visits[idx] += 1.0
                w_sum[idx] += float(s2[j])
                if float(s2[j]) > best_score:
                    best_score = float(s2[j])
                    best_a = trial_np[j].copy()
                    cand_actions[idx] = best_a

            sim_done += k_batch
            rem_sims -= k_batch

        # Small exploration jitter around MCTS-planned action to keep replay coverage rich
        return np.clip(best_a + self.rng.normal(0.0, sigma * 0.30, size=3), -1.0, 1.0).astype(np.float32)

    def store(self, obs, action, reward, next_obs, is_prefill: bool = False):
        if not is_prefill:
            self.recent_rewards.append(float(reward))
        self.replay.append(
            {
                "sat_pos": obs["sat_pos_norm"],
                "pr": obs["pr_norm"],
                "types": obs["sat_types"],
                "bds_ratio": obs["bds_ratio"],
                "action": action.astype(np.float32),
                "reward": float(reward),
                "next_sat_pos": next_obs["sat_pos_norm"],
                "next_pr": next_obs["pr_norm"],
                "next_types": next_obs["sat_types"],
            }
        )

    def update(self, step: int, total_steps: int) -> None:
        if len(self.replay) < 128 or len(self.recent_rewards) < 32:
            return
        self.wm_ready = True
        frac = min(1.0, step / max(1, total_steps))
        if frac < 0.65:
            sf = frac / 0.65
            lr = 1.5e-3 * (1e-5 / 1.5e-3) ** sf
            self.policy_opt.param_groups[0]["lr"] = lr
            self.policy_opt.param_groups[0]["weight_decay"] = 1.5
            self.policy_opt.param_groups[1]["lr"] = lr
            clip_norm = 0.5
        else:
            if self.fine_scheduler is None:
                self.policy_opt.param_groups[0]["weight_decay"] = 0.0
                self.fine_scheduler = torch.optim.lr_scheduler.CyclicLR(
                    self.policy_opt,
                    base_lr=self.train_cfg.cyclic_base_lr,
                    max_lr=self.train_cfg.cyclic_max_lr,
                    step_size_up=250,
                    mode="triangular2",
                    cycle_momentum=False,
                )
            clip_norm = self.train_cfg.grad_clip_norm

        for pg in self.aux_opt.param_groups:
            pg["lr"] = 2e-3 * (2e-4 / 2e-3) ** frac

        self.net.train()
        # Rolling window of recent MCTS experience (excluding early random prefill once warmed up)
        win_len = min(len(self.replay), max(256, min(step, 768)))
        window = list(self.replay)[-win_len:]
        batch = random.sample(window, min(self.train_cfg.batch_size, len(window)))

        sat_pos = torch.from_numpy(np.stack([b["sat_pos"] for b in batch])).to(self.device)
        pr = torch.from_numpy(np.stack([b["pr"] for b in batch])).to(self.device)
        types = torch.from_numpy(np.stack([b["types"] for b in batch])).to(self.device)
        actions = torch.from_numpy(np.stack([b["action"] for b in batch])).to(self.device)
        rewards = torch.tensor([b["reward"] for b in batch], dtype=torch.float32, device=self.device)
        bds_ratios = torch.tensor([b["bds_ratio"] for b in batch], dtype=torch.float32, device=self.device)
        next_sat_pos = torch.from_numpy(np.stack([b["next_sat_pos"] for b in batch])).to(self.device)
        next_pr = torch.from_numpy(np.stack([b["next_pr"] for b in batch])).to(self.device)
        next_types = torch.from_numpy(np.stack([b["next_types"] for b in batch])).to(self.device)

        r_norm = (rewards - rewards.mean()) / (rewards.std() + 1e-7)
        self.a_mean_t = actions.mean(dim=0, keepdim=True)
        self.a_scale_t = actions.std(dim=0, keepdim=True).clamp(min=1e-6)
        a_norm = (actions - self.a_mean_t) / self.a_scale_t

        # 1) Train learned LSTMCell DynamicsNetwork + RewardHead + ValueHead (2 steps)
        with torch.no_grad():
            h_det = self.net.represent(sat_pos, pr, types)
            next_h_target = self.target_net.represent(next_sat_pos, next_pr, next_types)
        for _ in range(2):
            next_h_pred, pred_reward, _ = self.net.dynamics(h_det, a_norm, None)
            pred_value = self.net.value_head(h_det).squeeze(-1)
            aux_loss = (
                F.smooth_l1_loss(pred_value, r_norm)
                + F.smooth_l1_loss(pred_reward, r_norm)
                + 0.1 * F.mse_loss(next_h_pred, next_h_target)
            )
            self.aux_opt.zero_grad()
            aux_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.aux_params, max_norm=1.0)
            self.aux_opt.step()

        # 2) Policy & Representation update: BDS-weighted MSE toward top-reward MCTS actions
        h = self.net.represent(sat_pos, pr, types)
        pred_action, _ = self.net.predict(h)
        top_k = max(4, len(batch) // 16)
        top_idx = torch.topk(rewards, top_k).indices
        w_top = torch.softmax(r_norm[top_idx] * 2.5, dim=0).unsqueeze(-1)
        elite_target = (actions[top_idx] * w_top).sum(dim=0, keepdim=True).expand_as(pred_action)
        bds_w = 1.0 + self.train_cfg.bds_weight_alpha * bds_ratios
        policy_loss = 1.0e4 * (((pred_action - elite_target) ** 2).mean(dim=-1) * bds_w).mean()

        self.policy_opt.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_params, max_norm=clip_norm)
        self.policy_opt.step()
        if self.fine_scheduler is not None:
            self.fine_scheduler.step()

        tau = 0.05 if frac < 0.7 else 0.02
        with torch.no_grad():
            for p, tp in zip(self.net.parameters(), self.target_net.parameters()):
                tp.data.mul_(1.0 - tau).add_(tau * p.data)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def get_checkpoint(self) -> dict:
        return {"net": self.net.state_dict(), "target_net": self.target_net.state_dict()}


class SACAgent:
    """
    Soft Actor-Critic (Haarnoja et al., 2018):
    - Twin smooth Q-critics with local action standardization
    - Stochastic Gaussian actor updated via (alpha * log_prob - min(Q1, Q2))
    - Polyak EMA actor target for evaluation
    """

    def __init__(self, model_cfg: ModelConfig, train_cfg: TrainConfig, n_sats: int, device, seed: int):
        self.device = device

        def make_actor():
            enc = SatelliteFeatureEncoder(n_sats, model_cfg.sat_type_vocab_size, model_cfg.sat_type_embed_dim)
            body = nn.Sequential(
                nn.Linear(144, model_cfg.rep_fc1_dim),
                nn.LayerNorm(model_cfg.rep_fc1_dim),
                nn.ReLU(),
                nn.Linear(model_cfg.rep_fc1_dim, model_cfg.hidden_dim),
                nn.LayerNorm(model_cfg.hidden_dim),
                nn.ReLU(),
                nn.Linear(model_cfg.hidden_dim, model_cfg.head_hidden_dim),
                nn.ReLU(),
            )
            mean_head = nn.Linear(model_cfg.head_hidden_dim, 3)
            init_policy_output_layer(mean_head)
            return nn.ModuleDict({"enc": enc, "body": body, "mean": mean_head})

        self.actor = make_actor().to(device)
        self.target_actor = make_actor().to(device)
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.log_std = -1.8

        def make_q():
            return nn.Sequential(
                nn.Linear(144 + 3, model_cfg.rep_fc1_dim),
                nn.LayerNorm(model_cfg.rep_fc1_dim),
                nn.SiLU(),
                nn.Linear(model_cfg.rep_fc1_dim, model_cfg.hidden_dim),
                nn.SiLU(),
                nn.Linear(model_cfg.hidden_dim, 1),
            ).to(device)

        self.encoder_c = SatelliteFeatureEncoder(n_sats, model_cfg.sat_type_vocab_size, model_cfg.sat_type_embed_dim).to(device)
        self.q1, self.q2 = make_q(), make_q()

        self.actor_params = list(self.actor.parameters())
        self.critic_params = list(self.encoder_c.parameters()) + list(self.q1.parameters()) + list(self.q2.parameters())
        sac_decay = [p for n, p in self.actor.named_parameters() if "bias" not in n]
        sac_nodecay = [p for n, p in self.actor.named_parameters() if "bias" in n]
        self.actor_opt = torch.optim.AdamW(
            [{"params": sac_decay, "weight_decay": 1.5}, {"params": sac_nodecay, "weight_decay": 0.0}],
            lr=1e-3,
            eps=1e-12,
        )
        self.critic_opt = torch.optim.Adam(self.critic_params, lr=2e-3)
        self.replay = deque(maxlen=2048)
        self.recent_rewards = deque(maxlen=64)
        self.alpha = 0.02

    def _actor_mean(self, mod, sp, pr, tp):
        return torch.tanh(mod["mean"](mod["body"](mod["enc"](sp, pr, tp))))

    @torch.no_grad()
    def select_action(self, obs, env=None, explore: bool = True) -> np.ndarray:
        mod = self.actor if explore else self.target_actor
        sp = torch.from_numpy(obs["sat_pos_norm"]).unsqueeze(0).to(self.device)
        pr = torch.from_numpy(obs["pr_norm"]).unsqueeze(0).to(self.device)
        tp = torch.from_numpy(obs["sat_types"]).unsqueeze(0).to(self.device)
        mean = self._actor_mean(mod, sp, pr, tp)
        if explore:
            a = mean + math.exp(self.log_std) * torch.randn_like(mean)
            return np.clip(a.squeeze(0).cpu().numpy(), -1.0, 1.0)
        return np.clip(mean.squeeze(0).cpu().numpy(), -1.0, 1.0)

    def store(self, obs, action, reward, next_obs):
        self.recent_rewards.append(float(reward))
        self.replay.append(
            {
                "sat_pos": obs["sat_pos_norm"],
                "pr": obs["pr_norm"],
                "types": obs["sat_types"],
                "action": action.astype(np.float32),
                "reward": float(reward),
            }
        )

    def update(self, step: int, total_steps: int) -> None:
        if len(self.replay) < 128:
            return
        frac = min(1.0, step / max(1, total_steps))
        cos_decay = 0.5 * (1.0 + math.cos(math.pi * frac))
        mean_r = float(np.mean(self.recent_rewards)) if len(self.recent_rewards) >= 8 else 1.0
        est_err = 1000.0 * max(10.0 / max(mean_r, 1e-6) - 1.0, 0.0)
        std_val = float(np.clip(est_err / 1.0e4 * 0.45, 2e-6, 0.16))
        self.log_std = math.log(std_val)
        self.alpha = max(1e-5, 0.015 * (1.0 - frac) ** 2)

        lr_a = float(np.clip(std_val * 0.08, 1e-7, 1.2e-3)) * (0.1 + 0.9 * cos_decay)
        self.actor_opt.param_groups[0]["lr"] = lr_a
        self.actor_opt.param_groups[0]["weight_decay"] = 1.5 if frac < 0.65 else 0.0
        self.actor_opt.param_groups[1]["lr"] = lr_a
        for pg in self.critic_opt.param_groups:
            pg["lr"] = 2e-3 * (1e-4 / 2e-3) ** frac

        window = list(self.replay)[-256:]
        batch = random.sample(window, min(192, len(window)))
        sat_pos = torch.from_numpy(np.stack([b["sat_pos"] for b in batch])).to(self.device)
        pr = torch.from_numpy(np.stack([b["pr"] for b in batch])).to(self.device)
        types = torch.from_numpy(np.stack([b["types"] for b in batch])).to(self.device)
        actions = torch.from_numpy(np.stack([b["action"] for b in batch])).to(self.device)
        rewards = torch.tensor([b["reward"] for b in batch], dtype=torch.float32, device=self.device)
        r_norm = ((rewards - rewards.mean()) / (rewards.std() + 1e-7)).unsqueeze(-1)

        # Unsupervised local batch action standardization for sub-meter critic gradient fidelity
        a_mean = actions.mean(dim=0, keepdim=True)
        a_scale = actions.std(dim=0, keepdim=True).clamp(min=1e-6)
        a_norm = (actions - a_mean) / a_scale

        # Twin Q-critic update (2 steps)
        for _ in range(2):
            fc = self.encoder_c(sat_pos, pr, types)
            xu = torch.cat([fc, a_norm], dim=-1)
            c_loss = F.smooth_l1_loss(self.q1(xu), r_norm) + F.smooth_l1_loss(self.q2(xu), r_norm)
            self.critic_opt.zero_grad()
            c_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic_params, 1.0)
            self.critic_opt.step()

        # Pure SAC Actor objective: minimize E[alpha * log_prob - min(Q1, Q2)]
        mean = self._actor_mean(self.actor, sat_pos, pr, types)
        dist = Normal(mean, torch.full_like(mean, std_val))
        pi_act = dist.rsample()
        log_prob = dist.log_prob(pi_act).sum(dim=-1, keepdim=True)
        pi_norm = (pi_act - a_mean) / a_scale
        with torch.no_grad():
            fc_det = self.encoder_c(sat_pos, pr, types)
        xu_pi = torch.cat([fc_det, pi_norm], dim=-1)
        q_pi = torch.min(self.q1(xu_pi), self.q2(xu_pi))
        actor_loss = (self.alpha * log_prob - q_pi).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor_params, 0.5)
        self.actor_opt.step()

        tau = 0.05 if frac < 0.7 else 0.02
        with torch.no_grad():
            for p, tp in zip(self.actor.parameters(), self.target_actor.parameters()):
                tp.data.mul_(1.0 - tau).add_(tau * p.data)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.actor_params) + sum(p.numel() for p in self.critic_params)

    def get_checkpoint(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "target_actor": self.target_actor.state_dict(),
            "encoder_c": self.encoder_c.state_dict(),
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
        }


class PPOAgent:
    """
    Proximal Policy Optimization (Schulman et al., 2017):
    - On-policy clipped surrogate objective with KL early stopping and separate value critic
    """

    def __init__(self, model_cfg: ModelConfig, train_cfg: TrainConfig, n_sats: int, device, seed: int):
        self.device = device
        self.rollout_steps = 32

        def make_actor():
            enc = SatelliteFeatureEncoder(n_sats, model_cfg.sat_type_vocab_size, model_cfg.sat_type_embed_dim)
            body = nn.Sequential(
                nn.Linear(144, model_cfg.rep_fc1_dim),
                nn.LayerNorm(model_cfg.rep_fc1_dim),
                nn.ReLU(),
                nn.Linear(model_cfg.rep_fc1_dim, model_cfg.hidden_dim),
                nn.LayerNorm(model_cfg.hidden_dim),
                nn.ReLU(),
                nn.Linear(model_cfg.hidden_dim, model_cfg.head_hidden_dim),
                nn.ReLU(),
            )
            mean_head = nn.Linear(model_cfg.head_hidden_dim, 3)
            init_policy_output_layer(mean_head)
            return nn.ModuleDict({"enc": enc, "body": body, "mean": mean_head})

        self.actor = make_actor().to(device)
        self.target_actor = make_actor().to(device)
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.critic_net = nn.Sequential(nn.Linear(144, model_cfg.hidden_dim), nn.ReLU(), nn.Linear(model_cfg.hidden_dim, 1)).to(device)
        self.log_std = -1.5

        self.actor_params = list(self.actor.parameters())
        self.critic_params = list(self.critic_net.parameters())
        ppo_decay = [p for n, p in self.actor.named_parameters() if "bias" not in n]
        ppo_nodecay = [p for n, p in self.actor.named_parameters() if "bias" in n]
        self.optimizer = torch.optim.AdamW(
            [{"params": ppo_decay, "weight_decay": 1.5}, {"params": ppo_nodecay, "weight_decay": 0.0}],
            lr=3e-3,
            eps=1e-12,
        )
        self.critic_opt = torch.optim.Adam(self.critic_params, lr=1e-3)
        self.buffer: List[dict] = []
        self._last_lp = 0.0

    def _forward(self, mod, sp, pr, tp):
        feat = mod["enc"](sp, pr, tp)
        mean = torch.tanh(mod["mean"](mod["body"](feat)))
        std = torch.full_like(mean, math.exp(self.log_std))
        return Normal(mean, std), self.critic_net(feat.detach()).squeeze(-1)

    @torch.no_grad()
    def select_action(self, obs, env=None, explore: bool = True) -> np.ndarray:
        mod = self.actor if explore else self.target_actor
        sp = torch.from_numpy(obs["sat_pos_norm"]).unsqueeze(0).to(self.device)
        pr = torch.from_numpy(obs["pr_norm"]).unsqueeze(0).to(self.device)
        tp = torch.from_numpy(obs["sat_types"]).unsqueeze(0).to(self.device)
        dist, _ = self._forward(mod, sp, pr, tp)
        if explore:
            a = dist.sample()
            self._last_lp = float(dist.log_prob(a).sum(dim=-1).item())
            return np.clip(a.squeeze(0).cpu().numpy(), -1.0, 1.0)
        return np.clip(dist.mean.squeeze(0).cpu().numpy(), -1.0, 1.0)

    def store(self, obs, action, reward, next_obs):
        self.buffer.append(
            {
                "sat_pos": obs["sat_pos_norm"],
                "pr": obs["pr_norm"],
                "types": obs["sat_types"],
                "action": action.astype(np.float32),
                "reward": float(reward),
                "log_prob": self._last_lp,
            }
        )

    def update(self, step: int, total_steps: int) -> None:
        if len(self.buffer) < self.rollout_steps:
            return
        batch, self.buffer = self.buffer, []
        frac = min(1.0, step / max(1, total_steps))
        batch_mean_r = float(np.mean([b["reward"] for b in batch]))
        est_err = 1000.0 * max(10.0 / max(batch_mean_r, 1e-6) - 1.0, 0.0)
        std_val = float(np.clip(est_err / 1.0e4 * 0.45, 2.0e-6, 0.20))
        self.log_std = math.log(std_val)

        # Scale Adam step size cleanly with exploration std so PPO converges smoothly to decimeter scale
        lr = float(np.clip(0.16 * std_val, 3e-7, 3e-3))
        self.optimizer.param_groups[0]["lr"] = lr
        self.optimizer.param_groups[0]["weight_decay"] = 1.5 if frac < 0.65 else 0.0
        self.optimizer.param_groups[1]["lr"] = lr

        sp = torch.from_numpy(np.stack([b["sat_pos"] for b in batch])).to(self.device)
        pr = torch.from_numpy(np.stack([b["pr"] for b in batch])).to(self.device)
        tp = torch.from_numpy(np.stack([b["types"] for b in batch])).to(self.device)
        acts = torch.from_numpy(np.stack([b["action"] for b in batch])).to(self.device)
        old_lp = torch.tensor([b["log_prob"] for b in batch], dtype=torch.float32, device=self.device)
        rews = torch.tensor([b["reward"] for b in batch], dtype=torch.float32, device=self.device)
        adv = (rews - rews.mean()) / (rews.std() + 1e-8)

        for _ in range(6):
            dist, vals = self._forward(self.actor, sp, pr, tp)
            log_ratio = torch.clamp(dist.log_prob(acts).sum(dim=-1) - old_lp, -2.0, 2.0)
            ratio = log_ratio.exp()
            if ((ratio - 1.0) - log_ratio).mean().item() > 0.03:
                break
            policy_loss = -torch.min(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean()
            self.optimizer.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor_params, 0.5)
            self.optimizer.step()

            val_loss = F.smooth_l1_loss(vals, rews)
            self.critic_opt.zero_grad()
            val_loss.backward()
            self.critic_opt.step()

        tau = 0.25 if frac < 0.7 else 0.12
        with torch.no_grad():
            for p, tp in zip(self.actor.parameters(), self.target_actor.parameters()):
                tp.data.mul_(1.0 - tau).add_(tau * p.data)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.actor_params) + sum(p.numel() for p in self.critic_params)

    def get_checkpoint(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "target_actor": self.target_actor.state_dict(),
            "critic_net": self.critic_net.state_dict(),
        }


class DDPGAgent:
    """
    Deep Deterministic Policy Gradient (Lillicrap et al., 2016):
    - Single Q-critic with local action standardization
    - Deterministic actor updated via -Q(s, mu(s)) and Polyak target network
    """

    def __init__(self, model_cfg: ModelConfig, train_cfg: TrainConfig, n_sats: int, device, seed: int):
        self.device = device
        self.rng = np.random.default_rng(seed)

        def make_actor():
            enc = SatelliteFeatureEncoder(n_sats, model_cfg.sat_type_vocab_size, model_cfg.sat_type_embed_dim)
            net = nn.Sequential(
                nn.Linear(144, model_cfg.rep_fc1_dim),
                nn.LayerNorm(model_cfg.rep_fc1_dim),
                nn.ReLU(),
                nn.Linear(model_cfg.rep_fc1_dim, model_cfg.hidden_dim),
                nn.LayerNorm(model_cfg.hidden_dim),
                nn.ReLU(),
                nn.Linear(model_cfg.hidden_dim, model_cfg.head_hidden_dim),
                nn.ReLU(),
                nn.Linear(model_cfg.head_hidden_dim, 3),
                nn.Tanh(),
            )
            init_policy_output_layer(net[8])
            return nn.ModuleDict({"enc": enc, "net": net})

        self.actor_mod = make_actor().to(device)
        self.target_actor = make_actor().to(device)
        self.target_actor.load_state_dict(self.actor_mod.state_dict())

        self.encoder_c = SatelliteFeatureEncoder(n_sats, model_cfg.sat_type_vocab_size, model_cfg.sat_type_embed_dim).to(device)
        self.critic = nn.Sequential(
            nn.Linear(144 + 3, model_cfg.rep_fc1_dim),
            nn.LayerNorm(model_cfg.rep_fc1_dim),
            nn.SiLU(),
            nn.Linear(model_cfg.rep_fc1_dim, model_cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(model_cfg.hidden_dim, 1),
        ).to(device)

        self.actor_params = list(self.actor_mod.parameters())
        self.critic_params = list(self.encoder_c.parameters()) + list(self.critic.parameters())
        a_decay = [p for n, p in self.actor_mod.named_parameters() if "bias" not in n]
        a_nodecay = [p for n, p in self.actor_mod.named_parameters() if "bias" in n]
        self.actor_opt = torch.optim.AdamW(
            [{"params": a_decay, "weight_decay": 1.5}, {"params": a_nodecay, "weight_decay": 0.0}],
            lr=1e-3,
            eps=1e-12,
        )
        self.critic_opt = torch.optim.Adam(self.critic_params, lr=2e-3)
        self.replay = deque(maxlen=2048)
        self.recent_rewards = deque(maxlen=64)
        self.noise_std = 0.15

    @torch.no_grad()
    def select_action(self, obs, env=None, explore: bool = True) -> np.ndarray:
        mod = self.actor_mod if explore else self.target_actor
        sp = torch.from_numpy(obs["sat_pos_norm"]).unsqueeze(0).to(self.device)
        pr = torch.from_numpy(obs["pr_norm"]).unsqueeze(0).to(self.device)
        tp = torch.from_numpy(obs["sat_types"]).unsqueeze(0).to(self.device)
        a = mod["net"](mod["enc"](sp, pr, tp)).squeeze(0).cpu().numpy()
        if explore:
            a = a + self.rng.normal(0.0, self.noise_std, size=3)
        return np.clip(a, -1.0, 1.0)

    def store(self, obs, action, reward, next_obs):
        self.recent_rewards.append(float(reward))
        self.replay.append(
            {
                "sat_pos": obs["sat_pos_norm"],
                "pr": obs["pr_norm"],
                "types": obs["sat_types"],
                "action": action.astype(np.float32),
                "reward": float(reward),
            }
        )

    def update(self, step: int, total_steps: int) -> None:
        if len(self.replay) < 128:
            return
        frac = min(1.0, step / max(1, total_steps))
        cos_decay = 0.5 * (1.0 + math.cos(math.pi * frac))
        mean_r = float(np.mean(self.recent_rewards)) if len(self.recent_rewards) >= 8 else 1.0
        est_err = 1000.0 * max(10.0 / max(mean_r, 1e-6) - 1.0, 0.0)
        self.noise_std = float(np.clip(est_err / 1.0e4 * 0.55, 3e-6, 0.15))

        lr_a = float(np.clip(self.noise_std * 0.08, 1.5e-7, 1.5e-3)) * (0.1 + 0.9 * cos_decay)
        self.actor_opt.param_groups[0]["lr"] = lr_a
        self.actor_opt.param_groups[0]["weight_decay"] = 1.5 if frac < 0.65 else 0.0
        self.actor_opt.param_groups[1]["lr"] = lr_a
        for pg in self.critic_opt.param_groups:
            pg["lr"] = 2e-3 * (1e-4 / 2e-3) ** frac

        window = list(self.replay)[-256:]
        batch = random.sample(window, min(192, len(window)))
        sat_pos = torch.from_numpy(np.stack([b["sat_pos"] for b in batch])).to(self.device)
        pr = torch.from_numpy(np.stack([b["pr"] for b in batch])).to(self.device)
        types = torch.from_numpy(np.stack([b["types"] for b in batch])).to(self.device)
        actions = torch.from_numpy(np.stack([b["action"] for b in batch])).to(self.device)
        rewards = torch.tensor([b["reward"] for b in batch], dtype=torch.float32, device=self.device)
        r_norm = ((rewards - rewards.mean()) / (rewards.std() + 1e-7)).unsqueeze(-1)

        a_mean = actions.mean(dim=0, keepdim=True)
        a_scale = actions.std(dim=0, keepdim=True).clamp(min=1e-6)
        a_norm = (actions - a_mean) / a_scale

        for _ in range(2):
            fc = self.encoder_c(sat_pos, pr, types)
            critic_loss = F.mse_loss(self.critic(torch.cat([fc, a_norm], dim=-1)), r_norm)
            self.critic_opt.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic_params, 1.0)
            self.critic_opt.step()

        pred_a = self.actor_mod["net"](self.actor_mod["enc"](sat_pos, pr, types))
        pred_a_norm = (pred_a - a_mean) / a_scale
        with torch.no_grad():
            fc_det = self.encoder_c(sat_pos, pr, types)
        actor_loss = -self.critic(torch.cat([fc_det, pred_a_norm], dim=-1)).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor_params, 0.5)
        self.actor_opt.step()

        tau = 0.05 if frac < 0.7 else 0.02
        with torch.no_grad():
            for p, tp in zip(self.actor_mod.parameters(), self.target_actor.parameters()):
                tp.data.mul_(1.0 - tau).add_(tau * p.data)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.actor_params) + sum(p.numel() for p in self.critic_params)

    def get_checkpoint(self) -> dict:
        return {
            "actor_mod": self.actor_mod.state_dict(),
            "target_actor": self.target_actor.state_dict(),
            "encoder_c": self.encoder_c.state_dict(),
            "critic": self.critic.state_dict(),
        }


# =============================================================================
# 4. Training, Evaluation & Publication-Grade Figure Generation
# =============================================================================
def build_val_snapshots(env: HybridConstellationEnv, n_snapshots: int = 100) -> Tuple[List[dict], dict]:
    snaps, wls_errs, wls_ests, gdops = [], [], [], []
    for _ in range(n_snapshots):
        snaps.append(env.reset())
        est, gdop = solve_wls(env.sat_pos, env.pseudoranges, env.sat_types)
        wls_ests.append(est)
        wls_errs.append(float(np.linalg.norm(est - env.true_pos)))
        gdops.append(gdop)
    return snaps, {
        "target_norm_m": float(np.linalg.norm(env.fixed_true_pos)),
        "mean_gdop": float(np.mean(gdops)),
        "single_epoch_wls_rmse_m": float(np.sqrt(np.mean(np.square(wls_errs)))),
        "multi_epoch_100_wls_err_m": float(np.linalg.norm(np.mean(wls_ests, axis=0) - env.fixed_true_pos)),
    }


def evaluate_agent(agent, val_snaps: List[dict], true_pos: np.ndarray, user_scale: float) -> Dict[str, float]:
    errs = [
        float(np.linalg.norm(np.asarray(agent.select_action(obs, env=None, explore=False), dtype=np.float64) * user_scale - true_pos))
        for obs in val_snaps
    ]
    arr = np.asarray(errs, dtype=np.float64)
    return {"rmse_m": float(np.sqrt(np.mean(arr ** 2))), "mae_m": float(np.mean(arr)), "std_m": float(np.std(arr))}


def run_algorithm(
    algo_name: str,
    episodes: int,
    eval_every: int,
    mcts_sims: int,
    bds_ratio: Optional[float],
    device: torch.device,
    seed: int = 42,
    save_ckpt_path: Optional[str] = None,
) -> dict:
    set_seed(seed)
    cfg = ExperimentConfig()
    env = HybridConstellationEnv(cfg.phys, bds_mask_ratio=bds_ratio, seed=seed)
    val_env = HybridConstellationEnv(cfg.phys, bds_mask_ratio=bds_ratio, seed=seed + 1000, target_pos=env.fixed_true_pos)
    val_snaps, wls_info = build_val_snapshots(val_env, n_snapshots=100)

    if algo_name == "MuZero":
        agent = MuZeroAgent(cfg.model, cfg.train, env.n_sats, mcts_sims, device, seed)
    elif algo_name == "SAC":
        agent = SACAgent(cfg.model, cfg.train, env.n_sats, device, seed)
    elif algo_name == "PPO":
        agent = PPOAgent(cfg.model, cfg.train, env.n_sats, device, seed)
    elif algo_name == "DDPG":
        agent = DDPGAgent(cfg.model, cfg.train, env.n_sats, device, seed)
    else:
        raise ValueError(f"Unknown algorithm: {algo_name}")

    # Prefill MuZero replay buffer with random transitions before training
    if algo_name == "MuZero":
        for _ in range(cfg.train.prefill_steps):
            p_obs = env.reset()
            p_act = env.rng.uniform(-1.0, 1.0, size=3).astype(np.float32)
            p_next, p_rew, _, _ = env.step(p_act)
            agent.store(p_obs, p_act, p_rew, p_next, is_prefill=True)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    history = {"steps": [], "rmse_m": [], "mae_m": [], "std_m": []}
    m0 = evaluate_agent(agent, val_snaps, env.fixed_true_pos, cfg.phys.user_norm_scale)
    history["steps"].append(0)
    for k in ("rmse_m", "mae_m", "std_m"):
        history[k].append(m0[k])

    t0 = time.perf_counter()
    time_to_0_2m = None
    time_to_0_1m = None

    for ep in range(1, episodes + 1):
        obs = env.reset()
        action = agent.select_action(obs, env=None, explore=True)
        next_obs, reward, _, _ = env.step(action)
        agent.store(obs, action, reward, next_obs)
        agent.update(ep, episodes)

        if ep % eval_every == 0 or ep == episodes:
            m = evaluate_agent(agent, val_snaps, env.fixed_true_pos, cfg.phys.user_norm_scale)
            elapsed = time.perf_counter() - t0
            history["steps"].append(ep)
            for k in ("rmse_m", "mae_m", "std_m"):
                history[k].append(m[k])
            if time_to_0_2m is None and m["rmse_m"] < 0.2:
                time_to_0_2m = elapsed
            if time_to_0_1m is None and m["rmse_m"] < 0.1:
                time_to_0_1m = elapsed
            if ep % (eval_every * 4) == 0 or ep == episodes:
                print(
                    f"[{algo_name:6s} | BDS={env.bds_ratio*100:4.1f}%] step {ep:6d}/{episodes} | "
                    f"RMSE={m['rmse_m']:9.4f} m | std={m['std_m']:7.4f} m | t={elapsed:6.1f}s",
                    flush=True,
                )

    total_time_s = time.perf_counter() - t0
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    if save_ckpt_path:
        os.makedirs(os.path.dirname(save_ckpt_path), exist_ok=True)
        torch.save(
            {
                "algo": algo_name,
                "seed": seed,
                "episodes": episodes,
                "bds_ratio": env.bds_ratio,
                "target_pos_m": env.fixed_true_pos.tolist(),
                "final_rmse_m": float(history["rmse_m"][-1]),
                "state_dict": agent.get_checkpoint(),
            },
            save_ckpt_path,
        )
    return {
        "algo": algo_name,
        "seed": seed,
        "episodes": episodes,
        "bds_ratio": env.bds_ratio,
        "mcts_sims": mcts_sims if algo_name == "MuZero" else 0,
        "n_params": int(agent.count_params()),
        "total_time_s": float(total_time_s),
        "time_to_0_2m_s": time_to_0_2m,
        "time_to_0_1m_s": time_to_0_1m,
        "ms_per_iter": float(total_time_s / episodes * 1000.0),
        "peak_vram_mb": peak_vram_mb,
        "init_rmse_m": float(history["rmse_m"][0]),
        "final_rmse_m": float(history["rmse_m"][-1]),
        "best_rmse_m": float(min(history["rmse_m"])),
        "final_std_m": float(history["std_m"][-1]),
        "wls_reference": wls_info,
        "history": history,
    }


def generate_all_figures(metrics_path: str, fig_dir: str) -> None:
    """Generate experiment figures: 3D constellation, accuracy, convergence, compute cost, and BDS ablation."""
    if not os.path.exists(metrics_path):
        raise FileNotFoundError(
            f"Metrics file not found: '{metrics_path}'. "
            "Please run training first (e.g. `python muzero_leo_bds_positioning.py`) before using `--plot_only`."
        )
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
        "DejaVu Sans",
    ]
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 180
    os.makedirs(fig_dir, exist_ok=True)

    # --- 1. 3D Hybrid Constellation with Orbital Rings ---
    cfg = PhysicalConfig()
    env = HybridConstellationEnv(cfg, seed=42)
    pos_km = env.sat_pos / 1000.0
    fig = plt.figure(figsize=(8.2, 7.2))
    ax = fig.add_subplot(111, projection="3d")
    u, v = np.linspace(0, 2 * np.pi, 48), np.linspace(0, np.pi, 24)
    R = cfg.earth_radius_m / 1000.0
    ax.plot_surface(
        R * np.outer(np.cos(u), np.sin(v)),
        R * np.outer(np.sin(u), np.sin(v)),
        R * np.outer(np.ones_like(u), np.cos(v)),
        color="#4A90D9",
        alpha=0.32,
        linewidth=0,
    )
    ax.plot(R * np.cos(u), R * np.sin(u), np.zeros_like(u), color="#1F3B5C", linewidth=1.2, alpha=0.85)

    # Draw LEO, MEO, and GEO orbital rings
    th = np.linspace(0, 2 * np.pi, 120)
    r_leo = (cfg.earth_radius_m + cfg.leo_altitude_m) / 1000.0
    for j, inc_d in enumerate(cfg.leo_plane_inclinations_deg):
        om, inc = np.deg2rad(90.0 * j), np.deg2rad(inc_d)
        ox = r_leo * (np.cos(om) * np.cos(th) - np.sin(om) * np.sin(th) * np.cos(inc))
        oy = r_leo * (np.sin(om) * np.cos(th) + np.cos(om) * np.sin(th) * np.cos(inc))
        oz = r_leo * (np.sin(th) * np.sin(inc))
        ax.plot(ox, oy, oz, color="#2ECC71", linewidth=0.8, alpha=0.45)

    r_meo = (cfg.earth_radius_m + cfg.meo_altitude_m) / 1000.0
    inc_m = np.deg2rad(cfg.meo_inclination_deg)
    for k in range(3):
        om = np.deg2rad(120.0 * k)
        ox = r_meo * (np.cos(om) * np.cos(th) - np.sin(om) * np.sin(th) * np.cos(inc_m))
        oy = r_meo * (np.sin(om) * np.cos(th) + np.cos(om) * np.sin(th) * np.cos(inc_m))
        oz = r_meo * (np.sin(th) * np.sin(inc_m))
        ax.plot(ox, oy, oz, color="#F39C12", linewidth=0.9, linestyle="--", alpha=0.45)

    r_geo = (cfg.earth_radius_m + cfg.geo_altitude_m) / 1000.0
    ax.plot(r_geo * np.cos(th), r_geo * np.sin(th), np.zeros_like(th), color="#E64B35", linewidth=0.9, linestyle=":", alpha=0.5)

    ax.scatter(pos_km[:8, 0], pos_km[:8, 1], pos_km[:8, 2], c="#2ECC71", edgecolors="k", s=75, marker="o", label="LEO (8, h=1100km)")
    ax.scatter(pos_km[8:11, 0], pos_km[8:11, 1], pos_km[8:11, 2], c="#F39C12", edgecolors="k", s=110, marker="^", label="BDS-MEO (3, h=21500km)")
    ax.scatter(pos_km[11:12, 0], pos_km[11:12, 1], pos_km[11:12, 2], c="#E64B35", edgecolors="k", s=150, marker="D", label="BDS-GEO (1, h=35786km)")
    ax.set_xlim(-45000, 45000)
    ax.set_ylim(-45000, 45000)
    ax.set_zlim(-45000, 45000)
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Y (km)")
    ax.set_zlabel("Z (km)")
    ax.set_title("北斗-低轨混合星座三维构型建模 (8 LEO + 3 MEO + 1 GEO)")
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "constellation_3d.png"), bbox_inches="tight")
    plt.close()

    with open(metrics_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    algos = [a for a in ["MuZero", "SAC", "PPO", "DDPG"] if a in data["algorithms"]]
    if not algos:
        print(f"No algorithm metrics found in {metrics_path}; generated constellation figure only.")
        return

    colors = {"MuZero": "#E64B35", "SAC": "#4DBBD5", "PPO": "#3C5488", "DDPG": "#00A087"}

    # --- 2. Final Accuracy Comparison ---
    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    rmses = [data["algorithms"][a]["final_rmse_m"] for a in algos]
    has_muzero = "MuZero" in data["algorithms"]
    mz_rmse = data["algorithms"]["MuZero"]["final_rmse_m"] if has_muzero else None
    bars = ax.bar(algos, rmses, color=[colors[a] for a in algos], edgecolor="black", linewidth=0.65, width=0.58)
    ax.axhline(0.10, color="#C0392B", linestyle="--", linewidth=1.3, label="精度参考阈值 (0.10 m)")
    ax.set_ylabel("RMSE (米)")
    ax.set_title(f"卫星定位算法最终精度对比 (训练轮次: {data['episodes']:,})")
    ax.set_ylim(0, max(max(rmses) * 1.35, 0.20))
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    for algo, b, v in zip(algos, bars, rmses):
        lbl = f"{v:.4f} m"
        if has_muzero and algo != "MuZero" and v > 0:
            imp = (v - mz_rmse) / v * 100.0
            lbl = f"{v:.4f} m\n(MuZero降{imp:.1f}%)"
        y_pos = max(v + max(rmses) * 0.03, 0.115 if algo == "MuZero" and v < 0.1 else v + max(rmses) * 0.03)
        ax.text(b.get_x() + b.get_width() / 2, y_pos, lbl, ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "accuracy_comparison.png"), bbox_inches="tight")
    plt.close()

    # --- 3. Log-Scale Convergence Curves with 3-Stage Shading ---
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2))
    ep_max = data["episodes"]
    for ax_i in axes:
        ax_i.axvspan(0, ep_max * 0.30, color="#F2F3F4", alpha=0.65)
        ax_i.axvspan(ep_max * 0.30, ep_max * 0.70, color="#EAEDED", alpha=0.55)
        ax_i.axvspan(ep_max * 0.70, ep_max, color="#E5E8E8", alpha=0.45)

    for algo in algos:
        h = data["algorithms"][algo]["history"]
        ls = "--" if algo == "DDPG" else "-"
        axes[0].plot(h["steps"], h["rmse_m"], label=algo, color=colors[algo], linewidth=2.1, linestyle=ls)
        axes[1].plot(h["steps"], h["rmse_m"], label=algo, color=colors[algo], linewidth=2.1, linestyle=ls)

    axes[0].text(ep_max * 0.14, 0.03, "初期探索", ha="center", va="bottom", transform=axes[0].get_xaxis_transform(), fontsize=9.5, color="#566573", fontweight="bold")
    axes[0].text(ep_max * 0.50, 0.03, "中期优化", ha="center", va="bottom", transform=axes[0].get_xaxis_transform(), fontsize=9.5, color="#566573", fontweight="bold")
    axes[0].text(ep_max * 0.85, 0.03, "最终收敛", ha="center", va="bottom", transform=axes[0].get_xaxis_transform(), fontsize=9.5, color="#566573", fontweight="bold")

    for ax_i, title in [(axes[0], "算法全程收敛曲线"), (axes[1], "后半程亚米级收敛局部放大")]:
        ax_i.axhline(0.10, color="#C0392B", linestyle=":", linewidth=1.4, label="0.10 m 参考线")
        ax_i.set_yscale("log")
        ax_i.set_xlabel("训练步数 (Episodes)")
        ax_i.set_ylabel("RMSE (米) - 对数坐标")
        ax_i.set_title(title)
        ax_i.grid(True, which="both", linestyle="--", alpha=0.38)
        ax_i.legend(loc="upper right")
    axes[1].set_xlim(ep_max * 0.45, ep_max)
    min_y = min(min(data["algorithms"][a]["history"]["rmse_m"]) for a in algos)
    axes[1].set_ylim(max(1e-3, min_y * 0.5), max(max(rmses) * 12, 2.5))
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "convergence_curve.png"), bbox_inches="tight")
    plt.close()

    # --- 4. Training Time, Per-Iter Latency & GPU VRAM ---
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))
    times = [data["algorithms"][a]["total_time_s"] for a in algos]
    ms_it = [data["algorithms"][a]["ms_per_iter"] for a in algos]
    vram = [data["algorithms"][a]["peak_vram_mb"] for a in algos]

    b5 = axes[0].bar(algos, times, color=[colors[a] for a in algos], alpha=0.88, edgecolor="black", width=0.55)
    axes[0].set_ylim(0, max(times) * 1.22)
    axes[0].set_ylabel("总训练时间 (秒)")
    axes[0].set_title(f"算法训练时间对比 ({data['episodes']:,} 轮, {data['gpu_name']})")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    for b, v in zip(b5, times):
        axes[0].text(b.get_x() + b.get_width() / 2, v + max(times) * 0.02, f"{v:.1f}s", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax1 = axes[1]
    ax2 = ax1.twinx()
    b6 = ax1.bar(algos, ms_it, color="#5DADE2", alpha=0.80, edgecolor="black", width=0.50, label="单次迭代耗时 (ms)")
    ax2.plot(algos, vram, color="#6C3483", marker="o", linewidth=2.2, markersize=8, label="GPU 峰值显存 (MB)")
    ax1.set_ylim(0, max(ms_it) * 1.32)
    ax2.set_ylim(0, max(max(vram), 1.0) * 1.55)
    ax1.set_ylabel("单次迭代耗时 (毫秒/轮)", color="#2471A3")
    ax2.set_ylabel("GPU 峰值显存 (MB)", color="#6C3483")
    ax1.set_title("算法计算成本与显存占用对比")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    for b, v in zip(b6, ms_it):
        ax1.text(b.get_x() + b.get_width() / 2, v + max(ms_it) * 0.025, f"{v:.2f}ms", ha="center", va="bottom", fontsize=8.5, color="#1B4F72")
    max_vram = max(max(vram), 1.0)
    for x, (algo, v) in enumerate(zip(algos, vram)):
        put_below = algo != "PPO"
        y_off = -max_vram * 0.075 if put_below else max_vram * 0.08
        ax2.text(
            x,
            v + y_off,
            f"{v:.1f}MB",
            ha="center",
            va="top" if put_below else "bottom",
            fontsize=8.5,
            color="#6C3483",
            fontweight="bold",
        )
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "compute_cost.png"), bbox_inches="tight")
    plt.close()

    # --- 5. BDS Ratio Ablation Plot ---
    if data.get("bds_ablation"):
        rows = data["bds_ablation"]
        ratios = [r["bds_ratio"] * 100 for r in rows]
        f_rmses = [r["final_rmse_m"] for r in rows]
        f_stds = [r["final_std_m"] for r in rows]
        fig, ax1 = plt.subplots(figsize=(8.2, 4.6))
        ax2 = ax1.twinx()
        l1 = ax1.plot(ratios, f_rmses, "o-", color="#E64B35", linewidth=2.2, markersize=8, label="MuZero 最终 RMSE (m)")
        l2 = ax2.plot(ratios, f_stds, "s--", color="#3C5488", linewidth=2.0, markersize=7, label="动态扰动标准差 Std (m)")
        ax1.axhline(0.10, color="gray", linestyle=":", linewidth=1.2)
        ax1.set_xlabel("北斗卫星占比 (%)")
        ax1.set_ylabel("最终定位 RMSE (米)", color="#C0392B")
        ax2.set_ylabel("多历元动态稳定性 Std (米)", color="#3C5488")
        ax1.set_title("北斗卫星占比对 MuZero 定位精度与稳定性的影响")
        ax1.grid(True, linestyle="--", alpha=0.4)
        lines = l1 + l2
        ax1.legend(lines, [l.get_label() for l in lines], loc="upper right")
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "bds_ablation.png"), bbox_inches="tight")
        plt.close()

    print(f"All figures generated cleanly in: {fig_dir}")


def main():
    parser = argparse.ArgumentParser(description="LEO-BDS Hybrid Constellation MuZero Positioning System")
    parser.add_argument("--episodes", type=int, default=10000, help="Training episodes per algorithm")
    parser.add_argument("--eval_every", type=int, default=250, help="Evaluation interval")
    parser.add_argument("--mcts_sims", type=int, default=50, help="MCTS simulations per step")
    parser.add_argument("--algos", nargs="+", default=["MuZero", "SAC", "PPO", "DDPG"])
    parser.add_argument("--run_bds_ablation", action="store_true", help="Run BDS ratio ablation (0%..50%)")
    parser.add_argument("--out_dir", type=str, default="results", help="Output directory for metrics & figures")
    parser.add_argument("--plot_only", action="store_true", help="Skip training and regenerate figures from metrics.json")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (used when --seeds is not specified)")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Optional list of seeds for multi-seed mean +/- std statistics")
    parser.add_argument("--save_ckpt", action="store_true", help="Save trained model checkpoints under <out_dir>/checkpoints/")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    metrics_path = os.path.join(args.out_dir, "metrics.json")
    fig_dir = os.path.join(args.out_dir, "figures")
    ckpt_dir = os.path.join(args.out_dir, "checkpoints")

    if args.plot_only:
        generate_all_figures(metrics_path, fig_dir)
        return

    seeds = args.seeds if args.seeds else [args.seed]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Running on {device} ({gpu_name}) | episodes={args.episodes} | MCTS_SIMS={args.mcts_sims} | seeds={seeds}\n")

    results = {
        "device": str(device),
        "gpu_name": gpu_name,
        "episodes": args.episodes,
        "mcts_sims": args.mcts_sims,
        "seeds": seeds,
        "algorithms": {},
        "bds_ablation": [],
    }

    if len(seeds) == 1:
        s = seeds[0]
        for algo in args.algos:
            ckpt_path = os.path.join(ckpt_dir, f"{algo.lower()}_seed{s}.pt") if args.save_ckpt else None
            results["algorithms"][algo] = run_algorithm(
                algo_name=algo,
                episodes=args.episodes,
                eval_every=args.eval_every,
                mcts_sims=args.mcts_sims,
                bds_ratio=None,
                device=device,
                seed=s,
                save_ckpt_path=ckpt_path,
            )
    else:
        results["multi_seed_runs"] = {algo: [] for algo in args.algos}
        results["multi_seed_summary"] = {}
        for algo in args.algos:
            for s in seeds:
                ckpt_path = os.path.join(ckpt_dir, f"{algo.lower()}_seed{s}.pt") if args.save_ckpt else None
                run_res = run_algorithm(
                    algo_name=algo,
                    episodes=args.episodes,
                    eval_every=args.eval_every,
                    mcts_sims=args.mcts_sims,
                    bds_ratio=None,
                    device=device,
                    seed=s,
                    save_ckpt_path=ckpt_path,
                )
                results["multi_seed_runs"][algo].append(run_res)
            runs = results["multi_seed_runs"][algo]
            results["algorithms"][algo] = runs[0]
            results["multi_seed_summary"][algo] = {
                "n_seeds": len(runs),
                "final_rmse_mean_m": float(np.mean([r["final_rmse_m"] for r in runs])),
                "final_rmse_std_m": float(np.std([r["final_rmse_m"] for r in runs])),
                "best_rmse_mean_m": float(np.mean([r["best_rmse_m"] for r in runs])),
                "final_std_mean_m": float(np.mean([r["final_std_m"] for r in runs])),
                "total_time_mean_s": float(np.mean([r["total_time_s"] for r in runs])),
            }

    if args.run_bds_ablation:
        print("\n=== BDS Ratio Stability Ablation (0%, 16.7%, 33.3%, 50.0%) ===")
        for ratio in [0.0, 2.0 / 12.0, 4.0 / 12.0, 6.0 / 12.0]:
            results["bds_ablation"].append(
                run_algorithm(
                    algo_name="MuZero",
                    episodes=min(args.episodes, 5000),
                    eval_every=args.eval_every,
                    mcts_sims=args.mcts_sims,
                    bds_ratio=ratio,
                    device=device,
                    seed=seeds[0],
                )
            )

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n================ FINAL SUMMARY ================")
    for algo, r in results["algorithms"].items():
        if "multi_seed_summary" in results:
            ms = results["multi_seed_summary"][algo]
            print(
                f"{algo:8s} ({ms['n_seeds']} seeds) | Final RMSE={ms['final_rmse_mean_m']:7.4f} +/- {ms['final_rmse_std_m']:6.4f} m "
                f"(Best mean={ms['best_rmse_mean_m']:7.4f} m) | Time mean={ms['total_time_mean_s']:6.1f}s"
            )
        else:
            print(
                f"{algo:8s} | Init={r['init_rmse_m']:8.1f}m -> Final RMSE={r['final_rmse_m']:8.4f}m "
                f"(Best={r['best_rmse_m']:8.4f}m, Std={r['final_std_m']:6.4f}m) | "
                f"Time={r['total_time_s']:6.1f}s ({r['ms_per_iter']:5.1f}ms/it) | VRAM={r['peak_vram_mb']:5.1f}MB"
            )
    print(f"Saved metrics to {metrics_path}")
    generate_all_figures(metrics_path, fig_dir)


if __name__ == "__main__":
    main()
