"""
equivariant_flow.py:
Genuinely SO(3)-equivariant (and O(3)-equivariant) 21-atom Vector-Scalar
Conditional Flow Matching (PaiNN-Flow) model p_theta(X_loc | E_loc) for
7-water local clusters (central rigid SPC/E H2O + 6 neighbor rigid SPC/E H2O).

Key architectural guarantees:
- Zero frame canonicalization: operates directly in arbitrary 3D Cartesian orientation.
- Exact SO(3) equivariance: f_theta(R Z, E; R U_0) = R f_theta(Z, E; U_0) to ~1e-6 (fp32).
- Exact SO(3)-invariant 6x6 (6! = 720) Optimal Transport permutation matching +
  intra-water (H1, H2) matching during training for straight, non-crossing flow paths.
- Exact SO(3)-equivariant rigid SPC/E projection at inference so 100% of generated
  water molecules have exact r_OH = 1.0000 A and angle_HOH = 109.47 deg.
"""

import itertools
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from cluster_physics import SPCE_COS_HALF, SPCE_SIN_HALF


def _build_all_perms_6() -> torch.Tensor:
    """All 6! = 720 permutations of {0, 1, 2, 3, 4, 5} for vectorized exact OT matching."""
    return torch.tensor(list(itertools.permutations(range(6))), dtype=torch.long)


def _build_graph_metadata():
    """
    Static 21-atom graph topology metadata:
      Nodes 0, 1, 2: central O_0 (role 0), central H_probe (role 1), central H_partner (role 2)
      Nodes 3+3m, 4+3m, 5+3m (m=0..5): neighbor O_m (role 3), H_{m,1} (role 4), H_{m,2} (role 4)
    """
    roles = [0, 1, 2]
    mol_ids = [0, 0, 0]
    for m in range(1, 7):
        roles.extend([3, 4, 4])
        mol_ids.extend([m, m, m])
    roles_t = torch.tensor(roles, dtype=torch.long)      # (21,)
    mol_t = torch.tensor(mol_ids, dtype=torch.long)      # (21,)

    # Pairwise edge attributes (21, 21)
    same_mol = (mol_t[:, None] == mol_t[None, :]).float()
    is_probe_edge = ((roles_t[:, None] == 1) | (roles_t[None, :] == 1)).float()
    is_central_edge = ((mol_t[:, None] == 0) | (mol_t[None, :] == 0)).float()
    # Role pair index in 0..24
    pair_role = roles_t[:, None] * 5 + roles_t[None, :]  # (21, 21)
    # Off-diagonal mask (exclude self-edges j == i)
    off_diag = 1.0 - torch.eye(21, dtype=torch.float32)
    return roles_t, same_mol, is_probe_edge, is_central_edge, pair_role, off_diag


def project_rigid_spce_torch(u1: torch.Tensor, u2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact SO(3)-equivariant rigid SPC/E projection in PyTorch.
    u1, u2: (..., 3) -> exact unit vectors with angle 109.47 deg.
    """
    u1_n = u1 / torch.clamp(torch.linalg.norm(u1, dim=-1, keepdim=True), min=1e-8)
    u2_n = u2 / torch.clamp(torch.linalg.norm(u2, dim=-1, keepdim=True), min=1e-8)

    bis = u1_n + u2_n
    bis = bis / torch.clamp(torch.linalg.norm(bis, dim=-1, keepdim=True), min=1e-8)

    perp = u1_n - u2_n
    perp = perp - torch.sum(perp * bis, dim=-1, keepdim=True) * bis
    perp = perp / torch.clamp(torch.linalg.norm(perp, dim=-1, keepdim=True), min=1e-8)

    u1_r = SPCE_COS_HALF * bis + SPCE_SIN_HALF * perp
    u2_r = SPCE_COS_HALF * bis - SPCE_SIN_HALF * perp
    u1_r = u1_r / torch.clamp(torch.linalg.norm(u1_r, dim=-1, keepdim=True), min=1e-8)
    u2_r = u2_r / torch.clamp(torch.linalg.norm(u2_r, dim=-1, keepdim=True), min=1e-8)
    return u1_r, u2_r


def assemble_21_coords(
    u_probe: torch.Tensor,
    u_partner: torch.Tensor,
    O_nbr: torch.Tensor,
    u1_nbr: torch.Tensor,
    u2_nbr: torch.Tensor,
) -> torch.Tensor:
    """
    Build all 21 atomic coordinates (B, 21, 3) from central unit vectors and
    neighbor (O, u1, u2).
    """
    B = O_nbr.shape[0]
    O0 = torch.zeros((B, 1, 3), device=O_nbr.device, dtype=O_nbr.dtype)
    H0_p = u_probe[:, None, :]
    H0_q = u_partner[:, None, :]
    H1 = O_nbr + u1_nbr  # (B, 6, 3)
    H2 = O_nbr + u2_nbr  # (B, 6, 3)
    # Interleave per neighbor molecule: [O_m, H_{m,1}, H_{m,2}] -> (B, 6, 3, 3) -> (B, 18, 3)
    nbr_atoms = torch.stack([O_nbr, H1, H2], dim=2).reshape(B, 18, 3)
    return torch.cat([O0, H0_p, H0_q, nbr_atoms], dim=1)


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int, max_freq: float = 100.0):
        super().__init__()
        half = dim // 2
        freqs = torch.exp(torch.linspace(0.0, math.log(max_freq), half))
        self.register_buffer("freqs", freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,)
        ang = x[:, None] * self.freqs[None, :] * math.pi
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class GaussianRBF(nn.Module):
    def __init__(self, n_rbf: int = 32, r_min: float = 0.0, r_max: float = 9.0):
        super().__init__()
        centers = torch.linspace(r_min, r_max, n_rbf)
        width = (r_max - r_min) / max(n_rbf - 1, 1)
        self.register_buffer("centers", centers)
        self.gamma = 1.0 / (2.0 * (width ** 2))

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        # d: (...,) -> (..., n_rbf)
        return torch.exp(-self.gamma * ((d[..., None] - self.centers) ** 2))


class PaiNNBlock(nn.Module):
    """
    Exact O(3)/SO(3)-equivariant PaiNN message-passing + scalar-vector update block
    on the complete 21-atom cluster graph with AdaLN/FiLM conditioning on (t, E_loc).
    """

    def __init__(self, d_s: int, d_v: int, d_edge: int, d_cond: int):
        super().__init__()
        self.d_s = d_s
        self.d_v = d_v

        self.norm_s1 = nn.LayerNorm(d_s)
        self.cond_film1 = nn.Linear(d_cond, 2 * d_s)

        # Factorized edge message MLP: mathematically identical to Linear([s_i, s_j, edge_feat])
        # but avoids materializing large (B, N, N, 2*d_s + d_edge) tensors!
        self.msg_lin_i = nn.Linear(d_s, d_s)
        self.msg_lin_j = nn.Linear(d_s, d_s, bias=False)
        self.msg_lin_e = nn.Linear(d_edge, d_s, bias=False)
        self.msg_out = nn.Linear(d_s, d_s + 2 * d_v + 1)  # last dim = edge attention logit

        # PaiNN vector mixing (strictly bias=False for exact SO(3) equivariance!)
        self.vec_U = nn.Linear(d_v, d_v, bias=False)
        self.vec_W = nn.Linear(d_v, d_v, bias=False)
        self.dot_proj = nn.Linear(d_v, d_s)

        self.norm_s2 = nn.LayerNorm(d_s)
        self.cond_film2 = nn.Linear(d_cond, 2 * d_s)
        self.upd_net = nn.Sequential(
            nn.Linear(d_s + d_v, d_s),
            nn.SiLU(),
            nn.Linear(d_s, 2 * d_s + d_v),
        )

    def forward(
        self,
        s: torch.Tensor,          # (B, 21, d_s)
        V: torch.Tensor,          # (B, 21, d_v, 3)
        edge_feat: torch.Tensor,  # (B, 21, 21, d_edge)
        d_hat: torch.Tensor,      # (B, 21, 21, 3) unit vectors r_j - r_i
        off_diag: torch.Tensor,   # (21, 21)
        cond: torch.Tensor,       # (B, d_cond)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = s.shape

        # 1. Conditioned scalar modulation
        g1, b1 = self.cond_film1(cond).chunk(2, dim=-1)  # (B, d_s)
        s_mod = self.norm_s1(s) * (1.0 + g1[:, None, :]) + b1[:, None, :]

        # 2. Factorized pairwise message passing across complete 21x21 graph
        h_pair = F.silu(
            self.msg_lin_i(s_mod)[:, :, None, :]
            + self.msg_lin_j(s_mod)[:, None, :, :]
            + self.msg_lin_e(edge_feat)
        )
        msg = self.msg_out(h_pair)  # (B, N, N, d_s + 2*d_v + 1)
        m_s, m_vv, m_vr, a_logit = torch.split(msg, [self.d_s, self.d_v, self.d_v, 1], dim=-1)

        # Smooth edge gate with zero self-loops
        gate = (2.0 * torch.sigmoid(a_logit)) * off_diag[None, :, :, None]
        scale = 1.0 / math.sqrt(N - 1)

        ds = torch.sum(gate * m_s, dim=2) * scale  # (B, N, d_s)

        # Zero-5D-allocation equivariant vector message via einsum
        w_vv = (gate * m_vv) * scale  # (B, N, N, d_v)
        w_vr = (gate * m_vr) * scale  # (B, N, N, d_v)
        dV_from_V = torch.einsum("bijc,bjcd->bicd", w_vv, V)
        dV_from_r = torch.einsum("bijc,bijd->bicd", w_vr, d_hat)

        s = s + ds
        V = V + dV_from_V + dV_from_r

        # 3. PaiNN scalar-vector node update
        # Apply linear mixing along d_v axis by transposing (..., d_v, 3) -> (..., 3, d_v)
        V_t = V.transpose(-1, -2)  # (B, N, 3, d_v)
        UV = self.vec_U(V_t).transpose(-1, -2)  # (B, N, d_v, 3)
        WV = self.vec_W(V_t).transpose(-1, -2)  # (B, N, d_v, 3)

        norm_WV = torch.sqrt(torch.sum(WV * WV, dim=-1) + 1e-8)  # (B, N, d_v)
        dot_UW = torch.sum(UV * WV, dim=-1)                      # (B, N, d_v)

        g2, b2 = self.cond_film2(cond).chunk(2, dim=-1)
        s_u = self.norm_s2(s) * (1.0 + g2[:, None, :]) + b2[:, None, :]
        upd = self.upd_net(torch.cat([s_u, norm_WV], dim=-1))
        a_ss, a_sv, a_vv = torch.split(upd, [self.d_s, self.d_s, self.d_v], dim=-1)

        s = s + a_ss + a_sv * self.dot_proj(dot_UW)
        V = V + a_vv[..., None] * UV
        return s, V


class EquivariantClusterFlow(nn.Module):
    """
    SO(3)-equivariant Conditional Flow Matching velocity model for 7-water clusters.
    Predicts velocities (v_O, v_u1, v_u2) for the 6 neighbor waters given:
      - Current neighbor state (O_nbr, u1_nbr, u2_nbr) at flow time t in [0, 1]
      - Fixed central water orientation (u_probe, u_partner)
      - Standardized scalar condition E_std (with optional unconditional mask for CFG)
    """

    def __init__(
        self,
        d_s: int = 128,
        d_v: int = 48,
        n_layers: int = 6,
        n_rbf: int = 32,
        sigma_O: float = 2.0,
        sigma_u: float = 0.6,
    ):
        super().__init__()
        self.d_s = d_s
        self.d_v = d_v
        self.sigma_O = sigma_O
        self.sigma_u = sigma_u

        roles, same_mol, is_probe, is_central, pair_role, off_diag = _build_graph_metadata()
        self.register_buffer("roles", roles)
        self.register_buffer("same_mol", same_mol)
        self.register_buffer("is_probe", is_probe)
        self.register_buffer("is_central", is_central)
        self.register_buffer("pair_role", pair_role)
        self.register_buffer("off_diag", off_diag)
        self.register_buffer("perms6", _build_all_perms_6())

        self.role_emb = nn.Embedding(5, d_s)
        self.pair_role_emb = nn.Embedding(25, 16)
        self.rbf_edge = GaussianRBF(n_rbf=n_rbf, r_min=0.0, r_max=9.0)
        self.rbf_rad = GaussianRBF(n_rbf=16, r_min=0.0, r_max=7.0)
        self.rad_proj = nn.Linear(16, d_s)

        # Condition embedding for (t, E_std, is_cond)
        self.t_emb = SinusoidalEmbedding(32, max_freq=64.0)
        self.E_emb = SinusoidalEmbedding(32, max_freq=32.0)
        d_cond = 128
        self.cond_mlp = nn.Sequential(
            nn.Linear(32 + 32 + 2, d_cond),
            nn.SiLU(),
            nn.Linear(d_cond, d_cond),
            nn.SiLU(),
        )
        self.cond_to_s = nn.Linear(d_cond, d_s)

        # Initial equivariant vector projection from 3 natural vectors [r_i, u_probe, u_partner] (bias=False!)
        self.init_vec = nn.Linear(3, d_v, bias=False)

        # Edge feature dim: n_rbf + 2 (inv_r, inv_r2) + 3 (same_mol, is_probe, is_central) + 16 (pair_role)
        d_edge = n_rbf + 2 + 3 + 16
        self.blocks = nn.ModuleList([
            PaiNNBlock(d_s=d_s, d_v=d_v, d_edge=d_edge, d_cond=d_cond)
            for _ in range(n_layers)
        ])

        # Equivariant velocity readout: scalar-gated vector combination (strictly bias=False on vector mix!)
        self.out_norm = nn.LayerNorm(d_s)
        self.out_gate = nn.Sequential(
            nn.Linear(d_s, d_s),
            nn.SiLU(),
            nn.Linear(d_s, d_v),
        )
        self.out_vec = nn.Linear(d_v, 1, bias=False)

    def forward(
        self,
        O_nbr: torch.Tensor,      # (B, 6, 3)
        u1_nbr: torch.Tensor,     # (B, 6, 3)
        u2_nbr: torch.Tensor,     # (B, 6, 3)
        u_probe: torch.Tensor,    # (B, 3)
        u_partner: torch.Tensor,  # (B, 3)
        t: torch.Tensor,          # (B,)
        E_std: torch.Tensor,      # (B,)
        cond_mask: torch.Tensor | None = None,  # (B,) 1.0=conditional, 0.0=unconditional
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = O_nbr.shape[0]
        if cond_mask is None:
            cond_mask = torch.ones((B,), device=O_nbr.device, dtype=O_nbr.dtype)

        # Assemble 21 atomic coordinates
        pos = assemble_21_coords(u_probe, u_partner, O_nbr, u1_nbr, u2_nbr)  # (B, 21, 3)

        # Conditioning vector (100% SO(3)-invariant)
        E_masked = E_std * cond_mask
        t_feat = self.t_emb(t)
        E_feat = self.E_emb(E_masked) * cond_mask[:, None]
        cond = self.cond_mlp(torch.cat([t_feat, E_feat, E_masked[:, None], cond_mask[:, None]], dim=-1))

        # Pairwise vectors & distances (complete 21x21 graph)
        diff = pos[:, None, :, :] - pos[:, :, None, :]  # (B, 21, 21, 3): r_j - r_i
        dist = torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-8)  # (B, 21, 21)
        d_hat = diff / dist[..., None]

        # Edge scalar features (100% SO(3)-invariant)
        rbf = self.rbf_edge(dist)  # (B, 21, 21, n_rbf)
        inv_r = 1.0 / (dist + 0.5)
        inv_r2 = inv_r * inv_r
        p_emb = self.pair_role_emb(self.pair_role)[None, :, :, :].expand(B, -1, -1, -1)
        static_flags = torch.stack([self.same_mol, self.is_probe, self.is_central], dim=-1)[None, ...].expand(B, -1, -1, -1)
        edge_feat = torch.cat([rbf, inv_r[..., None], inv_r2[..., None], static_flags, p_emb], dim=-1)

        # Initial node scalars & equivariant vectors
        rad_dist = torch.sqrt(torch.sum(pos * pos, dim=-1) + 1e-8)  # (B, 21)
        s = self.role_emb(self.roles)[None, :, :] + self.rad_proj(self.rbf_rad(rad_dist)) + self.cond_to_s(cond)[:, None, :]

        # Stack [r_i, u_probe, u_partner] -> (B, 21, 3, 3) where last dim is vector index, then project to d_v
        up_exp = u_probe[:, None, :].expand(B, 21, 3)
        uq_exp = u_partner[:, None, :].expand(B, 21, 3)
        base_vecs = torch.stack([pos / self.sigma_O, up_exp, uq_exp], dim=-1)  # (B, 21, 3_xyz, 3_basis)
        V = self.init_vec(base_vecs).transpose(-1, -2)  # (B, 21, d_v, 3)

        # Equivariant PaiNN layers
        for blk in self.blocks:
            s, V = blk(s, V, edge_feat, d_hat, self.off_diag, cond)

        # Equivariant velocity readout for neighbor atoms (indices 3..20)
        s_nbr = self.out_norm(s[:, 3:, :])         # (B, 18, d_s)
        V_nbr = V[:, 3:, :, :]                     # (B, 18, d_v, 3)
        g_out = self.out_gate(s_nbr)               # (B, 18, d_v)
        V_gated = (g_out[..., None] * V_nbr).transpose(-1, -2)  # (B, 18, 3, d_v)
        v_atoms = self.out_vec(V_gated).squeeze(-1)             # (B, 18, 3)

        # Reshape (B, 6, 3, 3) -> v_O, v_u1, v_u2
        v_mol = v_atoms.reshape(B, 6, 3, 3)
        v_O = v_mol[:, :, 0, :] * self.sigma_O
        v_u1 = v_mol[:, :, 1, :] * self.sigma_u
        v_u2 = v_mol[:, :, 2, :] * self.sigma_u
        return v_O, v_u1, v_u2

    @torch.no_grad()
    def match_ot_targets(
        self,
        O_0: torch.Tensor, u1_0: torch.Tensor, u2_0: torch.Tensor,
        O_1: torch.Tensor, u1_1: torch.Tensor, u2_1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Exact SO(3)-invariant within-sample Optimal Transport matching:
          1. Exact 6x6 permutation matching across all 6! = 720 permutations minimizing
             sum_m ||O_0[m] - O_1[pi(m)]||^2.
          2. Exact per-molecule (H1, H2) swap matching minimizing
             ||u1_0 - u1_1||^2 + ||u2_0 - u2_1||^2.
        """
        B = O_0.shape[0]
        # Pairwise squared distance between O_0 (B,6,3) and O_1 (B,6,3) -> (B,6,6)
        C = torch.sum((O_0[:, :, None, :] - O_1[:, None, :, :]) ** 2, dim=-1)  # (B, 6, 6)
        rows = torch.arange(6, device=O_0.device)[None, :].expand(720, 6)     # (720, 6)
        # Cost of each permutation: (B, 720)
        perm_costs = C[:, rows, self.perms6].sum(dim=-1)
        best_p = torch.argmin(perm_costs, dim=-1)                              # (B,)
        best_idx = self.perms6[best_p]                                         # (B, 6)
        idx3 = best_idx[:, :, None].expand(B, 6, 3)

        O_1_m = torch.gather(O_1, 1, idx3)
        u1_1_m = torch.gather(u1_1, 1, idx3)
        u2_1_m = torch.gather(u2_1, 1, idx3)

        # Per-molecule H1/H2 optimal swap
        cost_keep = torch.sum((u1_0 - u1_1_m) ** 2 + (u2_0 - u2_1_m) ** 2, dim=-1)  # (B, 6)
        cost_swap = torch.sum((u1_0 - u2_1_m) ** 2 + (u2_0 - u1_1_m) ** 2, dim=-1)  # (B, 6)
        swap_mask = (cost_swap < cost_keep)[..., None]                               # (B, 6, 1)

        u1_final = torch.where(swap_mask, u2_1_m, u1_1_m)
        u2_final = torch.where(swap_mask, u1_1_m, u2_1_m)
        return O_1_m, u1_final, u2_final

    @torch.no_grad()
    def sample_ode(
        self,
        u_probe: torch.Tensor,
        u_partner: torch.Tensor,
        E_std: torch.Tensor,
        n_steps: int = 64,
        cfg_scale: float = 1.0,
        z_init: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Integrate flow ODE from t=0 to t=1 using 2nd-order Heun's method (RK2),
        followed by exact SO(3)-equivariant rigid SPC/E projection.
        """
        B = u_probe.shape[0]
        device = u_probe.device
        dtype = u_probe.dtype

        if z_init is None:
            O_t = torch.randn((B, 6, 3), device=device, dtype=dtype, generator=generator) * self.sigma_O
            u1_t = torch.randn((B, 6, 3), device=device, dtype=dtype, generator=generator) * self.sigma_u
            u2_t = torch.randn((B, 6, 3), device=device, dtype=dtype, generator=generator) * self.sigma_u
        else:
            O_t, u1_t, u2_t = z_init[0].clone(), z_init[1].clone(), z_init[2].clone()

        ones = torch.ones((B,), device=device, dtype=dtype)
        zeros = torch.zeros((B,), device=device, dtype=dtype)

        def _vel(O_cur, u1_cur, u2_cur, t_val):
            t_vec = torch.full((B,), t_val, device=device, dtype=dtype)
            vO_c, vu1_c, vu2_c = self.forward(O_cur, u1_cur, u2_cur, u_probe, u_partner, t_vec, E_std, ones)
            if abs(cfg_scale - 1.0) < 1e-6:
                return vO_c, vu1_c, vu2_c
            vO_u, vu1_u, vu2_u = self.forward(O_cur, u1_cur, u2_cur, u_probe, u_partner, t_vec, E_std, zeros)
            return (
                vO_u + cfg_scale * (vO_c - vO_u),
                vu1_u + cfg_scale * (vu1_c - vu1_u),
                vu2_u + cfg_scale * (vu2_c - vu2_u),
            )

        dt = 1.0 / n_steps
        for step in range(n_steps):
            t0 = step * dt
            t1 = (step + 1) * dt
            vO_0, vu1_0, vu2_0 = _vel(O_t, u1_t, u2_t, t0)
            O_pred = O_t + dt * vO_0
            u1_pred = u1_t + dt * vu1_0
            u2_pred = u2_t + dt * vu2_0
            if step < n_steps - 1:
                vO_1, vu1_1, vu2_1 = _vel(O_pred, u1_pred, u2_pred, t1)
                O_t = O_t + 0.5 * dt * (vO_0 + vO_1)
                u1_t = u1_t + 0.5 * dt * (vu1_0 + vu1_1)
                u2_t = u2_t + 0.5 * dt * (vu2_0 + vu2_1)
            else:
                O_t, u1_t, u2_t = O_pred, u1_pred, u2_pred

        # Exact SO(3)-equivariant rigid SPC/E projection
        u1_rig, u2_rig = project_rigid_spce_torch(u1_t, u2_t)
        return O_t, u1_rig, u2_rig
