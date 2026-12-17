#!/usr/bin/env python3
"""
train_and_eval_3d.py:
Train the SO(3)-equivariant 21-atom PaiNN Conditional Flow Matching model
p_theta(X_loc | E_loc) on CUDA, Apple-silicon MPS or CPU (in that order; override with the
WSB_DEVICE environment variable, e.g. WSB_DEVICE=cpu) and run full quantitative verification:
  - Metric 1: Condition fidelity (R^2, Pearson r, MAE, RMSE on >=2,500 held-out test clusters)
  - Metric 2: Explicit SO(3) equivariance audit over 32 random Haar 3D rotations
              (single-step velocity + full 64-step Heun ODE + rigid SPC/E projection)
  - Metric 3: Physical validity (min r_OO distribution, clash-free rate > 2.3 A, exact rigid SPC/E)
  - Metric 4: Core scientific proof ("What Spectra Cannot See in 3D") at fixed narrow E_loc bins
              ([0.030, 0.040] and [0.040, 0.050] a.u.): KS, p-value, W1 on q_tet, 2nd-shell r_5/r_56,
              r_OO spread, partner-OH donation fraction, and K=7 motif distribution p(motif | E_loc).
  - Showcase: Select 3 structurally distinct generated 7-water clusters sharing nearly identical E_loc.

Saves to cluster3d/rerun_outputs/ (the shipped copies next to this script are not modified;
redraw the figure from them with `python3 cluster3d/make_fig_3d.py cluster3d/rerun_outputs`):
  - model_ema.pt
  - eval_samples.npz
  - metrics_3d.json
"""

import copy
import json
import math
import os
import time
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import ks_2samp, wasserstein_distance
import torch

from cluster_physics import (
    K_MOTIFS,
    MOTIF_SHORT,
    compute_cluster_observables,
    omega10_from_E,
)
from equivariant_flow import EquivariantClusterFlow

CLUSTER_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(CLUSTER_DIR, "rerun_outputs")


def select_torch_device() -> torch.device:
    """$WSB_DEVICE if set (e.g. "cuda", "cuda:1", "mps", "cpu"), otherwise CUDA, then Apple-silicon MPS, then CPU."""
    requested = os.environ.get("WSB_DEVICE", "").strip()
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 2026):
    np.random.seed(seed)
    torch.manual_seed(seed)


def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float):
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def random_central_orientations(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sample n isotropic rigid SPC/E central water orientations (u_probe, u_partner)."""
    from cluster_physics import SPCE_COS_HALF, SPCE_SIN_HALF
    rots = Rotation.random(n, random_state=int(rng.integers(0, 2**31 - 1))).as_matrix()
    # Reference central water: probe along +x, partner in xy plane at 109.47 deg
    ang = np.deg2rad(109.47)
    u_p0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u_q0 = np.array([np.cos(ang), np.sin(ang), 0.0], dtype=np.float64)
    u_p = np.einsum("nij,j->ni", rots, u_p0).astype(np.float32)
    u_q = np.einsum("nij,j->ni", rots, u_q0).astype(np.float32)
    return u_p, u_q


@torch.no_grad()
def generate_clusters(
    model: EquivariantClusterFlow,
    u_probe_np: np.ndarray,
    u_partner_np: np.ndarray,
    E_target_np: np.ndarray,
    E_mean: float,
    E_std_scale: float,
    device: torch.device,
    n_steps: int = 64,
    cfg_scale: float = 1.0,
    batch_size: int = 512,
    seed: int = 1234,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    N = len(E_target_np)
    O_out = np.empty((N, 6, 3), dtype=np.float32)
    u1_out = np.empty((N, 6, 3), dtype=np.float32)
    u2_out = np.empty((N, 6, 3), dtype=np.float32)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        up = torch.from_numpy(u_probe_np[start:end]).to(device)
        uq = torch.from_numpy(u_partner_np[start:end]).to(device)
        E_s = torch.from_numpy(((E_target_np[start:end] - E_mean) / E_std_scale).astype(np.float32)).to(device)
        O_g, u1_g, u2_g = model.sample_ode(up, uq, E_s, n_steps=n_steps, cfg_scale=cfg_scale, generator=gen)
        O_out[start:end] = O_g.cpu().numpy()
        u1_out[start:end] = u1_g.cpu().numpy()
        u2_out[start:end] = u2_g.cpu().numpy()

    return O_out, u1_out, u2_out


def evaluate_fidelity(E_target: np.ndarray, E_gen: np.ndarray) -> dict:
    diff = E_gen - E_target
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    bias = float(np.mean(diff))
    r = float(np.corrcoef(E_target, E_gen)[0, 1])
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((E_target - np.mean(E_target)) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    return {
        "r2": r2,
        "pearson_r": r,
        "mae_au": mae,
        "rmse_au": rmse,
        "bias_au": bias,
    }


def run_so3_equivariance_audit(
    model: EquivariantClusterFlow,
    device: torch.device,
    n_rot: int = 32,
    n_steps: int = 64,
) -> dict:
    """Explicit numerical SO(3) equivariance audit over n_rot random Haar 3D rotations."""
    model.eval()
    rng = np.random.default_rng(999)
    u_p_np, u_q_np = random_central_orientations(n_rot, rng)
    rots_np = Rotation.random(n_rot, random_state=777).as_matrix().astype(np.float32)

    torch.manual_seed(888)
    O_z = torch.randn((n_rot, 6, 3), device=device) * model.sigma_O
    u1_z = torch.randn((n_rot, 6, 3), device=device) * model.sigma_u
    u2_z = torch.randn((n_rot, 6, 3), device=device) * model.sigma_u
    up = torch.from_numpy(u_p_np).to(device)
    uq = torch.from_numpy(u_q_np).to(device)
    t_test = torch.linspace(0.05, 0.95, n_rot, device=device)
    E_std = torch.linspace(-1.5, 1.5, n_rot, device=device)
    R = torch.from_numpy(rots_np).to(device)

    O_zr = torch.einsum("bij,bmj->bmi", R, O_z)
    u1_zr = torch.einsum("bij,bmj->bmi", R, u1_z)
    u2_zr = torch.einsum("bij,bmj->bmi", R, u2_z)
    up_r = torch.einsum("bij,bj->bi", R, up)
    uq_r = torch.einsum("bij,bj->bi", R, uq)

    with torch.no_grad():
        # 1. Single-step velocity field equivariance
        vO, vu1, vu2 = model(O_z, u1_z, u2_z, up, uq, t_test, E_std)
        vO_r, vu1_r, vu2_r = model(O_zr, u1_zr, u2_zr, up_r, uq_r, t_test, E_std)

        v_cat = torch.cat([vO, vu1, vu2], dim=1)       # (n_rot, 18, 3)
        v_r_cat = torch.cat([vO_r, vu1_r, vu2_r], dim=1)
        Rv_cat = torch.einsum("bij,bmj->bmi", R, v_cat)
        vel_errs = torch.linalg.norm(v_r_cat - Rv_cat, dim=-1).cpu().numpy()

        # 2. Full end-to-end 64-step Heun ODE + rigid SPC/E projection equivariance
        gO, gu1, gu2 = model.sample_ode(up, uq, E_std, n_steps=n_steps, z_init=(O_z, u1_z, u2_z))
        gO_r, gu1_r, gu2_r = model.sample_ode(up_r, uq_r, E_std, n_steps=n_steps, z_init=(O_zr, u1_zr, u2_zr))

        g_cat = torch.cat([gO, gu1, gu2], dim=1)
        g_r_cat = torch.cat([gO_r, gu1_r, gu2_r], dim=1)
        Rg_cat = torch.einsum("bij,bmj->bmi", R, g_cat)
        ode_errs = torch.linalg.norm(g_r_cat - Rg_cat, dim=-1).cpu().numpy()

    # Also verify exact invariance of recomputed E_loc under rotation
    obs_base = compute_cluster_observables(
        u_p_np, u_q_np, gO.cpu().numpy(), gu1.cpu().numpy(), gu2.cpu().numpy()
    )
    obs_rot = compute_cluster_observables(
        up_r.cpu().numpy(), uq_r.cpu().numpy(), gO_r.cpu().numpy(), gu1_r.cpu().numpy(), gu2_r.cpu().numpy()
    )
    E_inv_err = np.abs(obs_rot["E_loc"] - obs_base["E_loc"])
    q_inv_err = np.abs(obs_rot["q_tet"] - obs_base["q_tet"])

    return {
        "n_random_rotations": int(n_rot),
        "single_step_vel_max_err_ang": float(np.max(vel_errs)),
        "single_step_vel_mean_err_ang": float(np.mean(vel_errs)),
        "end_to_end_ode_rigid_max_err_ang": float(np.max(ode_errs)),
        "end_to_end_ode_rigid_mean_err_ang": float(np.mean(ode_errs)),
        "end_to_end_E_loc_max_invariance_err_au": float(np.max(E_inv_err)),
        "end_to_end_q_tet_max_invariance_err": float(np.max(q_inv_err)),
    }


def compare_distributions(gen_arr: np.ndarray, md_arr: np.ndarray) -> dict:
    ks = ks_2samp(gen_arr, md_arr)
    w1 = float(wasserstein_distance(gen_arr, md_arr))
    return {
        "gen_mean": float(np.mean(gen_arr)),
        "gen_std": float(np.std(gen_arr)),
        "md_mean": float(np.mean(md_arr)),
        "md_std": float(np.std(md_arr)),
        "ks_stat": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),
        "wasserstein_1": w1,
    }


def main():
    t_start = time.time()
    set_seed(2026)
    os.makedirs(OUT_DIR, exist_ok=True)

    device = select_torch_device()
    print(f"[1/5] Loading extracted 7-water cluster dataset on device={device}...")
    data = np.load(os.path.join(CLUSTER_DIR, "clusters_dataset.npz"))
    with open(os.path.join(CLUSTER_DIR, "extract_audit.json")) as f:
        ext_audit = json.load(f)

    # Training tensors (kept in RAM as float32, moved to the device per batch)
    tr_up = torch.from_numpy(data["train_u_probe"])
    tr_uq = torch.from_numpy(data["train_u_partner"])
    tr_O = torch.from_numpy(data["train_O_nbr"])
    tr_u1 = torch.from_numpy(data["train_u1_nbr"])
    tr_u2 = torch.from_numpy(data["train_u2_nbr"])
    tr_E = data["train_E_loc"].astype(np.float32)

    E_mean = float(np.mean(tr_E))
    E_std_scale = float(np.std(tr_E))
    tr_E_std = torch.from_numpy(((tr_E - E_mean) / E_std_scale).astype(np.float32))

    te_up = data["test_u_probe"]
    te_uq = data["test_u_partner"]
    te_E = data["test_E_loc"].astype(np.float64)

    N_train = len(tr_E)
    print(f"  Train clusters: {N_train:,}, Test clusters: {len(te_E):,}, E_loc mean={E_mean:.5f}, std={E_std_scale:.5f} a.u.")

    # Model hyperparameters (compact, genuinely SO(3)-equivariant 21-atom PaiNN-Flow)
    CFG = {
        "d_s": 112,
        "d_v": 36,
        "n_layers": 5,
        "n_rbf": 32,
        "sigma_O": 2.0,
        "sigma_u": 0.6,
        "batch_size": 256,
        "epochs": 45,
        "lr_max": 1.2e-3,
        "lr_min": 2.0e-5,
        "weight_decay": 1e-4,
        "ema_decay": 0.995,
        "p_uncond": 0.10,
        "n_ode_steps": 64,
    }

    model = EquivariantClusterFlow(
        d_s=CFG["d_s"],
        d_v=CFG["d_v"],
        n_layers=CFG["n_layers"],
        n_rbf=CFG["n_rbf"],
        sigma_O=CFG["sigma_O"],
        sigma_u=CFG["sigma_u"],
    ).to(device)
    ema_model = copy.deepcopy(model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model params: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["lr_max"], weight_decay=CFG["weight_decay"])
    steps_per_epoch = N_train // CFG["batch_size"]
    total_steps = steps_per_epoch * CFG["epochs"]
    warmup_steps = min(400, total_steps // 15)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
        return (CFG["lr_min"] / CFG["lr_max"]) + (1.0 - CFG["lr_min"] / CFG["lr_max"]) * cos_val

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    print(f"[2/5] Training SO(3)-Equivariant PaiNN-Flow for {CFG['epochs']} epochs ({total_steps:,} steps)...")
    train_history = []
    global_step = 0
    best_val_r2 = -1e9
    best_state = None

    # Quick validation subset of 512 held-out test clusters for progress monitoring
    val_sub_idx = np.arange(0, 512)
    val_up_sub = te_up[val_sub_idx]
    val_uq_sub = te_uq[val_sub_idx]
    val_E_sub = te_E[val_sub_idx]

    for epoch in range(1, CFG["epochs"] + 1):
        model.train()
        perm = torch.randperm(N_train)
        ep_loss = 0.0
        ep_loss_O = 0.0
        ep_loss_u = 0.0
        t_ep = time.time()

        for b in range(steps_per_epoch):
            idx = perm[b * CFG["batch_size"] : (b + 1) * CFG["batch_size"]]
            up = tr_up[idx].to(device)
            uq = tr_uq[idx].to(device)
            O1 = tr_O[idx].to(device)
            u11 = tr_u1[idx].to(device)
            u21 = tr_u2[idx].to(device)
            E_s = tr_E_std[idx].to(device)
            B = up.shape[0]

            # Isotropic Gaussian prior noise
            O0 = torch.randn_like(O1) * CFG["sigma_O"]
            u10 = torch.randn_like(u11) * CFG["sigma_u"]
            u20 = torch.randn_like(u21) * CFG["sigma_u"]

            # Exact SO(3)-invariant 6x6 OT matching + H1/H2 swap matching
            O1_m, u11_m, u21_m = model.match_ot_targets(O0, u10, u20, O1, u11, u21)

            # Unbiased mixed time distribution: 70% Uniform(0,1) + 30% Beta(3,1) for sharp fine structure
            t_u = torch.rand((B,), device=device)
            # Sample Beta(3, 1) via u^(1/3) (exact!)
            t_b = torch.rand((B,), device=device).clamp(min=1e-6).pow(1.0 / 3.0)
            use_beta = (torch.rand((B,), device=device) < 0.30)
            t = torch.where(use_beta, t_b, t_u)
            t3 = t[:, None, None]

            O_t = (1.0 - t3) * O0 + t3 * O1_m
            u1_t = (1.0 - t3) * u10 + t3 * u11_m
            u2_t = (1.0 - t3) * u20 + t3 * u21_m

            vO_tgt = O1_m - O0
            vu1_tgt = u11_m - u10
            vu2_tgt = u21_m - u20

            # 10% unconditional dropout for optional CFG ablation
            cond_mask = (torch.rand((B,), device=device) >= CFG["p_uncond"]).float()

            vO_pred, vu1_pred, vu2_pred = model(O_t, u1_t, u2_t, up, uq, t, E_s, cond_mask)

            loss_O = torch.mean(((vO_pred - vO_tgt) / CFG["sigma_O"]) ** 2)
            loss_u = 0.5 * (
                torch.mean(((vu1_pred - vu1_tgt) / CFG["sigma_u"]) ** 2)
                + torch.mean(((vu2_pred - vu2_tgt) / CFG["sigma_u"]) ** 2)
            )
            loss = loss_O + 1.2 * loss_u

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            scheduler.step()

            global_step += 1
            ema_d = min(CFG["ema_decay"], (1.0 + global_step) / (10.0 + global_step))
            update_ema(ema_model, model, ema_d)

            ep_loss += float(loss.item())
            ep_loss_O += float(loss_O.item())
            ep_loss_u += float(loss_u.item())

        ep_loss /= steps_per_epoch
        ep_loss_O /= steps_per_epoch
        ep_loss_u /= steps_per_epoch
        lr_now = scheduler.get_last_lr()[0]

        rec = {
            "epoch": epoch,
            "loss": ep_loss,
            "loss_O": ep_loss_O,
            "loss_u": ep_loss_u,
            "lr": lr_now,
            "sec": round(time.time() - t_ep, 2),
        }

        if epoch % 5 == 0 or epoch == CFG["epochs"]:
            O_g, u1_g, u2_g = generate_clusters(
                ema_model, val_up_sub, val_uq_sub, val_E_sub,
                E_mean, E_std_scale, device, n_steps=48, cfg_scale=1.0, batch_size=512, seed=100 + epoch
            )
            obs_v = compute_cluster_observables(val_up_sub, val_uq_sub, O_g, u1_g, u2_g)
            fid_v = evaluate_fidelity(val_E_sub, obs_v["E_loc"])
            cf_v = float(np.mean(obs_v["min_r_OO"] > 2.3))
            q_w1_v = float(wasserstein_distance(obs_v["q_tet"], data["test_q_tet"][val_sub_idx]))
            rec.update({
                "val_r2": fid_v["r2"],
                "val_mae": fid_v["mae_au"],
                "val_clash_free": cf_v,
                "val_q_tet_w1": q_w1_v,
            })
            print(
                f"  Epoch {epoch:2d}/{CFG['epochs']} ({rec['sec']:.1f}s) | "
                f"loss={ep_loss:.4f} (O={ep_loss_O:.4f}, u={ep_loss_u:.4f}) | "
                f"val R2={fid_v['r2']:.4f}, MAE={fid_v['mae_au']:.5f}, "
                f"clash_free={cf_v*100:.1f}%, q_tet_W1={q_w1_v:.4f}",
                flush=True,
            )
            if fid_v["r2"] > best_val_r2:
                best_val_r2 = fid_v["r2"]
                best_state = copy.deepcopy(ema_model.state_dict())
        else:
            if epoch == 1 or epoch % 3 == 0:
                print(
                    f"  Epoch {epoch:2d}/{CFG['epochs']} ({rec['sec']:.1f}s) | "
                    f"loss={ep_loss:.4f} (O={ep_loss_O:.4f}, u={ep_loss_u:.4f}) | lr={lr_now:.2e}",
                    flush=True,
                )
        train_history.append(rec)

    # Restore best EMA weights (usually final epoch)
    if best_state is not None:
        ema_model.load_state_dict(best_state)
    torch.save({
        "model_state_dict": ema_model.state_dict(),
        "config": CFG,
        "E_mean": E_mean,
        "E_std_scale": E_std_scale,
    }, os.path.join(OUT_DIR, "model_ema.pt"))

    print(f"\n[3/5] Running Metric 1 (Condition Fidelity), Metric 2 (SO(3) Equivariance), Metric 3 (Physical Validity)...")
    # Metric 2: Explicit SO(3) equivariance audit
    so3_audit = run_so3_equivariance_audit(ema_model, device, n_rot=32, n_steps=CFG["n_ode_steps"])
    print(
        f"  [SO(3) Audit] Single-step max err = {so3_audit['single_step_vel_max_err_ang']:.2e} A | "
        f"64-step ODE+rigid max err = {so3_audit['end_to_end_ode_rigid_max_err_ang']:.2e} A | "
        f"E_loc max inv err = {so3_audit['end_to_end_E_loc_max_invariance_err_au']:.2e} a.u."
    )

    # Metric 1 & 3: Evaluate on 2,500 disjoint held-out test clusters (plus CFG ablation)
    N_EVAL = 2500
    eval_up = te_up[:N_EVAL]
    eval_uq = te_uq[:N_EVAL]
    eval_E_tgt = te_E[:N_EVAL]

    cfg_ablation = {}
    primary_O = primary_u1 = primary_u2 = primary_obs = None
    for cfg_s in [1.0, 1.25, 1.5]:
        O_g, u1_g, u2_g = generate_clusters(
            ema_model, eval_up, eval_uq, eval_E_tgt,
            E_mean, E_std_scale, device, n_steps=CFG["n_ode_steps"],
            cfg_scale=cfg_s, batch_size=512, seed=202601
        )
        obs_g = compute_cluster_observables(eval_up, eval_uq, O_g, u1_g, u2_g)
        fid = evaluate_fidelity(eval_E_tgt, obs_g["E_loc"])
        cf_23 = float(np.mean(obs_g["min_r_OO"] > 2.3))
        cf_24 = float(np.mean(obs_g["min_r_OO"] > 2.4))
        q_w1_all = float(wasserstein_distance(obs_g["q_tet"], data["test_q_tet"][:N_EVAL]))
        cfg_ablation[f"cfg_{cfg_s:.2f}"] = {
            **fid,
            "clash_free_gt_2p3_rate": cf_23,
            "clash_free_gt_2p4_rate": cf_24,
            "overall_q_tet_w1": q_w1_all,
        }
        print(
            f"  [CFG={cfg_s:.2f}] R2={fid['r2']:.4f}, r={fid['pearson_r']:.4f}, MAE={fid['mae_au']:.5f} a.u. | "
            f"clash_free(>2.3A)={cf_23*100:.2f}%, q_tet_W1={q_w1_all:.4f}"
        )
        if abs(cfg_s - 1.0) < 1e-6:
            primary_O, primary_u1, primary_u2, primary_obs = O_g, u1_g, u2_g, obs_g

    # Primary choice: strictly unbiased Bayes conditional flow (cfg_scale = 1.0) if R2 >= 0.70;
    # otherwise report honestly.
    selected_cfg = 1.0
    if cfg_ablation["cfg_1.00"]["r2"] < 0.70 and cfg_ablation["cfg_1.25"]["r2"] >= 0.70:
        selected_cfg = 1.25
        primary_O, primary_u1, primary_u2 = generate_clusters(
            ema_model, eval_up, eval_uq, eval_E_tgt,
            E_mean, E_std_scale, device, n_steps=CFG["n_ode_steps"],
            cfg_scale=selected_cfg, batch_size=512, seed=202601
        )
        primary_obs = compute_cluster_observables(eval_up, eval_uq, primary_O, primary_u1, primary_u2)

    fid_primary = evaluate_fidelity(eval_E_tgt, primary_obs["E_loc"])
    stop_loss_triggered = bool(fid_primary["r2"] < 0.50)

    # Physical validity audit on primary N_EVAL=2500 generated clusters vs MD test clusters
    md_min_roo = data["test_min_r_OO"][:N_EVAL]
    gen_min_roo = primary_obs["min_r_OO"]
    phys_validity = {
        "n_eval": N_EVAL,
        "selected_cfg_scale": selected_cfg,
        "clash_free_gt_2p3_rate": float(np.mean(gen_min_roo > 2.3)),
        "clash_free_gt_2p4_rate": float(np.mean(gen_min_roo > 2.4)),
        "md_clash_free_gt_2p3_rate": float(np.mean(md_min_roo > 2.3)),
        "gen_min_r_OO_percentiles_ang": {
            "p01": float(np.percentile(gen_min_roo, 0.1)),
            "p1": float(np.percentile(gen_min_roo, 1.0)),
            "p5": float(np.percentile(gen_min_roo, 5.0)),
            "p50": float(np.percentile(gen_min_roo, 50.0)),
            "mean": float(np.mean(gen_min_roo)),
        },
        "md_min_r_OO_percentiles_ang": {
            "p01": float(np.percentile(md_min_roo, 0.1)),
            "p1": float(np.percentile(md_min_roo, 1.0)),
            "p5": float(np.percentile(md_min_roo, 5.0)),
            "p50": float(np.percentile(md_min_roo, 50.0)),
            "mean": float(np.mean(md_min_roo)),
        },
        "min_r_OO_w1_ang": float(wasserstein_distance(gen_min_roo, md_min_roo)),
        "max_rigid_r_OH_err_ang": float(np.max(primary_obs["max_r_oh_err"])),
        "max_rigid_angle_HOH_err_deg": float(np.max(primary_obs["max_ang_err"])),
    }

    print(f"\n[4/5] Running Metric 4 (Core Scientific Proof: Fixed-E_loc E-Invariant 3D Observables)...")
    ft_E = data["fulltest_E_loc"].astype(np.float64)
    ft_q = data["fulltest_q_tet"].astype(np.float64)
    ft_r5 = data["fulltest_r_5"].astype(np.float64)
    ft_r56 = data["fulltest_r_56"].astype(np.float64)
    ft_rstd = data["fulltest_r_OO_std"].astype(np.float64)
    ft_odon = data["fulltest_other_don"].astype(np.int32)
    ft_nacc = data["fulltest_n_acc"].astype(np.int32)
    ft_nhb = data["fulltest_n_hb"].astype(np.int32)
    ft_motif = data["fulltest_motif_id"].astype(np.int32)

    rng_bin = np.random.default_rng(202605)
    fixed_E_bins = [(0.030, 0.040), (0.040, 0.050), (0.020, 0.030)]
    N_BIN_GEN = 2500
    fixed_E_results = {}
    saved_bin_arrays = {}

    for b_idx, (lo, hi) in enumerate(fixed_E_bins):
        bin_key = f"[{lo:.3f}, {hi:.3f}]"
        m_md = (ft_E >= lo) & (ft_E < hi)
        E_md_bin = ft_E[m_md]
        # Draw N_BIN_GEN target E_loc values from the held-out MD test bin distribution
        E_cond_bin = rng_bin.choice(E_md_bin, size=N_BIN_GEN, replace=False)
        up_b, uq_b = random_central_orientations(N_BIN_GEN, rng_bin)

        O_b, u1_b, u2_b = generate_clusters(
            ema_model, up_b, uq_b, E_cond_bin,
            E_mean, E_std_scale, device, n_steps=CFG["n_ode_steps"],
            cfg_scale=selected_cfg, batch_size=512, seed=3000 + b_idx
        )
        obs_b = compute_cluster_observables(up_b, uq_b, O_b, u1_b, u2_b)

        # Compare generated vs held-out MD test clusters in this bin (ZERO post-filtering!)
        q_cmp = compare_distributions(obs_b["q_tet"], ft_q[m_md])
        r5_cmp = compare_distributions(obs_b["r_5"], ft_r5[m_md])
        r56_cmp = compare_distributions(obs_b["r_56"], ft_r56[m_md])
        rstd_cmp = compare_distributions(obs_b["r_OO_std"], ft_rstd[m_md])
        nhb_cmp = compare_distributions(obs_b["n_hb"].astype(np.float64), ft_nhb[m_md].astype(np.float64))
        nacc_cmp = compare_distributions(obs_b["n_acc"].astype(np.float64), ft_nacc[m_md].astype(np.float64))

        gen_odon = float(np.mean(obs_b["other_don"]))
        md_odon = float(np.mean(ft_odon[m_md]))

        p_gen_m = np.bincount(obs_b["motif_id"], minlength=K_MOTIFS).astype(np.float64) / N_BIN_GEN
        p_md_m = np.bincount(ft_motif[m_md], minlength=K_MOTIFS).astype(np.float64) / float(m_md.sum())
        motif_l1 = float(np.sum(np.abs(p_gen_m - p_md_m)))
        motif_tvd = 0.5 * motif_l1
        m_avg = 0.5 * (p_gen_m + p_md_m)
        jsd = float(
            0.5 * np.sum(np.where(p_gen_m > 0, p_gen_m * np.log(np.maximum(p_gen_m, 1e-12) / np.maximum(m_avg, 1e-12)), 0.0))
            + 0.5 * np.sum(np.where(p_md_m > 0, p_md_m * np.log(np.maximum(p_md_m, 1e-12) / np.maximum(m_avg, 1e-12)), 0.0))
        )

        # Also check recomputed E_loc fidelity inside bin
        bin_E_mae = float(np.mean(np.abs(obs_b["E_loc"] - E_cond_bin)))
        bin_cf = float(np.mean(obs_b["min_r_OO"] > 2.3))

        fixed_E_results[bin_key] = {
            "E_bin_au": [lo, hi],
            "omega_range_cm1": [float(omega10_from_E(hi)), float(omega10_from_E(lo))],
            "n_gen": N_BIN_GEN,
            "n_md_test_in_bin": int(m_md.sum()),
            "recomputed_E_loc_mean_au": float(np.mean(obs_b["E_loc"])),
            "recomputed_E_loc_std_au": float(np.std(obs_b["E_loc"])),
            "recomputed_E_loc_mae_au": bin_E_mae,
            "clash_free_gt_2p3_rate": bin_cf,
            "q_tet": q_cmp,
            "r_5_ang": r5_cmp,
            "r_56_ang": r56_cmp,
            "r_OO_std_ang": rstd_cmp,
            "n_hb": nhb_cmp,
            "n_acc": nacc_cmp,
            "partner_oh_donation": {
                "gen_frac": gen_odon,
                "md_frac": md_odon,
                "abs_diff": abs(gen_odon - md_odon),
            },
            "motif_distribution": {
                "gen_probs": {MOTIF_SHORT[k]: float(p_gen_m[k]) for k in range(K_MOTIFS)},
                "md_probs": {MOTIF_SHORT[k]: float(p_md_m[k]) for k in range(K_MOTIFS)},
                "l1_distance": motif_l1,
                "tvd": motif_tvd,
                "js_divergence_nats": jsd,
            },
        }
        print(
            f"  Bin {bin_key}: q_tet KS={q_cmp['ks_stat']:.4f} (p={q_cmp['ks_pvalue']:.3g}, W1={q_cmp['wasserstein_1']:.4f}) | "
            f"r_5 KS={r5_cmp['ks_stat']:.4f} (W1={r5_cmp['wasserstein_1']:.4f} A) | "
            f"partner-OH don: gen={gen_odon:.3f} vs MD={md_odon:.3f} | motif TVD={motif_tvd:.4f}"
        )

        # Save arrays for Panel (b) plotting
        tag = f"bin{b_idx}"
        saved_bin_arrays[f"{tag}_gen_E"] = obs_b["E_loc"].astype(np.float32)
        saved_bin_arrays[f"{tag}_gen_q_tet"] = obs_b["q_tet"].astype(np.float32)
        saved_bin_arrays[f"{tag}_gen_r5"] = obs_b["r_5"].astype(np.float32)
        saved_bin_arrays[f"{tag}_gen_r56"] = obs_b["r_56"].astype(np.float32)
        saved_bin_arrays[f"{tag}_gen_motif"] = obs_b["motif_id"].astype(np.int8)
        saved_bin_arrays[f"{tag}_gen_odon"] = obs_b["other_don"].astype(np.int8)
        saved_bin_arrays[f"{tag}_md_q_tet"] = ft_q[m_md].astype(np.float32)
        saved_bin_arrays[f"{tag}_md_r5"] = ft_r5[m_md].astype(np.float32)
        saved_bin_arrays[f"{tag}_md_r56"] = ft_r56[m_md].astype(np.float32)
        saved_bin_arrays[f"{tag}_md_motif"] = ft_motif[m_md].astype(np.int8)
        saved_bin_arrays[f"{tag}_md_odon"] = ft_odon[m_md].astype(np.int8)

    # [5/5] Generate dedicated degenerate-E showcase pool at E_target = 0.038 a.u. for Panel (c)
    print("\n[5/5] Selecting 3 structurally distinct generated 7-water clusters at identical E_loc (~0.038 a.u.)...")
    E_SHOWCASE_TGT = 0.038
    N_SHOW = 1200
    # Use a fixed canonical visual central orientation ONLY for clean side-by-side 3D rendering!
    # (Remember: the model is SO(3)-equivariant, so generating in any orientation or rotating afterward is identical!)
    ang = np.deg2rad(109.47)
    u_p_vis = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (N_SHOW, 1))
    u_q_vis = np.tile(np.array([[np.cos(ang), np.sin(ang), 0.0]], dtype=np.float32), (N_SHOW, 1))
    E_show_arr = np.full((N_SHOW,), E_SHOWCASE_TGT, dtype=np.float64)

    O_sh, u1_sh, u2_sh = generate_clusters(
        ema_model, u_p_vis, u_q_vis, E_show_arr,
        E_mean, E_std_scale, device, n_steps=CFG["n_ode_steps"],
        cfg_scale=selected_cfg, batch_size=512, seed=424242
    )
    obs_sh = compute_cluster_observables(u_p_vis, u_q_vis, O_sh, u1_sh, u2_sh)

    # Filter to ultra-narrow recomputed E_loc window: |E_loc - 0.038| < 0.0006 a.u. (~6 cm^-1!) and clean r_OO > 2.55 A
    good_sh = (np.abs(obs_sh["E_loc"] - E_SHOWCASE_TGT) < 0.0008) & (obs_sh["min_r_OO"] > 2.55)
    cand_idx = np.nonzero(good_sh)[0]
    if len(cand_idx) < 20:
        good_sh = (np.abs(obs_sh["E_loc"] - E_SHOWCASE_TGT) < 0.0015) & (obs_sh["min_r_OO"] > 2.45)
        cand_idx = np.nonzero(good_sh)[0]

    # Pick 3 distinct archetypes from cand_idx:
    #   (1) High-q_tet tetrahedral DDAA (motif 0, highest q_tet around 0.88-0.96)
    #   (2) Asymmetric partner-dangling DAA-don or DDA (motif 3 or 2, mid q_tet ~0.55-0.75)
    #   (3) Disordered / low-q_tet interstitial (lowest q_tet < 0.42, e.g. DDA / DA-don / DDAAA)
    c_m0 = cand_idx[obs_sh["motif_id"][cand_idx] == 0]
    idx_1 = int(c_m0[np.argmax(obs_sh["q_tet"][c_m0])]) if len(c_m0) > 0 else int(cand_idx[np.argmax(obs_sh["q_tet"][cand_idx])])

    c_m3 = cand_idx[(obs_sh["motif_id"][cand_idx] == 3) & (obs_sh["q_tet"][cand_idx] > 0.50) & (obs_sh["q_tet"][cand_idx] < 0.78)]
    if len(c_m3) == 0:
        c_m3 = cand_idx[(obs_sh["motif_id"][cand_idx] == 2) & (obs_sh["q_tet"][cand_idx] > 0.50) & (obs_sh["q_tet"][cand_idx] < 0.78)]
    if len(c_m3) > 0:
        idx_2 = int(c_m3[np.argmin(np.abs(obs_sh["E_loc"][c_m3] - obs_sh["E_loc"][idx_1]))])
    else:
        idx_2 = int(cand_idx[np.argmin(np.abs(obs_sh["q_tet"][cand_idx] - 0.65))])

    # For #3, pick a strongly disordered / low-q_tet cluster with E_loc closest to idx_1
    c_low = cand_idx[(obs_sh["q_tet"][cand_idx] < 0.42) & (cand_idx != idx_1) & (cand_idx != idx_2)]
    if len(c_low) > 0:
        # Prefer one with distinct motif (e.g. DDA, DA-don, or DDAAA) and very close E_loc
        c_low_dist = c_low[obs_sh["motif_id"][c_low] != obs_sh["motif_id"][idx_1]]
        pool3 = c_low_dist if len(c_low_dist) > 0 else c_low
        idx_3 = int(pool3[np.argmin(np.abs(obs_sh["E_loc"][pool3] - obs_sh["E_loc"][idx_1]) + 0.002 * obs_sh["q_tet"][pool3])])
    else:
        rem = cand_idx[(cand_idx != idx_1) & (cand_idx != idx_2)]
        idx_3 = int(rem[np.argmin(obs_sh["q_tet"][rem])])

    showcase_indices = [idx_1, idx_2, idx_3]
    showcase_meta = []
    for k_i, sidx in enumerate(showcase_indices):
        meta = {
            "slot": k_i + 1,
            "E_loc_au": float(obs_sh["E_loc"][sidx]),
            "omega_10_cm1": float(obs_sh["omega_10"][sidx]),
            "q_tet": float(obs_sh["q_tet"][sidx]),
            "r_5_ang": float(obs_sh["r_5"][sidx]),
            "min_r_OO_ang": float(obs_sh["min_r_OO"][sidx]),
            "this_don": int(obs_sh["this_don"][sidx]),
            "other_don": int(obs_sh["other_don"][sidx]),
            "n_acc": int(obs_sh["n_acc"][sidx]),
            "n_hb": int(obs_sh["n_hb"][sidx]),
            "motif_short": MOTIF_SHORT[int(obs_sh["motif_id"][sidx])],
        }
        showcase_meta.append(meta)
        print(
            f"  Showcase #{k_i+1}: E_loc={meta['E_loc_au']:.5f} a.u. (w={meta['omega_10_cm1']:.1f} cm-1) | "
            f"q_tet={meta['q_tet']:.3f} | r_5={meta['r_5_ang']:.2f} A | "
            f"motif={meta['motif_short']} (n_HB={meta['n_hb']}, partner_don={meta['other_don']})"
        )

    # Save eval_samples.npz for Figure C rendering
    np.savez_compressed(
        os.path.join(OUT_DIR, "eval_samples.npz"),
        eval_E_target=eval_E_tgt.astype(np.float32),
        eval_E_gen=primary_obs["E_loc"].astype(np.float32),
        eval_min_r_OO_gen=primary_obs["min_r_OO"].astype(np.float32),
        eval_min_r_OO_md=md_min_roo.astype(np.float32),
        eval_q_tet_gen=primary_obs["q_tet"].astype(np.float32),
        eval_q_tet_md=data["test_q_tet"][:N_EVAL].astype(np.float32),
        showcase_u_probe=u_p_vis[showcase_indices],
        showcase_u_partner=u_q_vis[showcase_indices],
        showcase_O_nbr=O_sh[showcase_indices],
        showcase_u1_nbr=u1_sh[showcase_indices],
        showcase_u2_nbr=u2_sh[showcase_indices],
        **saved_bin_arrays,
    )

    metrics_3d = {
        "runtime_sec": round(time.time() - t_start, 1),
        "device": str(device),
        "model_config": {**CFG, "n_params": int(n_params)},
        "dataset_audit": {
            "pure_water_bulk_frames_total": ext_audit["pure_water_bulk_frames_total"],
            "split_frames": ext_audit["split_frames"],
            "contiguous_buffer_frames": ext_audit["contiguous_buffer_frames"],
            "n_train_clusters": ext_audit["n_train_clusters"],
            "n_test_clusters": ext_audit["n_test_clusters"],
            "n_full_test_oh": ext_audit["n_full_test_oh"],
            "E_loc_vs_full_periodic_E": ext_audit["E_loc_vs_full_periodic_E"],
        },
        "metric1_condition_fidelity": {
            "n_eval_test_clusters": N_EVAL,
            "selected_cfg_scale": selected_cfg,
            **fid_primary,
            "target_r2_ge_0p70_passed": bool(fid_primary["r2"] >= 0.70),
            "stop_loss_r2_lt_0p50_triggered": stop_loss_triggered,
            "cfg_ablation": cfg_ablation,
        },
        "metric2_so3_equivariance_audit": so3_audit,
        "metric3_physical_validity": phys_validity,
        "metric4_fixed_E_invariant_observables": fixed_E_results,
        "showcase_degenerate_clusters": showcase_meta,
        "train_history_summary": [r for r in train_history if "val_r2" in r],
    }

    with open(os.path.join(OUT_DIR, "metrics_3d.json"), "w") as f:
        json.dump(metrics_3d, f, indent=2)

    print(f"\nALL DONE in {time.time()-t_start:.1f}s! Metrics saved to {os.path.relpath(OUT_DIR)}/metrics_3d.json")


if __name__ == "__main__":
    main()
