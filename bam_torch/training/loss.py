import torch
import torch.distributed as dist
from typing import Any, Callable, Dict, List, Optional, Type, Union, Tuple
from e3nn.io import CartesianTensor
from bam_torch.utils.utils import apply_along_axis

_CARTESIAN_TENSOR_IJJI = CartesianTensor("ij=ji")


class RMSELoss(torch.nn.Module):
    def __init__(self, reduction="mean"):
        super(RMSELoss,self).__init__()
        self.mse = torch.nn.MSELoss(reduction=reduction)
        self.eps = 1e-7

    def forward(self,y,y_hat):
        return torch.sqrt(self.mse(y,y_hat) + self.eps)


def l2_regularization(params):
    wgt = torch.cat([p.view(-1) for p in params if p.requires_grad])
    return (wgt * wgt).mean()


def is_ddp_enabled():
    return dist.is_initialized() and dist.get_world_size() > 1


def reduce_loss(raw_loss: torch.Tensor, ddp: Optional[bool] = None) -> torch.Tensor:
    """
    Reduces an element-wise loss tensor.

    If ddp is True and distributed is initialized, the function computes:

        loss = (local_sum * world_size) / global_num_elements

    Otherwise, it returns the regular mean.
    """
    ddp = is_ddp_enabled() if ddp is None else ddp
    if ddp and dist.is_initialized():
        world_size = dist.get_world_size()
        n_local = raw_loss.numel()
        loss_sum = raw_loss.sum()
        total_samples = torch.tensor(
            n_local, device=raw_loss.device, dtype=raw_loss.dtype
        )
        dist.all_reduce(total_samples, op=dist.ReduceOp.SUM)
        return loss_sum * world_size / total_samples
    return raw_loss.mean()


class _TagAwareElementwiseLoss(torch.nn.Module):
    """Tag-aware wrapper around an elementwise loss, matching HuberLoss's
    interface: energies are normalized per atom when num_atoms is given
    (a per-graph atom-count vector); forces/stress are compared as-is.
    """

    def __init__(self, loss_fn: Callable, reduction: str = "mean"):
        super().__init__()
        self.loss_fn = loss_fn
        self.reduction = reduction

    def forward(
        self, pred, target, tag, num_atoms=None, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        if tag == "energy" and num_atoms is not None:
            pred = pred / num_atoms
            target = target / num_atoms
        raw = self.loss_fn(pred, target, reduction="none")
        if ddp:
            return reduce_loss(raw, ddp)
        if self.reduction == "sum":
            return raw.sum()
        return raw.mean()


class L1Loss(_TagAwareElementwiseLoss):
    def __init__(self, reduction: str = "mean"):
        super().__init__(torch.nn.functional.l1_loss, reduction)


class MSELoss(_TagAwareElementwiseLoss):
    def __init__(self, reduction: str = "mean"):
        super().__init__(torch.nn.functional.mse_loss, reduction)


# Per-target Huber deltas.
#
# One shared delta cannot suit all three targets: they live on different
# scales (energy ~1e-2 eV/atom, forces ~1e-1 eV/A, stress ~1e-2 eV/A^3), and
# delta is an absolute-error threshold. Set it far above a target's typical
# error and that whole term stays in the quadratic branch, so the Huber
# degenerates to plain MSE and its outlier robustness never engages; set it
# far below and the term is effectively L1. A single value therefore cannot
# put more than one target in the intended regime.
#
# Falls back to the shared `huber_delta`, so configs that do not set the
# per-target keys behave exactly as before.
HUBER_DELTA_KEYS = {
    'energy_loss': 'huber_delta_energy',
    'force_loss': 'huber_delta_force',
    'stress_loss': 'huber_delta_stress',
}


def resolve_huber_delta(
    loss_config: Dict[str, Any], loss_key: str, default: float = 0.01
) -> float:
    """Huber delta for one target.

    Precedence: `huber_delta_<target>` -> shared `huber_delta` -> `default`.
    The default also guards the case where neither key is present, which
    previously passed delta=None straight into torch's huber_loss.
    """
    specific = HUBER_DELTA_KEYS.get(loss_key)
    if specific is not None and loss_config.get(specific) is not None:
        return loss_config[specific]
    shared = loss_config.get('huber_delta')
    return default if shared is None else shared


class HuberLoss(torch.nn.Module):
    def __init__(self, huber_delta=0.01) -> None:
        super().__init__()
        # We store the huber_delta rather than a loss with fixed reduction.
        self.huber_delta = huber_delta

    def forward(
        self, pred, target, tag, num_atoms = None, ddp: Optional[bool] = None
    ) -> torch.Tensor:

        if tag == "energy":
            if ddp:
                loss_energy = torch.nn.functional.huber_loss(
                    pred / num_atoms,
                    target / num_atoms,
                    reduction="none",
                    delta=self.huber_delta,
                )
                # print(' pred["energy"]  : ', pred["energy"] )
                # print(' target["energy"] ', target["energy"] )
                loss_energy = reduce_loss(loss_energy, ddp)
            else:
                loss_energy = torch.nn.functional.huber_loss(
                    pred / num_atoms,
                    target / num_atoms,
                    reduction="mean",
                    delta=self.huber_delta,
                )
                # print(' pred["energy"]  : ', pred["energy"] )
                # print(' target["energy"] ', target["energy"] )
            total_loss = loss_energy

        if tag == "forces":
            if ddp:
                loss_forces = torch.nn.functional.huber_loss(
                    pred, target,
                    reduction="none",
                    delta=self.huber_delta
                )
                loss_forces = reduce_loss(loss_forces, ddp)
            else:
                loss_forces = torch.nn.functional.huber_loss(
                    pred, target,
                    reduction="mean",
                    delta=self.huber_delta
                )
                # print(' pred["forces"] : ', pred["forces"] )
                # print(' target["forces"] : ', target["forces"] )
            total_loss = loss_forces

        if tag == "stress":
            if ddp:
                loss_stress = torch.nn.functional.huber_loss(
                    pred, target,
                    reduction="none",
                    delta=self.huber_delta
                )
                loss_stress = reduce_loss(loss_stress, ddp)
            else:
                loss_stress = torch.nn.functional.huber_loss(
                    pred, target,
                    reduction="mean",
                    delta=self.huber_delta
                )
                # print(' pred["stress"] : ', pred["stress"] )
                # print(' target["stress"] : ', target["stress"] )
            total_loss = loss_stress

        return total_loss

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, stress_weight={self.stress_weight:.3f})"
        )


class NLLLoss(torch.nn.Module):
    def __init__(self, stirn_decouple: bool = False, energy_stirn_decouple: bool = False) -> None:
        super().__init__()
        # Stirn et al. 2023 faithful heteroscedastic decoupling; opt-in.
        # Separate flags per branch -- do not share one flag between them.
        self.stirn_decouple = stirn_decouple
        self.energy_stirn_decouple = energy_stirn_decouple

    def forward(
        self, preds, targets, tag='stress', ddp: Optional[bool] = None
    ) -> torch.Tensor:

        # Energy
        if tag == 'energy':
            prd_enr = preds['energy'].flatten()
            tgt_enr = targets['energy'].flatten()
            enr_var = preds['energy_var']

            diff_enr = (tgt_enr - prd_enr)
            sse_enr = diff_enr ** 2
            quad_diff_enr = diff_enr.detach() if self.energy_stirn_decouple else diff_enr
            energy_term = (torch.einsum('i,i->i', quad_diff_enr, quad_diff_enr) / enr_var).mean()
            energy_log_term = torch.log(enr_var).mean()

            loss_dict = {
                'loss_e': energy_term,
                'log_e' : energy_log_term,
                'enr_var': enr_var.mean(),
            }
            if self.energy_stirn_decouple:
                loss_dict['loss_e_sse'] = (0.5 * sse_enr).mean()

        # Forces
        if tag == 'forces' or tag == 'force':
            prd_frc = preds['forces']
            tgt_frc = targets['forces'] #.flatten()
            eps = 1e-3

            if preds.get('cov_s_raw') is not None:
                # ExpMatrix: Sigma = matrix_exp(S), S the Cartesian form of
                # the raw "1x0e+1x2e" output. SPD by construction, same as
                # Cholesky's L L^T -- reuses the same Cholesky-solve path.
                s_raw = preds['cov_s_raw']
                S = _CARTESIAN_TENSOR_IJJI.to_cartesian(s_raw)
                identity = torch.eye(3, device=S.device, dtype=S.dtype)
                frc_var_squared = torch.matrix_exp(S) + eps * identity
                frc_var_report = torch.diagonal(frc_var_squared, dim1=-2, dim2=-1).mean()
            else:
                frc_var = preds['forces_var']

                zero = torch.zeros_like(frc_var[:, 0])
                frc_var_mapped = torch.stack([
                    torch.stack([frc_var[:, 0], zero, zero], dim=-1),
                    torch.stack([frc_var[:, 5], frc_var[:, 1], zero], dim=-1),
                    torch.stack([frc_var[:, 4], frc_var[:, 3], frc_var[:, 2]], dim=-1),
                ], dim=-2)
                identity = torch.eye(3).to(frc_var.device)
                frc_var_squared = torch.einsum('bij,bkj->bik', frc_var_mapped, frc_var_mapped)
                frc_var_squared += eps * identity
                frc_var_report = frc_var.mean()

            diff_frc = (tgt_frc - prd_frc)
            # Plain SSE, live gradient to prd_frc -- drives the mean branch.
            sse_frc = (diff_frc ** 2).sum(dim=-1)
            quad_diff_frc = diff_frc.detach() if self.stirn_decouple else diff_frc
            chol = torch.linalg.cholesky(frc_var_squared)
            sol = torch.cholesky_solve(quad_diff_frc.unsqueeze(-1), chol, upper=False).squeeze(-1)
            force_term = torch.einsum('bi,bi->b', quad_diff_frc, sol).mean()
            force_log_term = 2 * torch.diagonal(chol, dim1=-2, dim2=-1).log().sum(dim=-1)
            force_log_term = force_log_term.mean()

            loss_dict = {
                'loss_f': force_term,
                'log_f' : force_log_term,
                'frc_var': frc_var_report,
            }
            if self.stirn_decouple:
                loss_dict['loss_f_sse'] = (0.5 * sse_frc).mean()

        # Stress
        if tag == 'stress':
            if type(preds) == dict:
                prd_sts = preds['stress'].flatten()
                tgt_sts = targets['stress'].flatten()
            else:
                prd_sts = preds
                tgt_sts = targets

            diff_sts = (tgt_sts - prd_sts)
            stress_term = torch.einsum('i,i->i', diff_sts, diff_sts).mean()

            loss_dict = {'loss_s': stress_term}

        return loss_dict
