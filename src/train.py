import torch
import torch.nn as nn
import tqdm
from torch.utils.data import DataLoader

from src.information import Regularizer
from src.sampler import ReplaySampler


def cd_loss(e_real: torch.Tensor, e_fake: torch.Tensor, energy_regularization=0.05, return_components=False):

    cd   = e_real.mean() - e_fake.mean()
    reg  = energy_regularization * (e_real.pow(2).mean() + e_fake.pow(2).mean())

    total = cd + reg

    if return_components:
        return total, cd, reg
    return total

def head_correlation_penalty(H: torch.Tensor):
    H = H.reshape(H.shape[0], -1)

    if H.shape[0] < 2 or H.shape[1] < 2:
        return torch.tensor(0.0, device=H.device)

    H = H - H.mean(dim=0, keepdim=True)
    H = H / (H.std(dim=0, keepdim=True) + 1e-8)
    corr = H.T @ H / (H.shape[0] - 1)
    corr = corr - torch.eye(corr.size(0), device=corr.device)
    return corr.pow(2).mean()

def total_correlation_TC(head_outputs: torch.Tensor, tc_estimator: Regularizer):
    tc = tc_estimator.reg(head_outputs)
    return tc


def train_one_epoch(
    model: nn.Module,
    sampler: ReplaySampler,
    train_loader: DataLoader,

    optimizer,
    sampler_steps: int,
    sampler_step_size: float,
    sampler_noise_std: float,
    sampler_grad_clip: float,
    energy_reg: float,
    tc_regularizations,

    head_reg: Regularizer | None,
    tc_n_steps: int = 5,
    clip_gradient: bool = False,
    train_noise: float | None = None,
    verbose: bool = False,
    progress: bool = False,

    device: torch.device = torch.device("cpu"),
):

    running_loss = 0.0
    running_cd = 0.0
    running_reg = 0.0
    running_corr = 0.0
    running_e_real = 0.0
    running_e_fake = 0.0

    l_running_loss = []
    l_running_cd = []
    l_running_reg = []
    l_running_corr = []
    l_running_e_real = []
    l_running_e_fake = []

    loopwrapper = (lambda x: x) if not progress else (lambda x: tqdm.tqdm(x))

    for x_real, _ in loopwrapper(train_loader):
        x_real = x_real.to(device)

        if train_noise is not None:
            small_noise = torch.randn_like(x_real) * train_noise
            x_real.add_(small_noise).clamp_(min=-1.0, max=1.0)

        x_neg = sampler.sample(
            batch_size=x_real.size(0),
            steps=sampler_steps,
            step_size=sampler_step_size,
            noise_std=sampler_noise_std,
            grad_clip=sampler_grad_clip,
        )

        e_fake, h_fake = model(x_neg)
        e_real, h_real = model(x_real)
        samples = torch.cat((h_real, h_fake))

        loss, cd, reg = cd_loss(
            e_fake=e_fake,
            e_real=e_real,
            energy_regularization=energy_reg,
            return_components=True,
        )

        corr = torch.tensor(0)

        if head_reg is not None:
            corr = tc_regularizations * total_correlation_TC(
                head_outputs=samples, tc_estimator=head_reg
            )
            loss += corr

        running_loss += loss.item()
        running_cd += cd.item()
        running_reg += reg.item()
        running_corr += corr.item()
        running_e_real += e_real.mean().item()
        running_e_fake += e_fake.mean().item()

        l_running_loss.append(loss.item())
        l_running_cd.append(cd.item())
        l_running_reg.append(reg.item())
        l_running_corr.append(corr.item())
        l_running_e_real.append(e_real.mean().item())
        l_running_e_fake.append(e_fake.mean().item())

        # Update the model
        optimizer.zero_grad()
        loss.backward()
        if clip_gradient:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if head_reg is not None:
            e_fake, h_fake = model(x_neg)
            e_real, h_real = model(x_real)
            samples = torch.cat((h_real.detach(), h_fake.detach()))

            for _ in range(tc_n_steps):
                head_reg.train_step(samples)

    n = len(train_loader)

    traininfo = {
        "e_loss": running_loss / n,
        "e_cd": running_cd / n,
        "e_reg": running_reg / n,
        "e_corr": running_corr / n,
        "e_e_real": running_e_real / n,
        "e_e_fake": running_e_fake / n,
        "l_loss": l_running_loss,
        "l_cd": l_running_cd,
        "l_reg": l_running_reg,
        "l_corr": l_running_corr,
        "l_e_real": l_running_e_real,
        "l_e_fake": l_running_e_fake,
    }

    if verbose:
        print(f"  CD:     {running_cd / n:.4f}")
        print(f"  Reg:    {running_reg / n:.4f}")
        print(f"  Corr:   {running_corr / n:.4f}")
        print(f"  E_real: {running_e_real / n:.4f}")
        print(f"  E_fake: {running_e_fake / n:.4f}")
        print(f"  Gap:    {(running_e_real - running_e_fake) / n:.4f}")

    return running_loss / n, traininfo
