"""
Fully connected and Convolutional B-cos network layers, from (Böhle et al., 2022, arXiv:2205.10268)
"""

import itertools
import math

import torch
import torch.nn.functional as F
from torch import nn


class BcosLinear(nn.Module):
    """One dense layer of the B-cos network with MaxOut"""

    def __init__(self, in_features, out_features, B=2.0, max_out=2, s=100.0, eps=1e-12):
        super().__init__()
        self.out_features, self.B, self.max_out, self.eps = (
            out_features,
            B,
            max_out,
            eps,
        )
        # output scale
        self.gamma = s / math.sqrt(in_features)

        # Weight matrix
        self.weight = nn.Parameter(torch.empty(out_features * max_out, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        # True -> layer is exactly linear in a
        self.detach_scale = False

    def forward(self, a):
        """Output is of shape (N, D)"""
        # rows to unit norm -> (N, out*max_out) = W_hat a
        W_hat = F.normalize(self.weight, dim=1)
        lin = a @ W_hat.T

        if self.B != 1:
            # cos(a, w_hat_k), as ||w_hat_k|| = 1 -> |cos|^(B-1)
            norm = a.norm(dim=1, keepdim=True).clamp_min(self.eps)  # ||a||
            cos = lin / norm
            scale = cos.abs().pow(self.B - 1)

            if self.detach_scale:
                scale = scale.detach()

            out = scale * lin
        else:
            out = lin

        # MaxOut over units of each neuron
        if self.max_out > 1:
            out = out.view(-1, self.out_features, self.max_out).max(-1).values

        return out * self.gamma


class BcosConv2d(nn.Module):
    """
    B-cos replacement for nn.Conv2d, with optional MaxOut units.
    """

    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1,
                 B=2.0, max_out=2, s=100.0, eps=1e-12):
        super().__init__()
        self.in_ch, self.out_ch = in_ch, out_ch
        self.k, self.stride, self.padding = kernel_size, stride, padding
        self.B, self.max_out, self.eps = B, max_out, eps

        self.gamma = s / math.sqrt(in_ch * kernel_size ** 2)
        self.weight = nn.Parameter(
            torch.empty(out_ch * max_out, in_ch, kernel_size, kernel_size))

        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        # If True, the dynamic factor |cos|^(B-1) is treated as a constant,
        # so the layer is exactly linear in x
        self.detach_scale = False

    def forward(self, x):

        # \hat{W}: every filter (over in_ch, kh, kw) rescaled to unit norm
        w = F.normalize(self.weight.flatten(1), dim=1).view_as(self.weight)

        # \hat{W} x  (a plain convolution with unit-norm filters)
        lin = F.conv2d(x, w, None, self.stride, self.padding)

        if self.B != 1:
            # ||x_patch|| for every receptive field: sum-pool of squared input
            # over channels and the k x k window, then sqrt.
            sq = x.pow(2).sum(1, keepdim=True)
            patch_sq = F.avg_pool2d(sq, self.k, self.stride, self.padding) * self.k ** 2
            norm = (patch_sq + self.eps).sqrt()

            cos = lin / norm                       # cos(x_patch, \hat{w}), since ||\hat{w}||=1
            scale = cos.abs().pow(self.B - 1)      # |cos|^(B-1)
            if self.detach_scale:
                scale = scale.detach()
            out = scale * lin
        else:
            out = lin                              # B=1 -> ordinary linear layer

        # MaxOut over the `max_out` B-cos units belonging to each channel
        if self.max_out > 1:
            n, _, h, wd = out.shape
            out = out.view(n, self.out_ch, self.max_out, h, wd).max(2).values

        return out * self.gamma


class BcosMLP(nn.Module):
    """dims = [input_dim_after_encoding, h_1, h_2 ... h_num_classes]."""

    def __init__(self, dims, B=2.0, max_out=2, s=100.0, temperature=1.0):
        super().__init__()
        self.layers = nn.Sequential(
            *[BcosLinear(i, o, B, max_out, s) for i, o in itertools.pairwise(dims)]
        )
        self.T = temperature

    def forward(self, x):
        return self.layers(x) / self.T


def encode(x):
    """x in [0,1], shape (N, D) -> (N, 2D) as [x, 1-x]"""
    return torch.cat([x, 1 - x], dim=1)


def set_detach_scale(model: nn.Module, flag):
    for m in model.modules():
        if isinstance(m, BcosLinear):
            m.detach_scale = flag


def bcos_loss(logits, y, num_classes, p0=0.1):
    b = math.log(p0 / (1 - p0))
    return F.binary_cross_entropy_with_logits(
        logits + b, F.one_hot(y, num_classes).float()
    )


def explain(model, x_enc, target):
    """Row [W_{1->L}(x)]_c and contributions W_row ⊙ x """
    was_training = model.training
    model.eval()
    set_detach_scale(model, True)
    x = x_enc.detach().clone().requires_grad_(True)
    sel = model(x).gather(1, target[:, None]).sum()
    (w_row,) = torch.autograd.grad(sel, x)
    set_detach_scale(model, False)
    model.train(was_training)
    return w_row, w_row * x_enc


def layer_matrix(layer, a):
    """
    One BcosLinear layer: returns its output and W~_j(a_j).

    W~_j(a) = diag(|cos(a, W_hat)|^(B-1)) W_hat, keeping, for each neuron,
    only the row of the MaxOut unit that wins for this input.
    Shapes: a (N, in) -> out (N, out), W_tilde (N, out, in).
    """
    W_hat = F.normalize(layer.weight, dim=1)  # (out*m, in)
    lin = a @ W_hat.T  # (N, out*m)
    cos = lin / a.norm(dim=1, keepdim=True).clamp_min(layer.eps)
    scale = cos.abs().pow(layer.B - 1)  # (N, out*m)

    n = a.shape[0]
    winner = (scale * lin).view(n, layer.out_features, layer.max_out).argmax(-1)
    rows = (
        winner + torch.arange(layer.out_features, device=a.device)[None] * layer.max_out
    )

    W_tilde = (
        layer.gamma * scale.gather(1, rows)[:, :, None] * W_hat[rows]
    )  # (N, out, in)
    out = (W_tilde @ a[:, :, None]).squeeze(-1)  # = layer(a)
    return out, W_tilde


@torch.no_grad()
def bcos_matrix(model, x):
    """W_{1->L}(x) = W~_L ... W~_2 W~_1.  Returns (N, C, D_in)."""
    a, W = x, None
    for layer in model.layers:
        a, Wj = layer_matrix(layer, a)
        W = Wj if W is None else Wj @ W  # left-multiply: later layers on the left
    return W / model.T
