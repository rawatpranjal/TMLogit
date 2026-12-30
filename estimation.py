"""One optimizer for all six models. Only complete observed panels enter fit()."""

import copy
import math

import torch

from likelihood import PanelLogit, differences, grid, panel_logprob
from simulation import COMMON_SEED, SEED, swapped
from transformer import prepare

BATCH = 256
RECOVERY = [7] * 21 + [13] * 5 + [19] * 2
COMPARISON = [7] * 20 + [13] * 4


def inputs(x):
    return prepare(x.keys, x.values, x.queries), differences(
        torch.from_numpy(x.menus), torch.from_numpy(x.choices)
    )


def fit(model, train, *, comparison=False):
    """Fit one model from scratch. Retain epoch 21 only for the recovery diagnostic."""
    mixed = issubclass(model, PanelLogit)
    n, occasions = train.choices.shape
    if mixed:
        history, diff = inputs(train)
    else:
        history = prepare(*train[:3])
        menus = torch.from_numpy(train.menus)
        choices = torch.from_numpy(train.choices)
    if comparison:
        seed, orders, floor = COMMON_SEED, COMPARISON, 0.001
    else:
        seed, orders, floor = SEED, RECOVERY, 0.00025
    torch.manual_seed(seed + 11)
    net = model()
    rng = torch.Generator().manual_seed(seed + 17)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.025)
    early = None
    for epoch, order in enumerate(orders, 1):
        if mixed:
            rule = grid(order, diff)
        total = 0.0
        for j, idx in enumerate(torch.randperm(n, generator=rng).split(BATCH)):
            phase = (epoch - 1 + j * BATCH / n) / len(orders)
            lr = floor + (0.025 - floor) / 2 * (1 + math.cos(math.pi * phase))
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            h = history.take(idx)
            if mixed:
                panel = panel_logprob(diff[idx], *net(h, rule))
            else:
                panel = net(h, menus[idx], choices[idx])
            loss = -panel.mean() / occasions
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            total += loss.item() * len(idx)
        print(
            f"{model.family:8} epoch {epoch:2}  online loss {total / n:.6f}"
            f"  price {net.price.item():.5f}",
            flush=True,
        )
        if mixed and not comparison and epoch == 21:
            early = copy.deepcopy(net).eval()

    # Fix labels once per fitted model, without inspecting test data or true labels.
    if mixed and not comparison:
        calibration = history.take(slice(1024))
        for fitted in (early, net):
            with torch.no_grad():
                centers = fitted.distribution(calibration)[1]
                fitted.order = centers[:, :, 0].mean(0).argsort()
    return net.eval(), early


@torch.no_grad()
def predict(net, x, early=None):
    """Export the distribution for each history for independent NumPy scoring."""
    h, diff = inputs(x)
    data = {}
    for fitted, suffix in [(net, ""), (early, "_early")]:
        if fitted is None:
            continue
        data["price" + suffix] = fitted.price.item()
        order = fitted.order if early is not None else slice(None)
        if early is not None:
            data["order" + suffix] = order.numpy()
        histories = [(suffix, h)]
        if fitted is net:
            for j, tag in enumerate(("_a", "_b")):
                other, _ = swapped(x, j)
                histories.append((tag, prepare(*other[:3])))
        for tag, history in histories:
            lw, mu, sd, a = fitted.distribution(history)
            rho = a / torch.sqrt(1 + a * a)
            data["weight" + tag] = lw.double().softmax(1)[:, order].numpy()
            data["mean" + tag] = mu[:, order].numpy()
            data["sd" + tag] = sd[:, order].numpy()
            data["rho" + tag] = rho.expand_as(lw)[:, order].numpy()

    # The NumPy evaluator checks these log probabilities on the same grid.
    rule = grid(RECOVERY[-1] if early is not None else COMPARISON[-1], diff)
    panels = []
    for i in range(0, len(diff), BATCH):
        batch = slice(i, i + BATCH)
        panels.append(panel_logprob(diff[batch], *net(h.take(batch), rule)))
    data["ll"] = torch.cat(panels).numpy()
    return data
