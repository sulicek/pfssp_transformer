from pathlib import Path

import torch

# names: <network>_<norm>_rl, network pfsnet20 (linear embedder, 20 machines) or pfsnetgen (any machine count),
# norm bn (batch norm) or ln (layer norm) in the encoder, all trained by reinforcement learning
from models.pfsnet20_bn_rl.model_impl import get_model as _get_pfsnet20_bn_rl
from models.pfsnet20_ln_rl.model_impl import get_model as _get_pfsnet20_ln_rl
from models.pfsnetgen_bn_rl.model_impl import get_model as _get_pfsnetgen_bn_rl
from models.pfsnetgen_ln_rl.model_impl import get_model as _get_pfsnetgen_ln_rl


def _instantiate_model(get_model_fn, name, device):
    model = get_model_fn().to(device)
    weights = torch.load(
        Path(__file__).resolve().parent / name / "model.pkl", map_location=device, weights_only=True
    )
    model.load_state_dict(weights["model_baseline"])
    return model


def pfsnet20_bn_rl_model(device):
    return _instantiate_model(_get_pfsnet20_bn_rl, "pfsnet20_bn_rl", device)


def pfsnet20_ln_rl_model(device):
    return _instantiate_model(_get_pfsnet20_ln_rl, "pfsnet20_ln_rl", device)


def pfsnetgen_bn_rl_model(device):
    return _instantiate_model(_get_pfsnetgen_bn_rl, "pfsnetgen_bn_rl", device)


def pfsnetgen_ln_rl_model(device):
    return _instantiate_model(_get_pfsnetgen_ln_rl, "pfsnetgen_ln_rl", device)


def improve_by_candidates(model, x_in: torch.Tensor, n_candidates, loss_fn, do_eval=True):
    bs = x_in.shape[0]

    # duplicate bs to samples and flatten to bs
    x = x_in.unsqueeze(0).repeat(n_candidates, 1, 1, 1)
    x = torch.flatten(x, 0, 1)

    # run the model on samples x bs
    if do_eval:
        model.eval()
    res, _ = model.forward(x, deterministic=False)

    # evaluate sample results
    res_l = loss_fn(x, None, res)

    # reshape back to samples, samples now on "1th" dimension
    res = res.reshape(n_candidates, res.shape[0] // n_candidates, *res.shape[1:]).permute(
        1, 0, 2
    )
    res_l = res_l.reshape(
        n_candidates, res_l.shape[0] // n_candidates, *res_l.shape[1:]
    ).permute(1, 0)

    # pick the best sample for each batch
    best_sample = torch.argmin(res_l, dim=1)

    # select the best samples
    bt = res[torch.arange(bs), best_sample]

    if do_eval:  # unset eval mode
        model.train()
    # second value: makespans of all candidates (bs x n_candidates), in the scale of x_in
    return bt, res_l
