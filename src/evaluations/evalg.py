import time
import warnings
from types import SimpleNamespace as sn

import torch
from tools import (
    expand_machines,
    flowshop_lb_askin_standridge,
    get_project_root_dir,
    load_test_cases,
    save_test_case_results,
)

warnings.filterwarnings("ignore", category=UserWarning)

cpu_device = torch.device("cpu")

device = torch.device("cpu")
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"Gpu device: {device}")


from models.repository import (
    pfsnet20_bn_rl_model,
    pfsnet20_ln_rl_model,
    pfsnetgen_bn_rl_model,
    pfsnetgen_ln_rl_model,
    improve_by_candidates,
)
from neh import run_neh_fast
from pfs_net import compute_tour_length as compute_tour_length_pfs
from pfs_net import generate_random_valid_solution

pfsnet20_bn_rl = pfsnet20_bn_rl_model(device)
pfsnet20_ln_rl = pfsnet20_ln_rl_model(device)
pfsnetgen_bn_rl = pfsnetgen_bn_rl_model(device)
pfsnetgen_ln_rl = pfsnetgen_ln_rl_model(device)

manual_offset = 0
cand = None  # candidate makespans of the last neural model run, stored by announce


def benchmark(msg=""):
    global stamp
    # the model code does not force the CPU to wait for the GPU, so wait here
    # or the clock stops before the queued GPU work is done
    if device.type == "cuda":
        torch.cuda.synchronize()
    if msg == "":
        stamp = time.perf_counter()
    else:
        passed = time.perf_counter() - stamp
        print(f"{msg}:{passed:.2f}")
        return passed


def announce(name: str, data: torch.Tensor):
    # saved: makespan, tour and run time, for the neural models also the makespans of all candidates (l_candidates)
    global cand
    res = sn()
    res.l = l.clone()
    res.tour = t
    res.times = times
    if cand is not None:
        # the models get x / 100, so their candidate makespans are scaled back
        res.l_candidates = (cand * 100).to(cpu_device)
        cand = None
    setattr(result, name, res)

    print(f"{name}: {l.mean():.2f}")
    print(f" l:{l}")
    print(f" times: {times}")


def run_model(name, model, x, n_machines=None, do_eval=True):
    """Best of info.nn_samples sampled tours. n_machines pads x for the models with a fixed machine count.
    do_eval=False is the AT variant: batch norm uses the statistics of the current sequence."""
    global t, l, times, cand
    with torch.no_grad():
        x_e = x.to(device)
        if n_machines:
            x_e = expand_machines(x_e, n_machines)
        benchmark()
        t, cand = improve_by_candidates(
            model, x_e / 100, info.nn_samples, compute_tour_length_pfs, do_eval=do_eval
        )
        times = benchmark("model run")

        benchmark()
        l = compute_tour_length_pfs(x_e, None, t)
        benchmark("tour length")

        t = t.to(cpu_device)
        l = l.to(cpu_device)
        announce(name, x.clone())


for dataset in ["taillard", "VRF_large"]:
    # same seed for each dataset, so its results do not depend on the other one
    torch.manual_seed(0)
    info = sn()
    info.nn_samples = 64
    info.name = dataset
    results = []
    test_cases = load_test_cases(dataset, cpu_device)
    print(f"dataset: {dataset}, nn_samples: {info.nn_samples}")

    # the order of the runs fixes the random samples each model draws, keep it to reproduce the stored results
    for i, x in enumerate(test_cases[manual_offset:]):
        i += manual_offset
        result = sn()
        print(x.shape)

        run_model("pfsnetgen_ln_rl", pfsnetgen_ln_rl, x)
        run_model("pfsnetgen_bn_rl", pfsnetgen_bn_rl, x)
        run_model("pfsnetgen_bn_rl_at", pfsnetgen_bn_rl, x, do_eval=False)
        # running in training mode updates the batch norm running statistics, reload the weights
        pfsnetgen_bn_rl = pfsnetgen_bn_rl_model(device)

        if x.shape[2] <= 20:
            run_model("pfsnet20_bn_rl", pfsnet20_bn_rl, x, 20)
            run_model("pfsnet20_bn_rl_at", pfsnet20_bn_rl, x, 20, do_eval=False)
            pfsnet20_bn_rl = pfsnet20_bn_rl_model(device)
            run_model("pfsnet20_ln_rl", pfsnet20_ln_rl, x, 20)

        # lowerbound
        benchmark()
        t = generate_random_valid_solution(x, 1)
        l = flowshop_lb_askin_standridge(x)
        times = benchmark("lowerbound run")
        benchmark()
        # perform mean across the random samples for consistency
        # NOTE: this assumes the batch size is 1!
        l = l.mean()
        benchmark("tour length")
        announce("lowerbound", x.clone())

        # neh_pfssil: the NEH variant of PFSS-IL, https://github.com/lokali/PFSS-IL (first two jobs not swapped),
        # accelerated (Taillard), on the CPU
        # rounded, the saved integer times carry float error that would break ties at random
        benchmark()
        t = run_neh_fast(x.round(), swap_first_two=False)
        times = benchmark("neh_pfssil run")
        benchmark()
        l = compute_tour_length_pfs(x, None, t)
        benchmark("tour length")
        announce("neh_pfssil", x.clone())

        results.append(result)
        save_test_case_results(
            test_cases,
            results,
            info,
            f"evalg{info.nn_samples}_{info.name}",
        )
