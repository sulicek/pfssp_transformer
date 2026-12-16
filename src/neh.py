import torch


def completion_heads(p):
    """
    Completion times e[i,m] = max(e[i-1,m], e[i,m-1]) + p[i,m] of a fixed sequence.
    p of size (bsz, k, n_machines), processing times in sequence order.
    Loops over machines, each column is a running maximum over the jobs.
    """
    col = torch.zeros_like(p[:, :, 0])
    cols = []
    for m in range(p.shape[2]):
        S = p[:, :, m].cumsum(dim=1)
        col = torch.cummax(col - (S - p[:, :, m]), dim=1).values + S
        cols.append(col)
    return torch.stack(cols, dim=2)


def insert_best(x, seq, job):
    """
    Insert job into the partial sequence at the position with the lowest makespan,
    first such position on ties (as in NEH).
    x of size (bsz, n_jobs, n_machines), seq of size (bsz, k), job of size (bsz,)
    Returns the new sequence of size (bsz, k+1).
    """
    bsz, k = seq.shape
    n_machines = x.shape[2]
    if k == 0:
        return job[:, None]
    p_seq = torch.gather(x, 1, seq.unsqueeze(2).expand(-1, -1, n_machines))
    # tails are the heads of the sequence reversed in both jobs and machines, so do both in one loop
    both = completion_heads(torch.cat([p_seq, p_seq.flip(1, 2)], dim=0))
    e, q = both[:bsz], both[bsz:].flip(1, 2)
    zeros = torch.zeros_like(e[:, :1])
    e_before = torch.cat([zeros, e], dim=1)  # heads of the job before each position, (bsz, k+1, m)
    q_after = torch.cat([q, zeros], dim=1)  # tails of the job after each position, (bsz, k+1, m)

    # completion times of the inserted job at every position, again as a running maximum
    p_job = torch.gather(x, 1, job.view(bsz, 1, 1).expand(-1, 1, n_machines))  # (bsz, 1, m)
    S = p_job.cumsum(dim=2)
    f = torch.cummax(e_before - (S - p_job), dim=2).values + S
    pos = (f + q_after).max(dim=2).values.argmin(dim=1)  # (bsz,), argmin returns the first minimum

    ar = torch.arange(k + 1, device=seq.device)
    src = (ar - (ar > pos[:, None]).long()).clamp(max=k - 1)
    new = torch.gather(seq, 1, src)
    return torch.where(ar == pos[:, None], job[:, None], new)


def neh_from_order(x, order, swap_first_two=True):
    """
    NEH insertion for a batch of given job orders, size (bsz, n_jobs). Returns sequences.
    swap_first_two: True is standard NEH, which tries both orders of the first two jobs,
    False keeps them as given, like the NEH of PFSS-IL (https://github.com/lokali/PFSS-IL)
    """
    with torch.no_grad():
        seq = order[:, : 0 if swap_first_two else 2]
        for t in range(seq.shape[1], order.shape[1]):
            seq = insert_best(x, seq, order[:, t])
    return seq


# x: (bs, nb_nodes, n_machines), whole batch at once with Taillard's acceleration
# swap_first_two=True is standard NEH, False is the variant of PFSS-IL (https://github.com/lokali/PFSS-IL)
def run_neh_fast(x, swap_first_two=True):
    # longest total processing time first, ties in index order
    order = x.sum(dim=2).argsort(dim=1, descending=True, stable=True)
    return neh_from_order(x, order, swap_first_two)
