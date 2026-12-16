# Ported from https://github.com/xbresson/TSP_Transformer

import torch
import torch.nn as nn


# x: bs nb_nodes, n_machines
def generate_random_valid_solution(x):
    bs = x.shape[0]
    nb_nodes = x.shape[1]
    tour_random = torch.stack(
        [torch.randperm(nb_nodes, device=x.device) for _ in range(bs)]
    )
    return tour_random


def compute_tour_length(x, buildover, tour):
    """
    Compute the length of a batch of tours
    Inputs : x of size (bsz, nb_nodes, 2) batch of tsp tour instances
             tour of size (bsz, nb_nodes) batch of sequences (node indices) of tsp tours
    Output : L of size (bsz,)             batch of lengths of each tsp tour
    """
    bsz = x.shape[0]
    n_jobs = x.shape[1]
    n_machines = x.shape[2]

    with torch.no_grad():
        history = []
        for m in range(n_machines):
            crnt_time = torch.zeros(bsz, device=x.device)
            last_jobs = torch.ones(bsz, dtype=torch.int64, device=x.device) * -1
            history.append([])
            for i in range(0, n_jobs):  # go through all elements of the ws permutation
                # offset the current time (wait for):
                if last_jobs[0] != -1:
                    from_sel = torch.zeros(
                        bsz, n_jobs, dtype=torch.float32, device=x.device
                    )
                    from_sel[torch.arange(bsz)] = (
                        buildover[torch.arange(bsz), m, last_jobs, :]
                        if buildover is not None
                        else torch.zeros(bsz, n_jobs, device=x.device)
                    )
                    to_sel = torch.zeros(bsz, dtype=torch.float32, device=x.device)
                    to_sel[torch.arange(bsz)] = from_sel[torch.arange(bsz), tour[:, i]]
                vmax_contents = [
                    history[m - 1][i]
                    if m != 0
                    else torch.zeros_like(crnt_time, device=x.device),
                    crnt_time + to_sel
                    if last_jobs[0] != -1
                    else torch.zeros_like(crnt_time, device=x.device),
                    crnt_time,
                ]

                crnt_time, _ = torch.max(
                    torch.stack(vmax_contents, dim=-1),
                    dim=-1,
                )

                # time when the current job ends
                end_time = torch.zeros_like(crnt_time, device=x.device)

                # out[i][j] = input[i][index[i][j]]
                index = tour[:, i].unsqueeze(1)
                end_time = crnt_time[:] + torch.gather(x[:, :, m], 1, index).squeeze()

                # set helper variables
                crnt_time = end_time
                last_jobs = tour[:, i]
                history[m].append(end_time.detach().clone())
    return crnt_time


###################
# Network definition
# Notation :
#            bsz : batch size
#            nb_nodes : number of nodes/cities
#            dim_emb : embedding/hidden dimension
#            nb_heads : nb of attention heads
#            dim_ff : feed-forward dimension
#            nb_layers : number of encoder/decoder layers
###################


class Transformer_encoder_net(nn.Module):
    """
    Encoder network based on self-attention transformer
    Inputs :
      h of size      (bsz, nb_nodes+1, dim_emb)    batch of input cities
    Outputs :
      h of size      (bsz, nb_nodes+1, dim_emb)    batch of encoded cities
      score of size  (bsz, nb_nodes+1, nb_nodes+1) batch of attention scores
    """

    def __init__(self, nb_layers, dim_emb, nb_heads, dim_ff, batchnorm):
        super(Transformer_encoder_net, self).__init__()
        assert dim_emb == nb_heads * (
            dim_emb // nb_heads
        )  # check if dim_emb is divisible by nb_heads
        self.MHA_layers = nn.ModuleList(
            [nn.MultiheadAttention(dim_emb, nb_heads) for _ in range(nb_layers)]
        )
        self.linear1_layers = nn.ModuleList(
            [nn.Linear(dim_emb, dim_ff) for _ in range(nb_layers)]
        )
        self.linear2_layers = nn.ModuleList(
            [nn.Linear(dim_ff, dim_emb) for _ in range(nb_layers)]
        )
        if batchnorm:
            self.norm1_layers = nn.ModuleList(
                [nn.BatchNorm1d(dim_emb) for _ in range(nb_layers)]
            )
            self.norm2_layers = nn.ModuleList(
                [nn.BatchNorm1d(dim_emb) for _ in range(nb_layers)]
            )
        else:
            self.norm1_layers = nn.ModuleList(
                [nn.LayerNorm(dim_emb) for _ in range(nb_layers)]
            )
            self.norm2_layers = nn.ModuleList(
                [nn.LayerNorm(dim_emb) for _ in range(nb_layers)]
            )
        self.nb_layers = nb_layers
        self.nb_heads = nb_heads
        self.batchnorm = batchnorm

    def forward(self, h):
        # PyTorch nn.MultiheadAttention requires input size (seq_len, bsz, dim_emb)
        h = h.transpose(0, 1)  # size(h)=(nb_nodes, bsz, dim_emb)
        # L layers
        for i in range(self.nb_layers):
            h_rc = h  # residual connection, size(h_rc)=(nb_nodes, bsz, dim_emb)
            h, score = self.MHA_layers[i](
                h, h, h
            )  # size(h)=(nb_nodes, bsz, dim_emb), size(score)=(bsz, nb_nodes, nb_nodes)
            # add residual connection
            h = h_rc + h  # size(h)=(nb_nodes, bsz, dim_emb)
            if self.batchnorm:
                # Pytorch nn.BatchNorm1d requires input size (bsz, dim, seq_len)
                h = h.permute(1, 2, 0).contiguous()  # size(h)=(bsz, dim_emb, nb_nodes)
                h = self.norm1_layers[i](h)  # size(h)=(bsz, dim_emb, nb_nodes)
                h = h.permute(2, 0, 1).contiguous()  # size(h)=(nb_nodes, bsz, dim_emb)
            else:
                h = self.norm1_layers[i](h)  # size(h)=(nb_nodes, bsz, dim_emb)
            # feedforward
            h_rc = h  # residual connection
            h = self.linear2_layers[i](torch.relu(self.linear1_layers[i](h)))
            h = h_rc + h  # size(h)=(nb_nodes, bsz, dim_emb)
            if self.batchnorm:
                h = h.permute(1, 2, 0).contiguous()  # size(h)=(bsz, dim_emb, nb_nodes)
                h = self.norm2_layers[i](h)  # size(h)=(bsz, dim_emb, nb_nodes)
                h = h.permute(2, 0, 1).contiguous()  # size(h)=(nb_nodes, bsz, dim_emb)
            else:
                h = self.norm2_layers[i](h)  # size(h)=(nb_nodes, bsz, dim_emb)
        # Transpose h
        h = h.transpose(0, 1)  # size(h)=(bsz, nb_nodes, dim_emb)
        return h, score


# the decoder is the same as in pfsnet20_ln_rl
from models.pfsnet20_ln_rl.model_impl import myMHA, AutoRegressiveDecoderLayer, Transformer_decoder_net  # noqa: E402


def generate_positional_encoding(d_model, max_len):
    """
    Create standard transformer PEs.
    Inputs :
      d_model is a scalar correspoding to the hidden dimension
      max_len is the maximum length of the sequence
    Output :
      pe of size (max_len, d_model), where d_model=dim_emb, max_len=1000
    """
    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2).float()
        * (-torch.log(torch.tensor(10000.0)) / d_model)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class TransformerJobEmbedder(nn.Module):
    def __init__(self, nb_heads, dim_emb, dim_ff, nb_layers):
        super(TransformerJobEmbedder, self).__init__()

        assert dim_emb == nb_heads * (
            dim_emb // nb_heads
        )  # check if dim_emb is divisible by nb_heads

        self.dim_emb = dim_emb
        self.dim_ff = dim_ff
        self.op_embed = nn.Linear(1, dim_emb)

        self.MHA_layers = nn.ModuleList(
            [nn.MultiheadAttention(dim_emb, nb_heads) for _ in range(nb_layers)]
        )
        self.linear1_layers = nn.ModuleList(
            [nn.Linear(dim_emb, dim_ff) for _ in range(nb_layers)]
        )
        self.linear2_layers = nn.ModuleList(
            [nn.Linear(dim_ff, dim_emb) for _ in range(nb_layers)]
        )

        self.norm1_layers = nn.ModuleList(
            [nn.BatchNorm1d(dim_emb) for _ in range(nb_layers)]
        )
        self.norm2_layers = nn.ModuleList(
            [nn.BatchNorm1d(dim_emb) for _ in range(nb_layers)]
        )

        self.final_K = nn.Linear(dim_emb, dim_emb)
        self.final_V = nn.Linear(dim_emb, dim_emb)
        self.final_q = nn.Parameter(torch.randn(dim_emb))
        self.final_linear = nn.Linear(dim_emb, dim_emb)
        # not saved in the weights, built once and moved along with .to(device)
        self.register_buffer("pe", generate_positional_encoding(dim_emb, 500), persistent=False)

        self.nb_layers = nb_layers
        self.nb_heads = nb_heads

    def forward(self, x):
        h = x  # [bs, n, m]
        n = h.shape[1]
        bs = x.shape[0]

        # explode jobs into batch dimension
        tmp = h.reshape([bs * n, -1])  # [bs * n, m]

        # create dimension out of the machine * job to embed
        tmp = tmp.unsqueeze(2)  # [bs * n, m, 1]
        tmp = self.op_embed(tmp)  # [bs * n, m, emb]

        # add PE
        tmp = tmp + self.pe[: tmp.shape[1]]

        tmp = self.apply_transformer(tmp)  # [bs * n, m, emb]
        # final query
        K = self.final_K(tmp)
        V = self.final_V(tmp)
        attn_weights = (
            torch.bmm(self.final_q.expand(bs * n, 1, -1), K.transpose(1, 2))
            / self.final_q.size(-1) ** 0.5
        )
        attn_out = torch.bmm(attn_weights, V).squeeze(1)  # [bs * n, emb]
        res = attn_out
        attn_out = res + self.final_linear(attn_out)

        out = attn_out.reshape([bs, n, -1])  # [bs, n, emb]
        return out

    def apply_transformer(self, x):
        h = x.transpose(0, 1)  # [n, bs, emb]
        # L layers
        for i in range(self.nb_layers):
            h_rc = h  # residual connection, size(h_rc)=(nb_nodes, bsz, dim_emb)
            h, _ = self.MHA_layers[i](
                h, h, h
            )  # size(h)=(nb_nodes, bsz, dim_emb), size(score)=(bsz, nb_nodes, nb_nodes)
            # add residual connection
            h = h_rc + h  # size(h)=(nb_nodes, bsz, dim_emb)

            # Pytorch nn.BatchNorm1d requires input size (bsz, dim, seq_len)
            h = h.permute(1, 2, 0).contiguous()  # size(h)=(bsz, dim_emb, nb_nodes)
            h = self.norm1_layers[i](h)  # size(h)=(bsz, dim_emb, nb_nodes)
            h = h.permute(2, 0, 1).contiguous()  # size(h)=(nb_nodes, bsz, dim_emb)

            # feedforward
            h_rc = h  # residual connection
            h = self.linear2_layers[i](torch.relu(self.linear1_layers[i](h)))
            h = h_rc + h  # size(h)=(nb_nodes, bsz, dim_emb)

            h = h.permute(1, 2, 0).contiguous()  # size(h)=(bsz, dim_emb, nb_nodes)
            h = self.norm2_layers[i](h)  # size(h)=(bsz, dim_emb, nb_nodes)
            h = h.permute(2, 0, 1).contiguous()  # size(h)=(nb_nodes, bsz, dim_emb)

        # Transpose h
        h = h.transpose(0, 1)  # size(h)=(bsz, nb_nodes, dim_emb)
        return h


class TSP_net(nn.Module):
    """
    The TSP network is composed of two steps :
      Step 1. Encoder step : Take a set of 2D points representing a fully connected graph
                             and encode the set with self-transformer.
      Step 2. Decoder step : Build the TSP tour recursively/autoregressively,
                             i.e. one node at a time, with a self-transformer and query-transformer.
    Inputs :
      x of size (bsz, nb_nodes, dim_emb) Euclidian coordinates of the nodes/cities
      deterministic is a boolean : If True the salesman will chose the city with highest probability.
                                   If False the salesman will chose the city with Bernouilli sampling.
    Outputs :
      tours of size (bsz, nb_nodes) : batch of tours, i.e. sequences of ordered cities
                                      tours[b,t] contains the idx of the city visited at step t in batch b
      sumLogProbOfActions of size (bsz,) : batch of sum_t log prob( pi_t | pi_(t-1),...,pi_0 )
    """

    def __init__(
        self,
        dim_input_nodes,
        dim_emb,
        dim_ff,
        nb_layers_encoder,
        nb_layers_decoder,
        nb_heads,
        max_len_PE,
        batchnorm=True,
    ):
        super(TSP_net, self).__init__()

        self.dim_emb = dim_emb
        self.input_emb = nn.Linear(dim_input_nodes, dim_emb)

        # job embedder
        self.transformer_job_embedder = TransformerJobEmbedder(2, 64, 256, 3)
        self.post_tjob_embedder = nn.Linear(64, dim_emb)

        # encoder layer
        self.encoder = Transformer_encoder_net(
            nb_layers_encoder, dim_emb, nb_heads, dim_ff, batchnorm
        )

        # vector to start decoding
        self.start_placeholder = nn.Parameter(torch.randn(dim_emb))

        # decoder layer
        self.decoder = Transformer_decoder_net(dim_emb, nb_heads, nb_layers_decoder)
        self.WK_att_decoder = nn.Linear(dim_emb, nb_layers_decoder * dim_emb)
        self.WV_att_decoder = nn.Linear(dim_emb, nb_layers_decoder * dim_emb)
        self.PE = generate_positional_encoding(dim_emb, max_len_PE)

    def forward(self, x, deterministic=False):
        # some parameters
        bsz = x.shape[0]
        nb_nodes = x.shape[1]
        zero_to_bsz = torch.arange(bsz, device=x.device)  # [0,1,...,bsz-1]

        # linear embeddding
        # h = self.input_emb(x)
        h = self.transformer_job_embedder(x)
        h = self.post_tjob_embedder(h)

        # concat the nodes and the input placeholder that starts the decoding
        h = torch.cat(
            [h, self.start_placeholder.repeat(bsz, 1, 1)], dim=1
        )  # size(start_placeholder)=(bsz, nb_nodes+1, dim_emb)

        # encoder layer
        h_encoder, _ = self.encoder(h)  # size(h)=(bsz, nb_nodes+1, dim_emb)

        # list that will contain Long tensors of shape (bsz,) that gives the idx of the cities chosen at time t
        tours = []

        # list that will contain Float tensors of shape (bsz,) that gives the neg log probs of the choices made at time t
        sumLogProbOfActions = []

        # key and value for decoder
        K_att_decoder, V_att_decoder = self.decoder.split_keys_values(
            self.WK_att_decoder(h_encoder), self.WV_att_decoder(h_encoder)
        )  # per decoder layer, split into heads

        # input placeholder that starts the decoding
        self.PE = self.PE.to(x.device)
        idx_start_placeholder = torch.Tensor([nb_nodes]).long().repeat(bsz).to(x.device)
        h_start = h_encoder[zero_to_bsz, idx_start_placeholder, :] + self.PE[0].repeat(
            bsz, 1
        )  # size(h_start)=(bsz, dim_emb)

        # initialize mask of visited cities
        mask_visited_nodes = torch.zeros(
            bsz, nb_nodes + 1, device=x.device
        ).bool()  # False
        mask_visited_nodes[zero_to_bsz, idx_start_placeholder] = True

        # clear key and val stored in the decoder
        self.decoder.reset_selfatt_keys_values()

        # construct tour recursively
        h_t = h_start
        for t in range(nb_nodes):
            # compute probability over the next node in the tour
            prob_next_node = self.decoder(
                h_t, K_att_decoder, V_att_decoder, mask_visited_nodes
            )  # size(prob_next_node)=(bsz, nb_nodes+1)

            # choose node with highest probability or sample with Bernouilli
            if deterministic:
                idx = torch.argmax(prob_next_node, dim=1)  # size(query)=(bsz,)
            else:
                # multinomial skips Categorical's argument check, which waits on the GPU every step
                idx = torch.multinomial(prob_next_node, 1).squeeze(1)  # size(query)=(bsz,)

            # compute logprobs of the action items in the list sumLogProbOfActions
            # only needed for training, so skipped under torch.no_grad()
            if torch.is_grad_enabled():
                ProbOfChoices = prob_next_node[zero_to_bsz, idx]
                sumLogProbOfActions.append(torch.log(ProbOfChoices))  # size(query)=(bsz,)

            # update embedding of the current visited node
            h_t = h_encoder[zero_to_bsz, idx, :]  # size(h_start)=(bsz, dim_emb)
            h_t = h_t + self.PE[t + 1].expand(bsz, self.dim_emb)

            # update tour
            tours.append(idx)

            # update masks with visited nodes
            mask_visited_nodes = mask_visited_nodes.clone()
            mask_visited_nodes[zero_to_bsz, idx] = True

        # logprob_of_choices = sum_t log prob( pi_t | pi_(t-1),...,pi_0 )
        # size(sumLogProbOfActions)=(bsz,), None under torch.no_grad()
        sumLogProbOfActions = (
            torch.stack(sumLogProbOfActions, dim=1).sum(dim=1)
            if sumLogProbOfActions
            else None
        )

        # convert the list of nodes into a tensor of shape (bsz,num_cities)
        tours = torch.stack(tours, dim=1)  # size(col_index)=(bsz, nb_nodes)

        return tours, sumLogProbOfActions


# Returns an instance of the model
def get_model():
    N_MACHINES = 20
    dim_emb = 256
    dim_ff = 512
    dim_input_nodes = N_MACHINES  # we set n machines to be the space of the jobs
    nb_layers_encoder = 6
    nb_layers_decoder = 3
    nb_heads = 8
    max_len_PE = 1000

    return TSP_net(
        dim_input_nodes,
        dim_emb,
        dim_ff,
        nb_layers_encoder,
        nb_layers_decoder,
        nb_heads,
        max_len_PE,
    )
