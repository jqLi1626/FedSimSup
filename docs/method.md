# Method notes

FedSimSup keeps two parameter sets at every client:

| State | Stored by | Sent to server | Purpose |
| --- | --- | --- | --- |
| `s_i` (local supervisor) | client only | no | retains a view of the client's local distribution |
| `theta_i` (inter-learning model) | client and server | yes | shares useful information with other clients |

For a local batch, both models produce logits.  The supervised objective is

\[
  \mathcal{L}_i(s_i,\theta_i) =
  \frac{1}{|D_i|}\sum_{(x,y)\in D_i}
  \ell\big(q_{s_i}(x)+q_{\theta_i}(x), y\big).
\]

The update is deliberately alternating:

1. Freeze `theta_i` and update `s_i` for `tau_s` epochs.
2. Freeze the updated `s_i` and update `theta_i` for `tau_theta` epochs.

At the end of a round, a participating client keeps its updated `theta_i`.
For an inactive client `i`, the server applies

\[
 \theta_i^{t+1}=(1-\alpha_i^t)\theta_i^t+
 \alpha_i^t\sum_{j\in N(t)}
 \frac{s_{ij}}{\sum_{k\in N(t)}s_{ik}}\theta_j^t,
\]

where the similarity `s_ij` is the cosine similarity between local
label-proportion vectors.  The interpolation coefficient is

\[
 \alpha_i^t=\lambda_i^t\beta^t,\qquad
 \lambda_i^t=\frac{\sum_{j\in N(t)}m_j}
 {\sum_{j\in N(t)}m_j+K m_i}.
\]

Following Eq. (10) in the paper, the round schedule uses
`H = C T^gamma`, `beta=1` while `t < H`, and
`beta=(H/t)^2` afterwards.  The implementation falls back to a uniform peer
average when all similarities are zero, preventing a missing label histogram
from producing NaNs.

## Privacy boundary

The reference simulator passes only parameter arrays and label proportions to
the server.  Raw `x`/`y` batches and supervisor parameters stay in the client
process.  This is a simulation of the communication boundary, not a claim of
secure aggregation or differential privacy; add those mechanisms separately
for a deployment threat model.
