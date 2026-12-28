"""
Direct Preference Optimization (DPO) from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - log_softmax
import numpy as np
from numpy.typing import NDArray


def log_softmax(logits: NDArray, axis: int = -1):
    '''convert logits into numerically stable log-probabilities along axis'''

    z = logits - np.max(logits, axis, keepdims=True)
    return z - np.log(np.sum(np.exp(z), axis, keepdims=True))

# Step 2 - softmax
def softmax(logits: NDArray, axis: int = -1):
    '''Convert an array of logits into a probability distribution along a given axis'''

    z = np.exp(logits - np.max(logits, axis, keepdims=True))
    return z / np.sum(z, axis, keepdims=True)

# Step 3 - gather_token_logprobs
def gather_token_logprobs(log_probs: NDArray, token_ids: NDArray):
    '''Extract the log-probability of each observed token from a full vocab log-prob tensor...'''

    B, T = token_ids.shape
    return log_probs[np.arange(B)[:, None], np.arange(T)[None, :], token_ids]

# Step 4 - masked_sequence_logprob
def masked_sequence_logprob(token_logprobs: NDArray, mask: NDArray):
    '''Sum per-token log-probabilities under a binary mask to obtain a single sequence log-probability per example.'''

    return np.sum(token_logprobs * mask, axis=-1)

# Step 5 - init_policy_params
from numpy.random import Generator


def init_policy_params(vocab_size: int, d_model: int, rng: Generator | None = None):
    '''Initialize the policy language-model parameters with small random values'''

    if rng is None:
        rng = np.random.default_rng()
    return {
        'embed': rng.normal(loc=0.0, scale=0.02, size=(vocab_size, d_model)),
        'W_out': rng.normal(loc=0.0, scale=0.02, size=(d_model, vocab_size)),
        'b_out': np.zeros(vocab_size),
    }

# Step 6 - policy_token_logits
def policy_token_logits(params: dict[str, NDArray], token_ids: NDArray):
    '''Compute next-token logits for every position from policy params and token ids.'''

    return params['embed'][token_ids] @ params['W_out'] + params['b_out']

# Step 7 - policy_sequence_logprob
def policy_sequence_logprob(params: dict[str, NDArray], token_ids: NDArray, mask: NDArray):
    '''Compute the total masked sequence log-probability under the current policy...'''

    logits = policy_token_logits(params, token_ids)
    log_probs = log_softmax(logits)
    token_logprobs = gather_token_logprobs(log_probs, token_ids)
    return masked_sequence_logprob(token_logprobs, mask)

# Step 8 - sequence_logprob_grad
def sequence_logprob_grad(params: dict[str, NDArray], token_ids: NDArray, mask: NDArray):
    '''Compute gradients of the summed sequence log-probability w.r.t. params'''

    B, T = token_ids.shape

    logits = policy_token_logits(params, token_ids)
    probs = softmax(logits)

    d_logits = -probs
    d_logits[np.arange(B)[:, None], np.arange(T)[None, :], token_ids] += 1
    d_logits *= mask[..., None]

    h = params['embed'][token_ids]
    d_embed = np.zeros_like(params['embed'])
    np.add.at(d_embed, token_ids, d_logits @ params['W_out'].T)

    return {
        'b_out': np.sum(d_logits, axis=(0, 1)),
        'W_out': np.einsum('btd,btv->dv', h, d_logits),
        'embed': d_embed,
    }

# Step 9 - bradley_terry_loss (not yet solved)
# TODO: implement

# Step 10 - reward_accuracy (not yet solved)
# TODO: implement

# Step 11 - build_preference_pairs (not yet solved)
# TODO: implement

# Step 12 - sample_preference_batch (not yet solved)
# TODO: implement

# Step 13 - freeze_reference_logprobs (not yet solved)
# TODO: implement

# Step 14 - policy_reference_logratio (not yet solved)
# TODO: implement

# Step 15 - dpo_pair_margin (not yet solved)
# TODO: implement

# Step 16 - dpo_loss (not yet solved)
# TODO: implement

# Step 17 - dpo_loss_grad (not yet solved)
# TODO: implement

# Step 18 - dpo_train_step (not yet solved)
# TODO: implement

# Step 19 - train_dpo (not yet solved)
# TODO: implement

# Step 20 - length_normalized_logprob (not yet solved)
# TODO: implement

# Step 21 - ipo_loss (not yet solved)
# TODO: implement

# Step 22 - implicit_reward (not yet solved)
# TODO: implement

# Step 23 - preference_accuracy (not yet solved)
# TODO: implement

# Step 24 - kl_to_reference (not yet solved)
# TODO: implement

# Step 25 - reward_margin_stats (not yet solved)
# TODO: implement

# Step 26 - evaluate_dpo (not yet solved)
# TODO: implement

# Step 27 - run_dpo_pipeline (not yet solved)
# TODO: implement

