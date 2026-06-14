import torch
import torch.nn.functional as F

def get_batch_logprobs(model, input_ids, attention_mask, label_mask):

    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

    # Shift predictions and targets for next-token evaluation
    predictions = logits[:, :-1, :] # Drop last redundant token prediction
    targets = input_ids[:, 1:] # Drop first sequence token to align with predictions

    # Stble log_softmax over vocab dimension
    log_probs = F.log_softmax(predictions, dim=-1)
    
    # for pytorch.gather to work the targets and index must be of the same shape
    targets_unsqueezed = targets.unsqueeze(-1) # (batch, seq_len - 1, 1)

    gather_logprobs = log_probs.gather(dim=-1, index=targets_unsqueezed) 
    per_token_logprobs = gather_logprobs.squeeze(-1) # (batch, seq_len - 1)
    # Shift masks to match  size: batch, seq_len - 1
    shifted_attention_mask = attention_mask[:, 1:]
    shifted_label_mask = label_mask[:, 1:]
    combined_loss_mask = shifted_attention_mask * shifted_label_mask

    #Apply mask and sum across the sequence dimension (dim=1)
    masked_logprobs = per_token_logprobs * combined_loss_mask
    return masked_logprobs.sum(dim=1)


def dpo_loss(policy_chosen_logprobs,policy_rejected_logprobs,ref_chosen_logprobs,ref_rejected_logprobs,beta: float = 0.1):
    chosen_logratios = policy_chosen_logprobs - ref_chosen_logprobs
    rejected_logratios = policy_rejected_logprobs - ref_rejected_logprobs
    loss = -torch.mean(F.logsigmoid(beta * (chosen_logratios - rejected_logratios)))
    return loss