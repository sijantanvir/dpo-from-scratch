import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

def create_dpo_model_twins(model_id: str, device: str) -> tuple[nn.Module, nn.Module, AutoTokenizer]:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ref_model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
    
    # Freeze reference model params
    for param in ref_model.parameters():
        param.requires_grad = False
    ref_model.eval()

    policy_model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
    
    return policy_model, ref_model, tokenizer