import torch
from train import model, sp, MAX_LEN, device

def pad_sequence(sequence, max_len, pad_id):
    if len(sequence) < max_len:
        sequence = sequence + [pad_id] * (max_len - len(sequence))
    else:
        sequence = sequence[:max_len]
    return sequence

def translate(model, sentence, tokenizer, max_len, device):
    model.eval()
    
    # Tokenize input
    tokens = [tokenizer.bos_id()] + tokenizer.encode_as_ids(sentence) + [tokenizer.eos_id()]
    tokens = pad_sequence(tokens, max_len, tokenizer.pad_id())
    
    # Convert to tensor
    src = torch.tensor(tokens).unsqueeze(0).to(device)
    
    # Create target input (start with <s> token)
    trg = torch.tensor([[tokenizer.bos_id()]]).to(device)
    
    # Create source mask
    src_mask = (src != tokenizer.pad_id()).unsqueeze(1).unsqueeze(2)
    
    # Generate translation token by token
    for i in range(max_len-1):
        # Create target mask (with subsequent mask)
        trg_mask = (trg != tokenizer.pad_id()).unsqueeze(1).unsqueeze(2)
        trg_len = trg.size(1)
        subsequent_mask = torch.tril(
            torch.ones(trg_len, trg_len, device=device)
        ).bool()
        subsequent_mask = subsequent_mask.unsqueeze(0).unsqueeze(0)
        trg_mask = trg_mask & subsequent_mask
        
        # Forward pass
        with torch.no_grad():
            output = model(src, trg, src_mask, trg_mask)
        
        # Get next token
        next_token = output.argmax(2)[:, -1].item()
        
        # Append to target sequence
        trg = torch.cat([trg, torch.tensor([[next_token]]).to(device)], dim=1)
        
        # Stop if we reach the end of sentence token
        if next_token == tokenizer.eos_id():
            break
    
    # Convert back to text
    translation_ids = trg[0].cpu().tolist()
    # Remove <s> and </s> tokens for cleaner output
    if tokenizer.bos_id() in translation_ids:
        translation_ids.remove(tokenizer.bos_id())
    if tokenizer.eos_id() in translation_ids:
        translation_ids.remove(tokenizer.eos_id())
    
    translation = tokenizer.decode_ids(translation_ids)
    return translation

if __name__ == "__main__":
    model.load_state_dict(torch.load('transformer_model_epoch_10.pth', map_location=device))
    total_params = sum(param.numel() for param in model.parameters())
    print(f"Total number of parameters: {total_params}")
    ewe_sentence = "Afi kae nèle"
    # Then what are you going to give me before I tell you a story?
    translation = translate(model, ewe_sentence, sp, MAX_LEN, device)
    print("Ewe:", ewe_sentence)
    print("Translation:", translation)