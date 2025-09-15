import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import sentencepiece as spm
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
from model import TransformerModel  # Import your Transformer model

# Configuration
device = torch.device("mps" if torch.mps.is_available() else "cpu")
print(f"Using device: {device}")
BATCH_SIZE = 32
MAX_LEN = 500
EPOCHS = 10
LEARNING_RATE = 0.001
VAL_SPLIT = 0.2
PATIENCE = 5

# Mixture-of-Experts settings
USE_MOE = True
NUM_EXPERTS = 4

# Load tokenizer
sp = spm.SentencePieceProcessor()
sp.load("model/ewe_eng_tokenizer.model")

# Add direction tokens to vocabulary if not present
direction_tokens = ["<en-ee>", "<ee-en>"]
for token in direction_tokens:
    if sp.piece_to_id(token) == sp.unk_id():
        print(f"Warning: Direction token {token} not in vocabulary. It will be treated as unknown token.")

# Dataset class
class TranslationDataset(Dataset):
    def __init__(self, ewe_texts, eng_texts, tokenizer, max_len, bidirectional=True):
        self.ewe_texts = ewe_texts
        self.eng_texts = eng_texts
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.bidirectional = bidirectional

    def __len__(self):
        return len(self.ewe_texts) * (2 if self.bidirectional else 1)

    def __getitem__(self, idx):
        # For bidirectional, alternate between ee->en and en->ee
        original_idx = idx // 2 if self.bidirectional else idx
        is_ewe_to_eng = bool(idx % 2) if self.bidirectional else True

        ewe_text = self.ewe_texts[original_idx]
        eng_text = self.eng_texts[original_idx]

        if is_ewe_to_eng:
            src_text = "<ee-en> " + ewe_text
            trg_text = eng_text
        else:
            src_text = "<en-ee> " + eng_text
            trg_text = ewe_text

        # Tokenize and add special tokens
        src_tokens = [sp.bos_id()] + sp.encode_as_ids(src_text) + [sp.eos_id()]
        trg_tokens = [sp.bos_id()] + sp.encode_as_ids(trg_text) + [sp.eos_id()]

        # Pad sequences
        src_tokens = self.pad_sequence(src_tokens, self.max_len)
        trg_tokens = self.pad_sequence(trg_tokens, self.max_len)

        return torch.tensor(src_tokens), torch.tensor(trg_tokens)

    def pad_sequence(self, sequence, max_len):
        if len(sequence) < max_len:
            sequence = sequence + [sp.pad_id()] * (max_len - len(sequence))
        else:
            sequence = sequence[:max_len]
        return sequence

# Load your dataset
data = pd.read_csv("data/ewe_eng_combined_no_na.csv")
ewe_texts = data["Ewe"].tolist()
eng_texts = data["English"].tolist()

# Create bidirectional dataset
full_dataset = TranslationDataset(ewe_texts, eng_texts, sp, MAX_LEN, bidirectional=True)

# Split into train and validation
val_size = int(VAL_SPLIT * len(full_dataset))
train_size = len(full_dataset) - val_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

# Create dataloaders
train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Initialize model
vocab_size = sp.get_piece_size()
model = TransformerModel(
    vocab_size=vocab_size,
    embedding_dim=512,
    seq_len=MAX_LEN,
    n_layers=2,
    n_heads=8,
    d_ff=512//2,
    dropout=0.1,
    device=device,
    use_moe=USE_MOE,
    num_experts=NUM_EXPERTS,
).to(device)

# Loss function and optimizer
criterion = nn.CrossEntropyLoss(ignore_index=sp.pad_id())
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Learning rate scheduler
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=PATIENCE)

# Lists to store loss values
train_losses = []
val_losses = []

# Early stopping variables
best_val_loss = float('inf')
epochs_without_improvement = 0
best_model_path = "best_transformer_model.pth"

if __name__ == "__main__":
    # Training loop - handles both Ewe->English and English->Ewe translations
    # The direction is indicated by <en-ee> or <ee-en> tokens in the source sequence
    for epoch in range(EPOCHS):
        # Training phase
        model.train()
        epoch_train_loss = 0
        train_progress = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
        
        for batch_idx, (src, trg) in enumerate(train_progress):
            src, trg = src.to(device), trg.to(device)

            # Simple padding masks
            src_mask = (src != sp.pad_id()).unsqueeze(1).unsqueeze(2)
            trg_mask = (trg != sp.pad_id()).unsqueeze(1).unsqueeze(2)

            # Create subsequent mask for decoder
            trg_len = trg.size(1)
            subsequent_mask = torch.tril(
                torch.ones(trg_len, trg_len, device=device)
            ).bool()
            subsequent_mask = subsequent_mask.unsqueeze(0).unsqueeze(0)

            # Combine padding mask and subsequent mask
            trg_mask = trg_mask & subsequent_mask

            # Forward pass
            optimizer.zero_grad()
            output = model(src, trg[:, :-1], src_mask, trg_mask[:, :, :-1, :-1])

            # Calculate loss
            loss = criterion(
                output.contiguous().view(-1, vocab_size),
                trg[:, 1:].contiguous().view(-1),
            )

            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_train_loss += loss.item()
            
            # Update progress bar
            train_progress.set_postfix(loss=loss.item())

        # Calculate average training loss for the epoch
        avg_train_loss = epoch_train_loss / len(train_dataloader)
        train_losses.append(avg_train_loss)
        
        # Validation phase
        model.eval()
        epoch_val_loss = 0
        val_progress = tqdm(val_dataloader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]")
        
        with torch.no_grad():
            for batch_idx, (src, trg) in enumerate(val_progress):
                src, trg = src.to(device), trg.to(device)

                # Simple padding masks
                src_mask = (src != sp.pad_id()).unsqueeze(1).unsqueeze(2)
                trg_mask = (trg != sp.pad_id()).unsqueeze(1).unsqueeze(2)

                # Create subsequent mask for decoder
                trg_len = trg.size(1)
                subsequent_mask = torch.tril(
                    torch.ones(trg_len, trg_len, device=device)
                ).bool()
                subsequent_mask = subsequent_mask.unsqueeze(0).unsqueeze(0)

                # Combine padding mask and subsequent mask
                trg_mask = trg_mask & subsequent_mask

                # Forward pass
                output = model(src, trg[:, :-1], src_mask, trg_mask[:, :, :-1, :-1])

                # Calculate loss
                loss = criterion(
                    output.contiguous().view(-1, vocab_size),
                    trg[:, 1:].contiguous().view(-1),
                )

                epoch_val_loss += loss.item()
                
                # Update progress bar
                val_progress.set_postfix(loss=loss.item())

        # Calculate average validation loss for the epoch
        avg_val_loss = epoch_val_loss / len(val_dataloader)
        val_losses.append(avg_val_loss)
        
        # Update learning rate
        scheduler.step(avg_val_loss)
        
        print(f"Epoch: {epoch + 1}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

        # Check for early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_without_improvement = 0
            # Save the best model
            torch.save(model.state_dict(), best_model_path)
            print(f"Validation loss improved. Saving best model to {best_model_path}")
        else:
            epochs_without_improvement += 1
            print(f"Validation loss did not improve. Patience: {epochs_without_improvement}/{PATIENCE}")
            
            # Check if early stopping condition is met
            if epochs_without_improvement >= PATIENCE:
                print(f"Early stopping triggered after {epoch+1} epochs.")
                break

        # Save model checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), f"transformer_model_epoch_{epoch + 1}.pth")

    # Load the best model
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path))
        print(f"Loaded best model with validation loss: {best_val_loss:.4f}")
    
    # Save final model
    torch.save(model.state_dict(), "final_transformer_model.pth")
    
    # Plot training and validation loss
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(train_losses)+1), train_losses, label='Training Loss')
    plt.plot(range(1, len(val_losses)+1), val_losses, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_validation_loss.png')
    plt.show()
