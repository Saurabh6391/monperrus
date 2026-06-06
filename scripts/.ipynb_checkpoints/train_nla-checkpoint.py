import os
import torch
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader

from models.activation_verbalizer import ActivationVerbalizer
from models.activation_reconstructor import ActivationReconstructor
from models.losses import reconstruction_loss


# ============================================================
# Configuration
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 4
LEARNING_RATE = 1e-4
NUM_EPOCHS = 5

ACTIVATION_PATH = "data/processed/activations.pt"

CHECKPOINT_DIR = "outputs/checkpoints"
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "nla.pt")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ============================================================
# Dataset
# ============================================================

class ActivationDataset(Dataset):

    def __init__(self, data_path):

        self.data = torch.load(data_path)

    def __len__(self):

        return len(self.data)

    def __getitem__(self, idx):

        sample = self.data[idx]

        activation = sample["activation"].float()

        text = sample["text"]

        return {
            "activation": activation,
            "text": text
        }


# ============================================================
# Dataloader Collate Function
# ============================================================

def collate_fn(batch):

    activations = torch.stack(
        [item["activation"] for item in batch]
    )

    texts = [item["text"] for item in batch]

    return {
        "activations": activations,
        "texts": texts
    }


# ============================================================
# Load Dataset
# ============================================================

print("=" * 80)
print("Loading dataset...")
print("=" * 80)

dataset = ActivationDataset(ACTIVATION_PATH)

dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

print(f"Dataset size: {len(dataset)}")


# ============================================================
# Initialize Models
# ============================================================

print("=" * 80)
print("Loading models...")
print("=" * 80)

av = ActivationVerbalizer().to(DEVICE)

ar = ActivationReconstructor().to(DEVICE)

print("Models loaded successfully.")


# ============================================================
# Optimizer
# ============================================================

optimizer = torch.optim.AdamW(
    list(av.parameters()) + list(ar.parameters()),
    lr=LEARNING_RATE
)


# ============================================================
# Training Loop
# ============================================================

print("=" * 80)
print("Starting training...")
print("=" * 80)

best_loss = float("inf")

training_losses = []

for epoch in range(NUM_EPOCHS):

    av.train()
    ar.train()

    epoch_loss = 0

    progress_bar = tqdm(
        dataloader,
        desc=f"Epoch {epoch+1}/{NUM_EPOCHS}"
    )

    for batch in progress_bar:

        activations = batch["activations"].to(DEVICE)

        # ----------------------------------------------------
        # Forward Pass
        # ----------------------------------------------------

        projected = av(activations)

        reconstructed = ar(projected)

        # ----------------------------------------------------
        # Compute Loss
        # ----------------------------------------------------

        loss = reconstruction_loss(
            activations,
            reconstructed
        )

        # ----------------------------------------------------
        # Backpropagation
        # ----------------------------------------------------

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        # ----------------------------------------------------
        # Logging
        # ----------------------------------------------------

        batch_loss = loss.item()

        epoch_loss += batch_loss

        progress_bar.set_postfix({
            "loss": f"{batch_loss:.4f}"
        })

    # --------------------------------------------------------
    # Epoch Statistics
    # --------------------------------------------------------

    avg_loss = epoch_loss / len(dataloader)

    training_losses.append(avg_loss)

    print("\n")
    print("=" * 80)
    print(f"Epoch {epoch+1} Completed")
    print(f"Average Loss: {avg_loss:.6f}")
    print("=" * 80)

    # --------------------------------------------------------
    # Save Best Model
    # --------------------------------------------------------

    if avg_loss < best_loss:

        best_loss = avg_loss

        torch.save({
            "epoch": epoch + 1,
            "av_state_dict": av.state_dict(),
            "ar_state_dict": ar.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": avg_loss
        }, CHECKPOINT_PATH)

        print(f"Best model saved at: {CHECKPOINT_PATH}")

    print("\n")


# ============================================================
# Save Final Model
# ============================================================

FINAL_MODEL_PATH = os.path.join(
    CHECKPOINT_DIR,
    "nla_final.pt"
)

torch.save({
    "av_state_dict": av.state_dict(),
    "ar_state_dict": ar.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "training_losses": training_losses
}, FINAL_MODEL_PATH)

print("=" * 80)
print("Training Finished Successfully")
print("=" * 80)

print(f"Final model saved at: {FINAL_MODEL_PATH}")


# ============================================================
# Print Training Summary
# ============================================================

print("\nTraining Loss History:")

for i, loss in enumerate(training_losses):

    print(f"Epoch {i+1}: {loss:.6f}")


# ============================================================
# Optional GPU Memory Summary
# ============================================================

if torch.cuda.is_available():

    print("\nGPU Memory Usage:")

    allocated = torch.cuda.memory_allocated() / 1024**3

    reserved = torch.cuda.memory_reserved() / 1024**3

    print(f"Allocated: {allocated:.2f} GB")

    print(f"Reserved: {reserved:.2f} GB")