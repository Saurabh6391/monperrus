import os
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader

from models.activation_verbalizer import ActivationVerbalizer
from models.activation_reconstructor import ActivationReconstructor
from models.losses import reconstruction_loss


# ============================================================
# Configuration
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ACTIVATION_PATH = "data/processed/activations.pt"

CHECKPOINT_PATH = "outputs/checkpoints/nla.pt"

BATCH_SIZE = 8

RESULTS_DIR = "outputs/evaluation"

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# Dataset
# ============================================================

class ActivationDataset(Dataset):

    def __init__(self, path):

        self.data = torch.load(path)

    def __len__(self):

        return len(self.data)

    def __getitem__(self, idx):

        sample = self.data[idx]

        return {
            "activation": sample["activation"].float(),
            "text": sample["text"]
        }


# ============================================================
# Collate Function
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
    shuffle=False,
    collate_fn=collate_fn
)

print(f"Dataset size: {len(dataset)}")


# ============================================================
# Load Models
# ============================================================

print("=" * 80)
print("Loading trained models...")
print("=" * 80)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE
)

av = ActivationVerbalizer().to(DEVICE)

ar = ActivationReconstructor().to(DEVICE)

av.load_state_dict(checkpoint["av_state_dict"])

ar.load_state_dict(checkpoint["ar_state_dict"])

av.eval()

ar.eval()

print("Models loaded successfully.")


# ============================================================
# Evaluation Variables
# ============================================================

all_cosine_scores = []

all_mse_scores = []

all_losses = []

example_outputs = []


# ============================================================
# Evaluation Loop
# ============================================================

print("=" * 80)
print("Starting evaluation...")
print("=" * 80)

with torch.no_grad():

    progress_bar = tqdm(dataloader)

    for batch in progress_bar:

        activations = batch["activations"].to(DEVICE)

        texts = batch["texts"]

        # ----------------------------------------------------
        # Forward Pass
        # ----------------------------------------------------

        projected = av(activations)

        reconstructed = ar(projected)

        # ----------------------------------------------------
        # Reconstruction Loss
        # ----------------------------------------------------

        loss = reconstruction_loss(
            activations,
            reconstructed
        )

        all_losses.append(loss.item())

        # ----------------------------------------------------
        # Cosine Similarity
        # ----------------------------------------------------

        cosine_scores = F.cosine_similarity(
            activations,
            reconstructed,
            dim=-1
        )

        all_cosine_scores.extend(
            cosine_scores.cpu().tolist()
        )

        # ----------------------------------------------------
        # Mean Squared Error
        # ----------------------------------------------------

        mse_scores = F.mse_loss(
            reconstructed,
            activations,
            reduction="none"
        )

        mse_scores = mse_scores.mean(dim=-1)

        all_mse_scores.extend(
            mse_scores.cpu().tolist()
        )

        # ----------------------------------------------------
        # Save Example Reconstructions
        # ----------------------------------------------------

        for i in range(min(2, len(texts))):

            example_outputs.append({

                "prompt": texts[i],

                "cosine_similarity":
                    cosine_scores[i].item(),

                "mse":
                    mse_scores[i].item()
            })

        # ----------------------------------------------------
        # Progress Bar Logging
        # ----------------------------------------------------

        progress_bar.set_postfix({

            "loss":
                f"{loss.item():.4f}",

            "cosine":
                f"{cosine_scores.mean().item():.4f}"
        })


# ============================================================
# Final Metrics
# ============================================================

avg_cosine = sum(all_cosine_scores) / len(all_cosine_scores)

avg_mse = sum(all_mse_scores) / len(all_mse_scores)

avg_loss = sum(all_losses) / len(all_losses)


# ============================================================
# Print Results
# ============================================================

print("\n")
print("=" * 80)
print("Evaluation Results")
print("=" * 80)

print(f"Average Reconstruction Loss : {avg_loss:.6f}")

print(f"Average Cosine Similarity  : {avg_cosine:.6f}")

print(f"Average MSE                : {avg_mse:.6f}")

print("=" * 80)


# ============================================================
# Save Metrics
# ============================================================

metrics_path = os.path.join(
    RESULTS_DIR,
    "metrics.txt"
)

with open(metrics_path, "w") as f:

    f.write("NLA Evaluation Results\n")

    f.write("=" * 50 + "\n")

    f.write(f"Average Loss: {avg_loss:.6f}\n")

    f.write(f"Average Cosine Similarity: {avg_cosine:.6f}\n")

    f.write(f"Average MSE: {avg_mse:.6f}\n")

print(f"Metrics saved to: {metrics_path}")


# ============================================================
# Save Example Outputs
# ============================================================

examples_path = os.path.join(
    RESULTS_DIR,
    "examples.txt"
)

with open(examples_path, "w") as f:

    for idx, item in enumerate(example_outputs):

        f.write("=" * 80 + "\n")

        f.write(f"Example {idx+1}\n\n")

        f.write(f"Prompt:\n{item['prompt']}\n\n")

        f.write(
            f"Cosine Similarity: "
            f"{item['cosine_similarity']:.6f}\n"
        )

        f.write(
            f"MSE: "
            f"{item['mse']:.6f}\n\n"
        )

print(f"Examples saved to: {examples_path}")


# ============================================================
# GPU Statistics
# ============================================================

if torch.cuda.is_available():

    print("\nGPU Memory Usage")

    allocated = torch.cuda.memory_allocated() / 1024**3

    reserved = torch.cuda.memory_reserved() / 1024**3

    print(f"Allocated: {allocated:.2f} GB")

    print(f"Reserved : {reserved:.2f} GB")


# ============================================================
# Completion Message
# ============================================================

print("\n")
print("=" * 80)
print("Evaluation Completed Successfully")
print("=" * 80)