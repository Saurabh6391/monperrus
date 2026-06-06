import os
import torch
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM


# ============================================================
# Configuration
# ============================================================

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

DATASET_NAME = "tatsu-lab/alpaca"

DATASET_SPLIT = "train[:1000]"

MAX_LENGTH = 128

SAVE_DIR = "data/processed"

SAVE_PATH = os.path.join(
    SAVE_DIR,
    "activations.pt"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(SAVE_DIR, exist_ok=True)


# ============================================================
# Load Tokenizer
# ============================================================

print("=" * 80)
print("Loading tokenizer...")
print("=" * 80)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

if tokenizer.pad_token is None:

    tokenizer.pad_token = tokenizer.eos_token


# ============================================================
# Load Model
# ============================================================

print("=" * 80)
print("Loading model...")
print("=" * 80)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    output_hidden_states=True,
    torch_dtype=torch.float16,
    device_map="auto"
)

model.eval()

print("Model loaded successfully.")


# ============================================================
# Load Dataset
# ============================================================

print("=" * 80)
print("Loading dataset...")
print("=" * 80)

dataset = load_dataset(
    DATASET_NAME,
    split=DATASET_SPLIT
)

print(f"Dataset size: {len(dataset)}")


# ============================================================
# Activation Extraction Settings
# ============================================================

LAYER_INDEX = -1

POOLING_METHOD = "mean"

all_samples = []


# ============================================================
# Helper Function
# ============================================================

def pool_hidden_states(hidden_states, method="mean"):

    if method == "mean":

        return hidden_states.mean(dim=1)

    elif method == "max":

        return hidden_states.max(dim=1).values

    elif method == "last":

        return hidden_states[:, -1, :]

    else:

        raise ValueError(
            f"Unknown pooling method: {method}"
        )


# ============================================================
# Activation Extraction Loop
# ============================================================

print("=" * 80)
print("Starting activation extraction...")
print("=" * 80)

for idx, sample in enumerate(tqdm(dataset)):

    # --------------------------------------------------------
    # Build Input Text
    # --------------------------------------------------------

    instruction = sample.get("instruction", "")

    input_text = instruction.strip()

    if len(input_text) == 0:

        continue

    # --------------------------------------------------------
    # Tokenization
    # --------------------------------------------------------

    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
        padding=True
    )

    inputs = {
        k: v.to(model.device)
        for k, v in inputs.items()
    }

    # --------------------------------------------------------
    # Forward Pass
    # --------------------------------------------------------

    with torch.no_grad():

        outputs = model(**inputs)

    # --------------------------------------------------------
    # Extract Hidden States
    # --------------------------------------------------------

    hidden_states = outputs.hidden_states[LAYER_INDEX]

    # Shape:
    # [batch_size, seq_len, hidden_dim]

    # --------------------------------------------------------
    # Pool Hidden States
    # --------------------------------------------------------

    pooled = pool_hidden_states(
        hidden_states,
        method=POOLING_METHOD
    )

    # Shape:
    # [batch_size, hidden_dim]

    activation = (
        pooled.squeeze(0)
        .detach()
        .float()
        .cpu()
    )

    # --------------------------------------------------------
    # Store Sample
    # --------------------------------------------------------

    all_samples.append({

        "id": idx,

        "text": input_text,

        "activation": activation,

        "activation_shape":
            tuple(activation.shape),

        "layer":
            LAYER_INDEX
    })

    # --------------------------------------------------------
    # Progress Logging
    # --------------------------------------------------------

    if idx % 100 == 0:

        print(f"\nProcessed {idx} samples")


# ============================================================
# Save Activations
# ============================================================

print("\n")
print("=" * 80)
print("Saving activations...")
print("=" * 80)

torch.save(
    all_samples,
    SAVE_PATH
)

print(f"Activations saved to:\n{SAVE_PATH}")


# ============================================================
# Print Dataset Statistics
# ============================================================

print("\n")
print("=" * 80)
print("Dataset Statistics")
print("=" * 80)

print(f"Total Samples: {len(all_samples)}")

if len(all_samples) > 0:

    print(
        f"Activation Shape: "
        f"{all_samples[0]['activation_shape']}"
    )

    print(
        f"Layer Extracted: "
        f"{all_samples[0]['layer']}"
    )


# ============================================================
# Verify Saved File
# ============================================================

print("\n")
print("=" * 80)
print("Verifying saved activations...")
print("=" * 80)

loaded = torch.load(SAVE_PATH)

print(f"Loaded {len(loaded)} samples")

print("\nExample Sample:")

print("-" * 50)

print(f"Text:\n{loaded[0]['text']}")

print("\nActivation Shape:")

print(loaded[0]["activation"].shape)

print("-" * 50)


# ============================================================
# GPU Statistics
# ============================================================

if torch.cuda.is_available():

    print("\nGPU Memory Usage")

    allocated = (
        torch.cuda.memory_allocated()
        / 1024**3
    )

    reserved = (
        torch.cuda.memory_reserved()
        / 1024**3
    )

    print(f"Allocated: {allocated:.2f} GB")

    print(f"Reserved : {reserved:.2f} GB")


# ============================================================
# Completion Message
# ============================================================

print("\n")
print("=" * 80)
print("Activation Extraction Completed Successfully")
print("=" * 80)