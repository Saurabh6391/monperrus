import os
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import pipeline

from models.activation_verbalizer import ActivationVerbalizer
from models.activation_reconstructor import ActivationReconstructor


# ============================================================
# Configuration
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ACTIVATION_PATH = "data/processed/activations.pt"

CHECKPOINT_PATH = "outputs/checkpoints/nla.pt"

OUTPUT_DIR = "outputs/explanations"

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "generated_explanations.txt"
)

NUM_EXAMPLES = 20

MAX_NEW_TOKENS = 64

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# Load Activation Dataset
# ============================================================

print("=" * 80)
print("Loading activation dataset...")
print("=" * 80)

data = torch.load(ACTIVATION_PATH)

print(f"Loaded {len(data)} samples")


# ============================================================
# Load Trained NLA Models
# ============================================================

print("=" * 80)
print("Loading trained NLA models...")
print("=" * 80)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE
)

av = ActivationVerbalizer().to(DEVICE)

ar = ActivationReconstructor().to(DEVICE)

av.load_state_dict(
    checkpoint["av_state_dict"]
)

ar.load_state_dict(
    checkpoint["ar_state_dict"]
)

av.eval()

ar.eval()

print("NLA models loaded successfully.")


# ============================================================
# Load Text Generator
# ============================================================

print("=" * 80)
print("Loading explanation generator...")
print("=" * 80)

generator = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    device=0 if DEVICE == "cuda" else -1
)

print("Generator loaded successfully.")


# ============================================================
# Helper Function
# ============================================================

def build_explanation_prompt(
    original_text,
    activation_embedding
):

    mean_value = (
        activation_embedding.mean()
        .item()
    )

    std_value = (
        activation_embedding.std()
        .item()
    )

    prompt = f"""
You are analyzing the hidden internal reasoning
of a language model.

User Prompt:
{original_text}

Activation Statistics:
Mean Activation: {mean_value:.4f}
Std Activation: {std_value:.4f}

Generate a short explanation describing:
- what the model may internally believe
- inferred user intent
- hidden assumptions
- possible reasoning process

Explanation:
"""

    return prompt


# ============================================================
# Generate Explanations
# ============================================================

print("=" * 80)
print("Generating explanations...")
print("=" * 80)

all_outputs = []

with torch.no_grad():

    for idx, sample in enumerate(
        tqdm(data[:NUM_EXAMPLES])
    ):

        # ----------------------------------------------------
        # Load Activation
        # ----------------------------------------------------

        activation = (
            sample["activation"]
            .float()
            .unsqueeze(0)
            .to(DEVICE)
        )

        original_text = sample["text"]

        # ----------------------------------------------------
        # Forward Through AV
        # ----------------------------------------------------

        projected = av(activation)

        # ----------------------------------------------------
        # Build Prompt
        # ----------------------------------------------------

        explanation_prompt = build_explanation_prompt(
            original_text,
            projected
        )

        # ----------------------------------------------------
        # Generate Explanation
        # ----------------------------------------------------

        generated = generator(
            explanation_prompt,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            repetition_penalty=1.1
        )

        explanation = generated[0][
            "generated_text"
        ]

        # Remove prompt repetition
        explanation = explanation.replace(
            explanation_prompt,
            ""
        ).strip()

        # ----------------------------------------------------
        # Reconstruct Activation
        # ----------------------------------------------------

        reconstructed = ar(projected)

        # ----------------------------------------------------
        # Compute Metrics
        # ----------------------------------------------------

        mse = torch.mean(
            (
                activation
                - reconstructed
            ) ** 2
        ).item()

        cosine = F.cosine_similarity(
            activation,
            reconstructed,
            dim=-1
        ).mean().item()

        # ----------------------------------------------------
        # Store Results
        # ----------------------------------------------------

        result = {

            "id": idx,

            "prompt": original_text,

            "explanation": explanation,

            "mse": mse,

            "cosine_similarity": cosine
        }

        all_outputs.append(result)

        # ----------------------------------------------------
        # Print Example
        # ----------------------------------------------------

        print("\n")
        print("=" * 80)

        print(f"Example {idx+1}")

        print("-" * 80)

        print("Prompt:\n")

        print(original_text)

        print("\nGenerated Explanation:\n")

        print(explanation)

        print("\nMetrics:\n")

        print(f"MSE: {mse:.6f}")

        print(
            f"Cosine Similarity: "
            f"{cosine:.6f}"
        )

        print("=" * 80)


# ============================================================
# Save Results
# ============================================================

print("\n")
print("=" * 80)
print("Saving generated explanations...")
print("=" * 80)

with open(OUTPUT_FILE, "w") as f:

    for item in all_outputs:

        f.write("=" * 80 + "\n")

        f.write(
            f"Example {item['id']+1}\n"
        )

        f.write("-" * 80 + "\n\n")

        f.write("Prompt:\n")

        f.write(item["prompt"] + "\n\n")

        f.write("Generated Explanation:\n")

        f.write(
            item["explanation"] + "\n\n"
        )

        f.write("Metrics:\n")

        f.write(
            f"MSE: "
            f"{item['mse']:.6f}\n"
        )

        f.write(
            f"Cosine Similarity: "
            f"{item['cosine_similarity']:.6f}\n"
        )

        f.write("\n")

print(
    f"Generated explanations saved to:\n"
    f"{OUTPUT_FILE}"
)


# ============================================================
# Summary Statistics
# ============================================================

avg_mse = sum(
    x["mse"] for x in all_outputs
) / len(all_outputs)

avg_cosine = sum(
    x["cosine_similarity"]
    for x in all_outputs
) / len(all_outputs)

print("\n")
print("=" * 80)
print("Summary Statistics")
print("=" * 80)

print(f"Average MSE: {avg_mse:.6f}")

print(
    f"Average Cosine Similarity: "
    f"{avg_cosine:.6f}"
)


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
print("Explanation Generation Completed Successfully")
print("=" * 80)