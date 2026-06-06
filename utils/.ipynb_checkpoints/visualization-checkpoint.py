import matplotlib.pyplot as plt


def plot_losses(losses):

    plt.figure(figsize=(8, 5))

    plt.plot(losses)

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")

    plt.savefig("outputs/logs/loss_curve.png")