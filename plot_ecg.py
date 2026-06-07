import json
import matplotlib.pyplot as plt
import numpy as np


def plot_ecg_json(json_path):
    # Load the data
    with open(json_path, "r") as file:
        ecg_data = json.load(file)

    # Standard order for a clean clinical 12-lead output
    lead_order = [
        "I",
        "II",
        "III",
        "aVR",
        "aVL",
        "aVF",
        "V1",
        "V2",
        "V3",
        "V4",
        "V5",
        "V6",
    ]

    fig, axes = plt.subplots(12, 1, figsize=(14, 18), sharex=True)
    fig.suptitle(
        "Synthetic 12-Lead ECG Visualization",
        fontsize=16,
        fontweight="bold",
        y=0.96,
    )

    for i, lead_name in enumerate(lead_order):
        ax = axes[i]
        time = np.array(ecg_data[lead_name]["time_ms"])
        voltage = np.array(ecg_data[lead_name]["voltage_mv"])

        # Plot ECG Line
        ax.plot(time, voltage, color="black", linewidth=1.2, zorder=3)

        # Labels on the left edge inside the plots
        ax.text(
            -80,
            0,
            lead_name,
            fontsize=12,
            fontweight="bold",
            verticalalignment="center",
            horizontalalignment="right",
        )

        # Set specific viewing windows for voltages to mimic real ECG graphs
        ax.set_ylim(-1.8, 2.2)

        # Configure Grids to mimic red/pink ECG graph paper
        # Major grid ticks every 200ms (X) and 0.5mV (Y)
        ax.set_xticks(np.arange(0, max(time) + 1, 200))
        ax.set_yticks(np.arange(-1.5, 2.1, 0.5))

        # Minor grid ticks every 40ms (X) and 0.1mV (Y)
        ax.set_xticks(np.arange(0, max(time) + 1, 40), minor=True)
        ax.set_yticks(np.arange(-1.5, 2.1, 0.1), minor=True)

        # Style the grid lines to match your reference image style
        ax.grid(
            which="major", color="#ffb3b3", linestyle="-", linewidth=0.8
        )  # Pink major lines
        ax.grid(
            which="minor", color="#ffe6e6", linestyle="-", linewidth=0.4
        )  # Lighter minor lines

        # Hide surrounding spine borders for a modern medical display look
        for spine in ["top", "right", "left", "bottom"]:
            ax.spines[spine].set_visible(False)

        # Clean tick labels
        ax.tick_params(
            axis="both",
            which="both",
            left=False,
            labelleft=False,
            bottom=False,
            labelbottom=False,
        )

    # Re-enable the bottom X axis details for reference
    axes[-1].tick_params(bottom=True, labelbottom=True, which="major")
    axes[-1].set_xlabel("Time (milliseconds)", fontsize=12, fontweight="bold")

    plt.tight_layout()
    # Adjust spacing to avoid overlaps
    plt.subplots_adjust(top=0.93, hspace=0.15)
    plt.show()


if __name__ == "__main__":
    plot_ecg_json("synthetic_12_lead_ecg.json")