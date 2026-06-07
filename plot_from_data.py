import json
import matplotlib.pyplot as plt
import numpy as np

def plot_patient_with_metadata(patient_number):
    ecg_path = f"dataset/patient_{patient_number}.json"
    meta_path = f"dataset/patient_{patient_number}_metadata.json"

    # Load data files
    with open(ecg_path, "r") as f: ecg_data = json.load(f)
    with open(meta_path, "r") as f: meta_data = json.load(f)

    lead_order = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

    # Build multi-panel layout layout (12 graphs + bottom text zone space allocations)
    fig, axes = plt.subplots(12, 1, figsize=(15, 20), sharex=True)
    fig.suptitle(f"ECG Analysis Diagnostics - Patient ID: {meta_data['patient_id']}", 
                 fontsize=16, fontweight='bold', y=0.98)

    for i, lead_name in enumerate(lead_order):
        ax = axes[i]
        time = np.array(ecg_data[lead_name]["time_ms"])
        voltage = np.array(ecg_data[lead_name]["voltage_mv"])

        ax.plot(time, voltage, color="black", linewidth=1.1, zorder=3)
        ax.text(-100, 0.2, lead_name, fontsize=12, fontweight="bold", ha="right", va="center")
        ax.set_ylim(-2.0, 2.5)

        # Draw standard pink clinical grids
        ax.set_xticks(np.arange(0, max(time) + 1, 200))
        ax.set_yticks(np.arange(-1.5, 2.6, 0.5))
        ax.set_xticks(np.arange(0, max(time) + 1, 40), minor=True)
        ax.set_yticks(np.arange(-1.5, 2.6, 0.1), minor=True)
        ax.grid(which="major", color="#ffb3b3", linestyle="-", linewidth=0.7)
        ax.grid(which="minor", color="#ffe6e6", linestyle="-", linewidth=0.3)
        
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.tick_params(axis='both', which='both', left=False, labelleft=False, bottom=False, labelbottom=False)

        # --- Dynamic Geometric Shapes Overlay ---
        for shape in meta_data["shapes_annotations"]:
            if shape["target_lead"] == lead_name:
                color_theme = "#d9534f" # Deep red alert callouts
                
                if shape["type"] == "circle":
                    circle = plt.Circle((shape["center_x_ms"], shape["center_y_mv"]), 
                                        shape["radius_ms"], color=color_theme, fill=False, linewidth=2, zorder=5)
                    ax.add_patch(circle)
                    ax.text(shape["center_x_ms"], shape["center_y_mv"] + 0.6, shape["label"], 
                            color=color_theme, fontsize=9, fontweight="bold", ha="center")

                elif shape["type"] == "rectangle":
                    width = shape["end_x_ms"] - shape["start_x_ms"]
                    height = shape["max_y_mv"] - shape["min_y_mv"]
                    rect = plt.Rectangle((shape["start_x_ms"], shape["min_y_mv"]), 
                                         width, height, color=color_theme, fill=False, linewidth=2, zorder=5)
                    ax.add_patch(rect)
                    ax.text(shape["start_x_ms"] + (width/2), shape["max_y_mv"] + 0.2, shape["label"], 
                            color=color_theme, fontsize=9, fontweight="bold", ha="center")

                elif shape["type"] == "line":
                    ax.plot([shape["start_x_ms"], shape["end_x_ms"]], [shape["y_level_mv"], shape["y_level_mv"]], 
                            color="#0275d8", linewidth=2.5, marker='|', markersize=8, zorder=5) # Blue for ranges
                    ax.text((shape["start_x_ms"] + shape["end_x_ms"])/2, shape["y_level_mv"] + 0.3, shape["label"], 
                            color="#0275d8", fontsize=9, fontweight="bold", ha="center")

    # Format Bottom Axis
    axes[-1].tick_params(bottom=True, labelbottom=True, which="major")
    axes[-1].set_xlabel("Time (milliseconds)", fontsize=11, fontweight="bold")

    # --- Print the 6-7 Lined Summary Blocks inside Figure ---
    summary_text = "\n".join([f"• {line}" for line in meta_data["clinical_summary"]])
    fig.text(0.05, 0.01, f"CLINICAL KEY OBSERVATIONS & FINDINGS:\n{summary_text}", 
             fontsize=11, fontfamily="sans-serif", bbox=dict(facecolor='#f8f9fa', alpha=0.9, boxstyle='round,pad=1'))

    plt.tight_layout()
    plt.subplots_adjust(top=0.95, bottom=0.10, hspace=0.25)
    plt.show()

if __name__ == "__main__":
    # Test viewing Patient Profile #7. Change number to access any file up to 100
    plot_patient_with_metadata(patient_number=2)