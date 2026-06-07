import json
import numpy as np
import matplotlib.pyplot as plt

with open("synthetic_12lead_ecg.json", "r") as f:
    ecg = json.load(f)

sampling_rate = ecg["sampling_rate"]
leads = ecg["leads"]

lead_order = [
    "I", "II", "III",
    "aVR", "aVL", "aVF",
    "V1", "V2", "V3",
    "V4", "V5", "V6"
]

num_samples = len(leads["II"])
time = np.arange(num_samples) / sampling_rate

plt.figure(figsize=(18, 12))

offset = 0

for lead in reversed(lead_order):

    signal = np.array(leads[lead])

    plt.plot(
        time,
        signal + offset,
        linewidth=1
    )

    plt.text(
        0.1,
        offset + 0.3,
        lead,
        fontsize=10
    )

    offset += 3

# ECG paper grid
plt.minorticks_on()

plt.grid(
    which="major",
    linewidth=0.5,
    alpha=0.5
)

plt.grid(
    which="minor",
    linewidth=0.2,
    alpha=0.2
)

plt.xlabel("Time (s)")
plt.ylabel("Lead Offset")
plt.title("Synthetic 12 Lead ECG")

plt.tight_layout()
plt.show()