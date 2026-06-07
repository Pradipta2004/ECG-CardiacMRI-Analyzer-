import json
import numpy as np


def generate_fully_randomized_mixed_ecg(duration_sec=5.0, sampling_rate=500):
    """Generates a 12-lead ECG where every individual heartbeat has a unique, mixed

    morphology, with reduced noise frequency and increased noise amplitude.
    """
    total_samples = int(duration_sec * sampling_rate)
    time_sec = np.linspace(0, duration_sec, total_samples)
    time_ms = (time_sec * 1000).astype(int).tolist()

    # --- 1. Generate Highly Irregular Heartbeat Timings ---
    base_hr = 110  # Faster rate matching the tachycardic reference image
    mean_rr = 60.0 / base_hr

    np.random.seed(101)  # Seed for distinctive, chaotic patient signature
    # Generate irregular R-R intervals (highly volatile)
    rr_intervals = np.random.normal(
        mean_rr, 0.07, int(duration_sec / mean_rr) + 5
    )
    rr_intervals = np.clip(
        rr_intervals, 0.38, 0.75
    )  # Keep within fast realistic bounds
    beat_times = np.cumsum(rr_intervals) - mean_rr

    # --- 2. Baseline Structural Wave Parameters ---
    # Base configuration: (center_phase, base_width, amp_X, amp_Y, amp_Z)
    base_wave_params = {
        "P": (-0.15, 0.040, 0.06, 0.08, 0.02),
        "Q": (-0.02, 0.007, -0.15, 0.05, 0.06),
        "R": (0.00, 0.008, 2.00, 2.40, -0.70),  # Very sharp, tall R spike
        "S": (0.02, 0.010, -0.50, -0.65, 0.80),  # Sharp S drop
        "T": (0.20, 0.055, 0.25, 0.35, -0.12),
    }

    cardiac_vector = np.zeros((total_samples, 3))

    # To mix up the waveforms completely over time, we pre-generate structural shifts for every single beat
    num_beats = len(beat_times)
    beat_morphs = []
    for b in range(num_beats):
        # Every single heartbeat gets its own unique distortion matrix
        beat_morphs.append(
            {
                "amp_mod": np.random.normal(
                    1.0, 0.18, 5
                ),  # High amplitude variation per beat
                "width_mod": np.random.uniform(
                    0.75, 1.3, 5
                ),  # Stretches/squashes individual components
                "axis_shift": np.random.normal(
                    0.0, 0.15, 3
                ),  # Rotates the 3D vector electrical heart angle
            }
        )

    # --- 3. Compute Mixed Continuous Morphing Signal ---
    for t_idx, t in enumerate(time_sec):
        # Find local cycle context
        closest_beat_idx = np.argmin(np.abs(beat_times - t))
        t_center = beat_times[closest_beat_idx]
        current_rr = rr_intervals[min(closest_beat_idx, len(rr_intervals) - 1)]

        phase = (t - t_center) / current_rr
        if phase > 0.5:
            phase -= 1.0
        elif phase < -0.5:
            phase += 1.0

        morph = beat_morphs[closest_beat_idx]

        for w_idx, (wave, (mu, sigma, ax, ay, az)) in enumerate(
            base_wave_params.items()
        ):
            # Apply the randomized beat mixing factors
            amp_factor = morph["amp_mod"][w_idx]
            width_factor = morph["width_mod"][w_idx]

            # Adjust phase and width dynamically to mix shapes
            adjusted_sigma = sigma * width_factor
            gauss = np.exp(-0.5 * ((phase - mu) / adjusted_sigma) ** 2)

            # Inject vector coordinate shifting to vary lead appearances over time
            cardiac_vector[t_idx, 0] += (
                (ax * amp_factor) + morph["axis_shift"][0]
            ) * gauss
            cardiac_vector[t_idx, 1] += (
                (ay * amp_factor) + morph["axis_shift"][1]
            ) * gauss
            cardiac_vector[t_idx, 2] += (
                (az * amp_factor) + morph["axis_shift"][2]
            ) * gauss

    # --- 4. Project Coordinates to Standard 12-Leads ---
    X = cardiac_vector[:, 0]
    Y = cardiac_vector[:, 1]
    Z = cardiac_vector[:, 2]

    raw_leads = {
        "I": X,
        "II": 0.5 * X + 0.866 * Y,
        "III": -0.5 * X + 0.866 * Y,
        "aVR": -((X) + (0.5 * X + 0.866 * Y)) / 2.0,
        "aVL": X - (0.5 * X + 0.866 * Y) / 2.0,
        "aVF": (0.5 * X + 0.866 * Y) - X / 2.0,
        "V1": -0.3 * X - 0.2 * Y + 0.9 * Z,
        "V2": 0.1 * X + 0.1 * Y + 1.2 * Z,
        "V3": 0.5 * X + 0.4 * Y + 0.9 * Z,
        "V4": 0.8 * X + 0.6 * Y + 0.4 * Z,
        "V5": 1.0 * X + 0.5 * Y + 0.0 * Z,
        "V6": 0.9 * X + 0.3 * Y - 0.3 * Z,
    }

    # --- 5. Generate Lower-Frequency, Higher-Amplitude Noise ---
    # Creating biological low-frequency baseline rolling noise (12Hz to 35Hz band)
    # This acts like heavy muscle tremors or shaky connection leads.
    low_freq_noise = np.zeros(total_samples)
    for freq in [14, 22, 28, 35]:
        phase_shift = np.random.uniform(0, 2 * np.pi)
        # Amplified height (0.08 multiplier per component frequency)
        low_freq_noise += 0.08 * np.sin(
            2 * np.pi * freq * time_sec + phase_shift
        )

    # Traditional macro respiratory wandering baseline
    slow_drift = 0.22 * np.sin(2 * np.pi * 0.3 * time_sec)

    final_payload = {}
    for lead_name, clean_signal in raw_leads.items():
        # Inject individual unique variant noise combinations into each lead
        lead_specific_variance = np.random.uniform(0.7, 1.4)
        local_random_hash = np.random.normal(
            0, 0.04, total_samples
        )  # minor random micro-jitter

        # Assemble elements
        mixed_processed_signal = (
            clean_signal
            + (slow_drift * lead_specific_variance)
            + (low_freq_noise * lead_specific_variance)
            + local_random_hash
        )

        final_payload[lead_name] = {
            "time_ms": time_ms,
            "voltage_mv": np.round(mixed_processed_signal, 4).tolist(),
        }

    return final_payload


if __name__ == "__main__":
    print("Generating fully customized non-repeating 12-lead ECG dataset...")
    ecg_dataset = generate_fully_randomized_mixed_ecg()

    output_filename = "synthetic_12_lead_ecg.json"
    with open(output_filename, "w") as json_file:
        json.dump(ecg_dataset, json_file, indent=4)

    print(f"Data successfully generated and stored in '{output_filename}'")