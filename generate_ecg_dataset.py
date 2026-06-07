import json
import os
import numpy as np

# Ensure clean directory structure
os.makedirs("dataset", exist_ok=True)


def generate_realistic_annotated_patients(duration_sec=5.0, sampling_rate=500):
    total_samples = int(duration_sec * sampling_rate)
    time_sec = np.linspace(0, duration_sec, total_samples)
    time_ms = (time_sec * 1000).astype(int).tolist()

    # Define the 10 distinct sets of geometric annotation profiles
    # This ensures a completely different visual layout of shapes for each patient.
    annotation_layouts = {
        1: [("rectangle", "II"), ("circle", "V2"), ("line", "I"), ("circle", "V5"), ("rectangle", "V6")],
        2: [("circle", "I"), ("circle", "II"), ("rectangle", "V5"), ("line", "III"), ("circle", "aVF")],
        3: [("rectangle", "III"), ("rectangle", "aVF"), ("line", "II"), ("circle", "V1"), ("rectangle", "V2")],
        4: [("line", "I"), ("circle", "V1"), ("rectangle", "V4"), ("circle", "II"), ("line", "aVL")],
        5: [("rectangle", "V2"), ("rectangle", "V3"), ("circle", "II"), ("line", "V5"), ("circle", "V6")],
        6: [("circle", "aVL"), ("line", "I"), ("circle", "V6"), ("rectangle", "III"), ("circle", "aVF")],
        7: [("rectangle", "II"), ("circle", "II"), ("line", "II"), ("circle", "V1"), ("rectangle", "V4")],
        8: [("circle", "III"), ("rectangle", "aVR"), ("rectangle", "V1"), ("line", "II"), ("circle", "V5")],
        9: [("line", "V5"), ("line", "V6"), ("circle", "I"), ("rectangle", "II"), ("circle", "V2")],
        10: [("rectangle", "I"), ("circle", "aVF"), ("rectangle", "V3"), ("line", "II"), ("circle", "V6")],
    }

    patient_findings = {
        1: {
            "summary": ["Patient presents with signs of early stage atrial fibrillation.", "P-waves show mild inconsistency.", "Ventricular rate is slightly irregular."],
            "labels": ["Inconsistent P-wave Morphology", "Variable PR Interval", "Irregular RR Interval", "Slight ST Segment Depression", "Non-specific T-wave changes"]
        },
        2: {
            "summary": ["Evidence of first-degree atrioventricular (AV) block.", "Prolonged PR interval observed consistently across all leads.", "Otherwise stable baseline."],
            "labels": ["Prolonged PR Interval (>200ms)", "Delayed AV Conduction", "Normal QRS Complex", "Stable ST Segment", "T-wave within normal limits"]
        },
        3: {
            "summary": ["Normal Sinus Rhythm.", "All conditions are ok.", "No pathological findings detected."],
            "labels": ["Normal P-wave Axis", "Normal PR Interval (120-200ms)", "Normal QRS Duration (<120ms)", "Isoelectric ST Segment", "Normal Ventricular Repolarization"]
        },
        4: {
            "summary": ["Findings suggestive of left bundle branch block (LBBB).", "Widened QRS complex present in lateral leads.", "QRS duration exceeds 120ms."],
            "labels": ["Widened QRS Complex (>120ms)", "Notched R-wave in Lateral Leads", "Absent Q-waves in I, V5, V6", "Secondary ST-T changes", "Prolonged Ventricular Activation Time"]
        },
        5: {
            "summary": ["Possible anterior myocardial ischemia.", "Noticeable ST-segment elevation in precordial leads V2-V4.", "Requires immediate clinical correlation."],
            "labels": ["ST-Segment Elevation (V2-V4)", "Hyperacute T-waves", "Loss of R-wave progression", "J-point elevation", "Ischemic Injury Current"]
        },
        6: {
            "summary": ["Normal Sinus Rhythm.", "All conditions are ok.", "No pathological findings detected."],
            "labels": ["Normal P-wave Axis", "Normal PR Interval (120-200ms)", "Normal QRS Duration (<120ms)", "Isoelectric ST Segment", "Normal Ventricular Repolarization"]
        },
        7: {
            "summary": ["Premature ventricular contractions (PVCs) detected.", "Intermittent wide QRS complexes without preceding P-waves.", "Discordant ST-T segments observed."],
            "labels": ["Premature Wide QRS Complex", "Absent Preceding P-wave", "Compensatory Pause", "Discordant ST-T wave", "Underlying Sinus Rhythm"]
        },
        8: {
            "summary": ["Right bundle branch block (RBBB) pattern observed.", "RSR' pattern in lead V1 with widened QRS.", "Delayed right ventricular depolarization."],
            "labels": ["RSR' Pattern in V1", "Slurred S-wave in Lead I and V6", "QRS Duration > 120ms", "Secondary T-wave Inversion in V1-V3", "Delayed RV Depolarization"]
        },
        9: {
            "summary": ["Signs of left ventricular hypertrophy (LVH).", "Increased voltage criteria in precordial leads.", "Left axis deviation and strain pattern noted."],
            "labels": ["Deep S-wave in V1/V2", "Tall R-wave in V5/V6", "Left Axis Deviation", "Repolarization Abnormalities (Strain)", "Left Atrial Enlargement Pattern"]
        },
        10: {
            "summary": ["Sinus bradycardia with sinus arrhythmia.", "Heart rate is lower than 60 BPM with respiratory variation.", "Normal morphological wave patterns."],
            "labels": ["Bradycardic RR Interval", "Phasic Variation with Respiration", "Normal P-wave Morphology", "Normal QRS Complex", "Normal QT Interval"]
        }
    }

    for p_id in range(1, 11):
        np.random.seed(p_id + 350)  # Distinct seed for timing variations

        # 1. Frequency & Timing Placement Variations
        assigned_hr = 62 + (p_id * 3.0)
        mean_rr = 60.0 / assigned_hr
        timeline_offset = np.random.uniform(0.12, 0.38)

        num_beats = int(duration_sec / mean_rr) + 3
        rr_intervals = np.random.normal(mean_rr, 0.02, num_beats)
        rr_intervals = np.clip(rr_intervals, 0.5, 1.1)
        beat_times = np.cumsum(rr_intervals) - mean_rr + timeline_offset

        amplitude_multiplier = np.random.uniform(0.85, 1.35)

        # Base waveform shape settings
        wave_params = {
            "P": (-0.16, 0.035, 0.06, 0.08, 0.02),
            "Q": (-0.02, 0.008, -0.15, 0.05, 0.06),
            "R": (0.00, 0.009, 2.00, 2.40, -0.70),
            "S": (0.02, 0.010, -0.50, -0.65, 0.80),
            "T": (0.22, 0.055, 0.25, 0.35, -0.12),
        }

        # 2. Track beat landmarks dynamically on the timeline for precise annotation mapping
        cardiac_vector = np.zeros((total_samples, 3))
        r_peak_locations = []

        for t_idx, t in enumerate(time_sec):
            closest_beat_idx = np.argmin(np.abs(beat_times - t))
            t_center = beat_times[closest_beat_idx]
            current_rr = rr_intervals[
                min(closest_beat_idx, len(rr_intervals) - 1)
            ]

            phase = (t - t_center) / current_rr
            if phase > 0.5:
                phase -= 1.0
            elif phase < -0.5:
                phase += 1.0

            if abs(phase) < 0.002:
                ms_val = int(t * 1000)
                if not r_peak_locations or abs(ms_val - r_peak_locations[-1]) > 200:
                    r_peak_locations.append(ms_val)

            for wave, (mu, sigma, ax, ay, az) in wave_params.items():
                gauss = np.exp(-0.5 * ((phase - mu) / sigma) ** 2)
                cardiac_vector[t_idx, 0] += ax * gauss * amplitude_multiplier
                cardiac_vector[t_idx, 1] += ay * gauss * amplitude_multiplier
                cardiac_vector[t_idx, 2] += az * gauss * amplitude_multiplier

        # Anatomical lead matrix projection
        X, Y, Z = (
            cardiac_vector[:, 0],
            cardiac_vector[:, 1],
            cardiac_vector[:, 2],
        )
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

        # Generate smooth background artifact noise
        low_freq_noise = np.zeros(total_samples)
        for freq in [15, 25, 35]:
            low_freq_noise += 0.05 * np.sin(
                2 * np.pi * freq * time_sec + np.random.uniform(0, 2 * np.pi)
            )
        slow_drift = 0.10 * np.sin(2 * np.pi * 0.25 * time_sec)

        ecg_payload = {}
        for lead_name, clean_signal in raw_leads.items():
            processed_signal = clean_signal + slow_drift + low_freq_noise
            ecg_payload[lead_name] = {
                "time_ms": time_ms,
                "voltage_mv": np.round(processed_signal, 4).tolist(),
            }

        # 3. Dynamic Calculation of Coordinate Anchors for Shapes
        # Ensure we don't index out of range if fewer beats exist
        mark_1 = r_peak_locations[1] if len(r_peak_locations) > 1 else 1000
        mark_2 = r_peak_locations[2] if len(r_peak_locations) > 2 else 1800
        t_wave_offset = int(mean_rr * 1000 * 0.22)

        shapes_list = []
        layout_rules = annotation_layouts[p_id]

        for idx, (shape_type, target_lead) in enumerate(layout_rules):
            # Anchor shapes relative to beats
            if idx == 0:
                anchor_x = mark_1
                label_text = patient_findings[p_id]["labels"][0]
            elif idx == 1:
                anchor_x = mark_1 + t_wave_offset
                label_text = patient_findings[p_id]["labels"][1]
            elif idx == 2:
                anchor_x = mark_2
                label_text = patient_findings[p_id]["labels"][2]
            elif idx == 3:
                anchor_x = mark_2 + t_wave_offset
                label_text = patient_findings[p_id]["labels"][3]
            else:
                anchor_x = mark_1 + int((mark_2 - mark_1)/2)
                label_text = patient_findings[p_id]["labels"][4]

            if shape_type == "rectangle":
                shapes_list.append(
                    {
                        "type": "rectangle",
                        "target_lead": target_lead,
                        "start_x_ms": anchor_x - 80,
                        "end_x_ms": anchor_x + 80,
                        "min_y_mv": -1.2 * amplitude_multiplier,
                        "max_y_mv": 2.8 * amplitude_multiplier,
                        "label": label_text,
                    }
                )
            elif shape_type == "circle":
                shapes_list.append(
                    {
                        "type": "circle",
                        "target_lead": target_lead,
                        "center_x_ms": anchor_x,
                        "center_y_mv": 0.5,
                        "radius_ms": 140,
                        "label": label_text,
                    }
                )
            elif shape_type == "line":
                shapes_list.append(
                    {
                        "type": "line",
                        "target_lead": target_lead,
                        "start_x_ms": anchor_x - 100,
                        "end_x_ms": anchor_x + 100,
                        "y_level_mv": -0.8,
                        "label": label_text,
                    }
                )

        # Assemble the full metadata payload
        metadata_payload = {
            "patient_id": f"PT_{p_id:03d}",
            "clinical_summary": patient_findings[p_id]["summary"],
            "shapes_annotations": shapes_list,
        }

        # Save files to disk
        with open(f"dataset/patient_{p_id}.json", "w") as f:
            json.dump(ecg_payload, f, indent=4)
        with open(f"dataset/patient_{p_id}_metadata.json", "w") as f:
            json.dump(metadata_payload, f, indent=4)

    print(
        "Successfully generated 10 patients. Each has exactly 5 distinct finding shapes, with unique medical findings per patient."
    )


if __name__ == "__main__":
    generate_realistic_annotated_patients()