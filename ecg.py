import json
import os
import tkinter as tk
from tkinter import ttk

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np


class MedicalECGApp:

    def __init__(self, root):
        self.root = root
        self.root.title("Advanced 12-Lead ECG Diagnostic Workstation")
        self.root.geometry("1400x900")
        
        # White and Clean Professional Theme
        self.root.configure(bg="#f8f9fa")

        self.lead_order = [
            "I", "II", "III", "aVR", "aVL", "aVF",
            "V1", "V2", "V3", "V4", "V5", "V6"
        ]

        # Animation tracking states
        self.animation_job = None
        self.current_frame = 0
        self.total_animation_frames = 120  # Total steps for the sweep
        self.animation_duration_ms = 6000  # Strict 6-second render window
        self.frame_delay_ms = int(self.animation_duration_ms / self.total_animation_frames)

        self.setup_styles()
        self.create_layout()

        # Load initial patient profile
        self.load_patient_data(1)

    def setup_styles(self):
        """Initializes white/light card panel styles for a medical suite layout."""
        self.style = ttk.Style()
        self.style.theme_use("clam")

        self.style.configure("TFrame", background="#f1f2f6")
        self.style.configure("Card.TFrame", background="#ffffff", relief="solid", borderwidth=1)

        self.style.configure(
            "Header.TLabel",
            background="#ffffff",
            foreground="#2c3e50",
            font=("Helvetica", 11, "bold"),
        )

    def create_layout(self):
        """Builds clean workspace division frames."""
        header = tk.Frame(self.root, bg="#ffffff", height=55, bd=1, relief="groove")
        header.pack(fill=tk.X, side=tk.TOP, padx=0, pady=0)

        title_label = tk.Label(
            header,
            text="  ADVANCED CLINICAL ECG WORKSTATION — PROGRESSIVE MULTI-LEAD CORE",
            fg="#2c3e50",
            bg="#ffffff",
            font=("Helvetica", 12, "bold"),
        )
        # FIXED: Changed py=15 to pady=15 to completely eliminate the TclError
        title_label.pack(side=tk.LEFT, pady=15)

        main_container = tk.Frame(self.root, bg="#f8f9fa")
        main_container.pack(fill=tk.BOTH, expand=True, side=tk.TOP)

        # Left Grid Section (75% Width)
        self.chart_frame = tk.Frame(main_container, bg="#ffffff")
        self.chart_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=15, pady=15)

        # Right Summary Panel (25% Width)
        self.sidebar_frame = ttk.Frame(main_container, style="TFrame", width=360)
        self.sidebar_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 15), pady=15)
        self.sidebar_frame.pack_propagate(False)

        # Patient Selector Box
        selector_card = ttk.Frame(self.sidebar_frame, style="Card.TFrame")
        selector_card.pack(fill=tk.X, padx=15, pady=15, ipady=5)

        sel_title = ttk.Label(selector_card, text="PATIENT PROFILE SELECTION", style="Header.TLabel")
        sel_title.pack(anchor=tk.W, padx=12, pady=(8, 2))

        available_patients = []
        if os.path.exists("dataset"):
            available_patients = sorted([
                int(f.split("_")[1].split(".")[0])
                for f in os.listdir("dataset")
                if f.startswith("patient_") and f.endswith(".json")
            ])

        if not available_patients:
            available_patients = list(range(1, 11))

        self.patient_combo = ttk.Combobox(
            selector_card,
            values=[f"Patient {idx:02d}" for idx in available_patients],
            state="readonly",
            font=("Helvetica", 10),
        )
        self.patient_combo.current(0)
        self.patient_combo.pack(fill=tk.X, padx=12, pady=8)
        self.patient_combo.bind(
            "<<ComboboxSelected>>",
            lambda e: self.load_patient_data(int(self.patient_combo.get().split()[1])),
        )

        # Clinical Observation Log Box
        summary_card = ttk.Frame(self.sidebar_frame, style="Card.TFrame")
        summary_card.pack(fill=tk.BOTH, expand=True, padx=15, pady=(0, 15))

        sum_title = ttk.Label(summary_card, text="CLINICAL OBSERVATIONS LOG", style="Header.TLabel")
        sum_title.pack(anchor=tk.W, padx=12, pady=12)

        self.summary_text_box = tk.Text(
            summary_card,
            wrap=tk.WORD,
            bg="#f8f9fa",
            fg="#2c3e50",
            font=("Consolas", 11),  # Using safe whole integer font size
            relief="solid",
            borderwidth=1,
            padx=12,
            pady=12,
            state=tk.DISABLED,
        )
        self.summary_text_box.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

    def load_patient_data(self, patient_number):
        """Loads dataset and prepares the chart canvas for animation."""
        if self.animation_job:
            self.root.after_cancel(self.animation_job)
            self.animation_job = None

        ecg_path = f"dataset/patient_{patient_number}.json"
        meta_path = f"dataset/patient_{patient_number}_metadata.json"

        try:
            with open(ecg_path, "r") as f:
                self.ecg_data = json.load(f)
            with open(meta_path, "r") as f:
                self.meta_data = json.load(f)

            self.update_summary_panel()
            
            # Start clean 6-second sweep animation cycle
            self.current_frame = 0
            self.init_ecg_chart_canvas()
            self.animate_sweep()

        except FileNotFoundError:
            self.summary_text_box.config(state=tk.NORMAL)
            self.summary_text_box.delete("1.0", tk.END)
            self.summary_text_box.insert(
                tk.END,
                f"Error: Target dataset files missing for Patient #{patient_number}.\n\nPlease check your dataset directory path.",
            )
            self.summary_text_box.config(state=tk.DISABLED)

    def update_summary_panel(self):
        """Updates text observations without disrupting rendering loops."""
        self.summary_text_box.config(state=tk.NORMAL)
        self.summary_text_box.delete("1.0", tk.END)

        header_info = f"PATIENT IDENTITY: {self.meta_data['patient_id']}\n"
        header_info += "=" * 36 + "\n\n"
        self.summary_text_box.insert(tk.END, header_info)

        for line in self.meta_data["clinical_summary"]:
            self.summary_text_box.insert(tk.END, f"• {line}\n\n")

        self.summary_text_box.config(state=tk.DISABLED)

    def init_ecg_chart_canvas(self):
        """Sets up empty axes with clinical grids ready to receive animated lines."""
        for widget in self.chart_frame.winfo_children():
            widget.destroy()

        self.fig, self.axes = plt.subplots(12, 1, figsize=(11, 9), sharex=True)
        self.fig.patch.set_facecolor("#ffffff")  # Match main white theme

        self.line_objects = {}
        self.max_time = 0

        for i, lead_name in enumerate(self.lead_order):
            ax = self.axes[i]
            ax.set_facecolor("#ffffff")

            time_arr = np.array(self.ecg_data[lead_name]["time_ms"])
            self.max_time = max(max(time_arr), self.max_time)

            # Draw static grid paths
            ax.set_xlim(0, self.max_time)
            ax.set_ylim(-2.2, 2.7)

            ax.set_xticks(np.arange(0, self.max_time + 1, 200))
            ax.set_yticks(np.arange(-1.5, 2.6, 0.5))
            ax.set_xticks(np.arange(0, self.max_time + 1, 40), minor=True)
            ax.set_yticks(np.arange(-1.5, 2.6, 0.1), minor=True)

            ax.grid(which="major", color="#ffb3b3", linestyle="-", linewidth=0.6)
            ax.grid(which="minor", color="#ffe6e6", linestyle="-", linewidth=0.3)

            # Safe lead label alignment
            ax.text(
                -30, 0.2, lead_name, fontsize=10, fontweight="bold",
                color="#2c3e50", ha="right", va="center"
            )

            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.tick_params(axis="both", which="both", left=False, labelleft=False, bottom=False, labelbottom=False)

            # Create line container references with dark black ink styling
            (line_obj,) = ax.plot([], [], color="#000000", linewidth=1.2, zorder=3)
            self.line_objects[lead_name] = line_obj

        self.axes[-1].tick_params(bottom=True, labelbottom=True, which="major", colors="#7f8c8d", labelsize=9)
        self.axes[-1].set_xlabel("Time (milliseconds)", fontsize=10, fontweight="bold", color="#7f8c8d")

        self.fig.tight_layout()
        self.fig.subplots_adjust(top=0.97, bottom=0.06, hspace=0.32, left=0.06, right=0.97)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.chart_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def animate_sweep(self):
        """Progressive timeline sweep loop. Runs sequentially to build complete charts over 6s."""
        self.current_frame += 1
        progress_ratio = self.current_frame / self.total_animation_frames
        target_cutoff_x = self.max_time * progress_ratio

        # Re-slice array data bounds based on animation step values
        for lead_name in self.lead_order:
            time_data = np.array(self.ecg_data[lead_name]["time_ms"])
            volt_data = np.array(self.ecg_data[lead_name]["voltage_mv"])

            visible_indices = time_data <= target_cutoff_x
            self.line_objects[lead_name].set_data(time_data[visible_indices], volt_data[visible_indices])

        self.canvas.draw_idle()

        if self.current_frame < self.total_animation_frames:
            # Loop until full dataset timeline completes
            self.animation_job = self.root.after(self.frame_delay_ms, self.animate_sweep)
        else:
            # Animation complete; begin generative AI loading animation
            self.animation_job = None
            self.start_ai_analysis()

    def start_ai_analysis(self):
        """Shows a Generative AI type loading animation for 5 seconds."""
        self.ai_frames = 50  # 5 seconds at 100ms per frame
        self.current_ai_frame = 0
        
        self.ai_text = self.fig.text(
            0.5, 0.5, "GENERATIVE AI MODEL\nInitializing...",
            ha="center", va="center", fontsize=22, fontweight="bold",
            color="#8e44ad", alpha=0.9,
            bbox=dict(facecolor='#ffffff', alpha=0.85, edgecolor='#8e44ad', boxstyle='round,pad=1', linewidth=2)
        )
        self.canvas.draw_idle()
        
        self.animate_ai_loading()

    def animate_ai_loading(self):
        """Generative AI loading animation loop."""
        self.current_ai_frame += 1
        
        dots = "." * (self.current_ai_frame % 4)
        phases = [
            "Extracting Temporal Features",
            "Running Deep Neural Networks",
            "Cross-referencing Pathologies",
            "Synthesizing Diagnostic Insights"
        ]
        current_phase = phases[(self.current_ai_frame // 12) % len(phases)]
        
        self.ai_text.set_text(f"GENERATIVE AI MODEL\n{current_phase}{dots}")
        
        # Pulse alpha for a breathing effect
        alpha = 0.5 + 0.4 * np.sin(self.current_ai_frame * 0.4)
        self.ai_text.set_alpha(abs(alpha))
        self.canvas.draw_idle()
        
        if self.current_ai_frame < self.ai_frames:
            self.animation_job = self.root.after(100, self.animate_ai_loading)
        else:
            self.ai_text.remove()
            self.canvas.draw_idle()
            
            self.finding_index = 0
            self.all_shapes = self.meta_data.get("shapes_annotations", [])
            self.plot_findings_slowly()

    def plot_findings_slowly(self):
        """Plots the key findings one by one slowly."""
        if self.finding_index < len(self.all_shapes):
            shape = self.all_shapes[self.finding_index]
            lead_name = shape["target_lead"]
            
            if lead_name in self.lead_order:
                i = self.lead_order.index(lead_name)
                ax = self.axes[i]
                
                # Clear-cut accent colors (Darker crimson for areas, vivid medical blue for metrics)
                geom_color = "#c0392b" if shape["type"] != "line" else "#2980b9"
                
                # Text Passage Placement Strategy:
                # By locking the Y coordinate to exactly -2.1, text strings sit below the lowest 
                # grid boundary line, placing them completely outside the trace paths.
                label_y_position = -2.1

                if shape["type"] == "circle":
                    circle = plt.Circle(
                        (shape["center_x_ms"], shape["center_y_mv"]),
                        shape["radius_ms"], color=geom_color, fill=False, linewidth=1.6, zorder=5
                    )
                    ax.add_patch(circle)
                    ax.text(
                        shape["center_x_ms"], label_y_position, f"↓ {shape['label']}",
                        color="#2c3e50", fontsize=8.5, fontweight="bold", ha="center", va="top"
                    )

                elif shape["type"] == "rectangle":
                    width = shape["end_x_ms"] - shape["start_x_ms"]
                    height = shape["max_y_mv"] - shape["min_y_mv"]
                    rect = plt.Rectangle(
                        (shape["start_x_ms"], shape["min_y_mv"]),
                        width, height, color=geom_color, fill=False, linewidth=1.6, zorder=5
                    )
                    ax.add_patch(rect)
                    center_x = shape["start_x_ms"] + (width / 2)
                    ax.text(
                        center_x, label_y_position, f"↓ {shape['label']}",
                        color="#2c3e50", fontsize=8.5, fontweight="bold", ha="center", va="top"
                    )

                elif shape["type"] == "line":
                    ax.plot(
                        [shape["start_x_ms"], shape["end_x_ms"]],
                        [shape["y_level_mv"], shape["y_level_mv"]],
                        color=geom_color, linewidth=2.0, marker="|", markersize=5, zorder=5
                    )
                    center_x = (shape["start_x_ms"] + shape["end_x_ms"]) / 2
                    ax.text(
                        center_x, label_y_position, f"↔ {shape['label']}",
                        color="#2c3e50", fontsize=8.5, fontweight="bold", ha="center", va="top"
                    )

            self.canvas.draw()
            self.finding_index += 1
            self.animation_job = self.root.after(1000, self.plot_findings_slowly)
        else:
            self.animation_job = None


if __name__ == "__main__":
    root = tk.Tk()
    app = MedicalECGApp(root)
    root.mainloop()