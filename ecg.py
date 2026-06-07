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

        self.current_view = "graph"

        # Animation tracking states
        self.animation_job = None
        self.current_frame = 0
        self.total_animation_frames = 120  # Total steps for the sweep
        self.animation_duration_ms = 6000  # Strict 6-second render window
        self.frame_delay_ms = int(self.animation_duration_ms / self.total_animation_frames)

        self.setup_styles()
        self.create_layout()

        # Show empty placeholder
        self.placeholder_label = tk.Label(self.chart_frame, text="Please Upload an ECG JSON to Begin Analysis", bg="#ffffff", fg="#7f8c8d", font=("Helvetica", 16))
        self.placeholder_label.pack(expand=True)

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

        self.upload_btn = ttk.Button(header, text="Upload ECG JSON", command=self.upload_json)
        self.upload_btn.pack(side=tk.RIGHT, padx=10, pady=15)

        self.csv_btn = ttk.Button(header, text="Download CSV", command=self.download_csv, state=tk.DISABLED)
        self.csv_btn.pack(side=tk.RIGHT, padx=10, pady=15)
        
        self.pdf_btn = ttk.Button(header, text="Export PDF", command=self.export_pdf, state=tk.DISABLED)
        self.pdf_btn.pack(side=tk.RIGHT, padx=10, pady=15)

        self.tabular_btn = ttk.Button(header, text="View Tabular", command=self.toggle_view, state=tk.DISABLED)
        self.tabular_btn.pack(side=tk.RIGHT, padx=10, pady=15)

        main_container = tk.Frame(self.root, bg="#f8f9fa")
        main_container.pack(fill=tk.BOTH, expand=True, side=tk.TOP)

        # Full Width Chart Section
        self.chart_frame = tk.Frame(main_container, bg="#ffffff")
        self.chart_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=15, pady=15)

        # Tabular Section (Hidden by default)
        self.tabular_frame = tk.Frame(main_container, bg="#ffffff")
        self.create_tabular_view()

    def create_tabular_view(self):
        # Top bar with technical blinking boxes
        tech_bar = tk.Frame(self.tabular_frame, bg="#2c3e50", height=40)
        tech_bar.pack(fill=tk.X, side=tk.TOP)
        
        tk.Label(tech_bar, text="DATA STREAM: ACTIVE", fg="#2ecc71", bg="#2c3e50", font=("Consolas", 12, "bold")).pack(side=tk.LEFT, padx=15, pady=8)
        
        self.blinker_canvas = tk.Canvas(tech_bar, bg="#2c3e50", width=100, height=20, highlightthickness=0)
        self.blinker_canvas.pack(side=tk.RIGHT, padx=15, pady=10)
        self.blinkers = []
        for i in range(5):
            rect = self.blinker_canvas.create_rectangle(i*20, 5, i*20+15, 15, fill="#34495e", outline="#34495e")
            self.blinkers.append(rect)
            
        self.blink_technical_boxes()

        # Treeview for Data
        columns = ("Time_ms", *self.lead_order)
        self.tree = ttk.Treeview(self.tabular_frame, columns=columns, show="headings")
        self.tree.heading("Time_ms", text="Time (ms)")
        self.tree.column("Time_ms", width=100, anchor=tk.CENTER)
        for lead in self.lead_order:
            self.tree.heading(lead, text=lead)
            self.tree.column(lead, width=80, anchor=tk.CENTER)
            
        # Scrollbar
        scrollbar = ttk.Scrollbar(self.tabular_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    def blink_technical_boxes(self):
        import random
        for rect in self.blinkers:
            if random.random() > 0.5:
                self.blinker_canvas.itemconfig(rect, fill="#2ecc71")
            else:
                self.blinker_canvas.itemconfig(rect, fill="#34495e")
        self.root.after(300, self.blink_technical_boxes)

    def toggle_view(self):
        if self.current_view == "graph":
            self.current_view = "tabular"
            self.tabular_btn.config(text="View Graph")
            self.pdf_btn.config(state=tk.DISABLED)
            self.chart_frame.pack_forget()
            self.tabular_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=15, pady=15)
            self.populate_tabular_data()
        else:
            self.current_view = "graph"
            self.tabular_btn.config(text="View Tabular")
            self.pdf_btn.config(state=tk.NORMAL)
            self.tabular_frame.pack_forget()
            self.chart_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=15, pady=15)

    def populate_tabular_data(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
            
        if not hasattr(self, 'ecg_data') or not self.ecg_data:
            return
            
        time_arr = self.ecg_data["I"]["time_ms"]
        data_rows = []
        for i in range(len(time_arr)):
            row = [time_arr[i]]
            for lead in self.lead_order:
                row.append(self.ecg_data[lead]["voltage_mv"][i])
            data_rows.append(row)
            
        for r in data_rows:
            self.tree.insert("", tk.END, values=r)

    def download_csv(self):
        if not hasattr(self, 'ecg_data') or not self.ecg_data:
            return
            
        from tkinter import filedialog
        import csv
        filepath = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            title="Save ECG Data"
        )
        if filepath:
            try:
                with open(filepath, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(["Time_ms"] + self.lead_order)
                    time_arr = self.ecg_data["I"]["time_ms"]
                    for i in range(len(time_arr)):
                        row = [time_arr[i]]
                        for lead in self.lead_order:
                            row.append(self.ecg_data[lead]["voltage_mv"][i])
                        writer.writerow(row)
                import tkinter.messagebox as messagebox
                messagebox.showinfo("Success", "CSV file saved successfully!")
            except Exception as e:
                import tkinter.messagebox as messagebox
                messagebox.showerror("Error", f"Failed to save CSV:\n{str(e)}")

    def export_pdf(self):
        if not hasattr(self, 'fig'):
            return
            
        from tkinter import filedialog
        import tkinter.messagebox as messagebox
        
        filepath = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            filetypes=[("PDF files", "*.pdf")],
            title="Export Graph as PDF"
        )
        if filepath:
            try:
                self.fig.savefig(filepath, format='pdf', bbox_inches='tight')
                messagebox.showinfo("Success", "Graph successfully exported as PDF!")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to export PDF:\n{str(e)}")

    def upload_json(self):
        from tkinter import filedialog
        import tkinter.messagebox as messagebox
        filepath = filedialog.askopenfilename(
            title="Select ECG JSON File",
            filetypes=(("JSON Files", "*.json"), ("All Files", "*.*"))
        )
        if not filepath:
            return

        try:
            with open(filepath, "r") as f:
                self.ecg_data = json.load(f)
            
            # Look for metadata file
            meta_path = filepath.replace(".json", "_metadata.json")
            if os.path.exists(meta_path):
                with open(meta_path, "r") as f:
                    self.meta_data = json.load(f)
            else:
                self.meta_data = {"patient_id": "Unknown", "clinical_summary": [], "shapes_annotations": []}
            
            if self.animation_job:
                self.root.after_cancel(self.animation_job)
                self.animation_job = None

            self.tabular_btn.config(state=tk.NORMAL)
            self.csv_btn.config(state=tk.NORMAL)
            self.pdf_btn.config(state=tk.NORMAL)

            self.current_frame = 0
            self.init_ecg_chart_canvas()
            self.animate_sweep()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load ECG JSON:\n{str(e)}")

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
        """Shows a simple circular loading animation for 5 seconds."""
        self.ai_frames = 50  # 5 seconds at 100ms per frame
        self.current_ai_frame = 0
        
        # Create a white background box
        self.loading_bg = self.fig.text(0.5, 0.5, " " * 30 + "\n" * 5, ha="center", va="center",
                                        bbox=dict(facecolor='#ffffff', edgecolor='#3498db', boxstyle='round,pad=2', linewidth=2), zorder=10)
                                        
        # Create 8 dots in a circle
        self.loading_dots = []
        radius_x = 0.03
        radius_y = 0.05
        center_x, center_y = 0.5, 0.5
        for i in range(8):
            angle = i * (2 * np.pi / 8)
            x = center_x + radius_x * np.cos(angle)
            y = center_y + radius_y * np.sin(angle)
            dot = self.fig.text(x, y, "●", ha="center", va="center", fontsize=28, color="#3498db", alpha=0.2, zorder=11)
            self.loading_dots.append(dot)
            
        self.canvas.draw_idle()
        self.animate_ai_loading()

    def animate_ai_loading(self):
        """Simple circular loading animation loop."""
        self.current_ai_frame += 1
        
        # Highlight dots in a circular pattern
        active_idx = self.current_ai_frame % 8
        for i, dot in enumerate(self.loading_dots):
            if i == active_idx:
                dot.set_alpha(1.0)
            else:
                # Fade out other dots
                current_alpha = dot.get_alpha()
                dot.set_alpha(max(0.1, current_alpha - 0.25))
        
        self.canvas.draw_idle()
        
        if self.current_ai_frame < self.ai_frames:
            self.animation_job = self.root.after(100, self.animate_ai_loading)
        else:
            self.loading_bg.remove()
            for dot in self.loading_dots:
                dot.remove()
            self.canvas.draw_idle()
            
            self.finding_index = 0
            self.all_shapes = self.meta_data.get("shapes_annotations", [])
            self.plot_findings_slowly()

    def plot_findings_slowly(self):
        """Plots the key findings one by one slowly."""
        if self.finding_index < len(self.all_shapes):
            self.current_shape = self.all_shapes[self.finding_index]
            self.shape_anim_frame = 0
            self.shape_anim_max_frames = 15  # 15 frames = 750ms at 50ms/frame
            
            lead_name = self.current_shape["target_lead"]
            if lead_name in self.lead_order:
                i = self.lead_order.index(lead_name)
                self.current_ax = self.axes[i]
                
                geom_color = "#c0392b" if self.current_shape["type"] != "line" else "#2980b9"
                
                if self.current_shape["type"] == "circle":
                    from matplotlib.patches import Ellipse
                    self.active_patch = Ellipse(
                        (self.current_shape["center_x_ms"], self.current_shape["center_y_mv"]),
                        width=0, height=0, color=geom_color, fill=False, linewidth=2.5, zorder=5
                    )
                    self.current_ax.add_patch(self.active_patch)
                elif self.current_shape["type"] == "rectangle":
                    # Clamp the Y bounds to stay within the lead
                    min_y = max(-1.6, self.current_shape["min_y_mv"])
                    max_y = min(2.3, self.current_shape["max_y_mv"])
                    self.current_shape["min_y_mv"] = min_y
                    self.current_shape["max_y_mv"] = max_y
                    
                    # Start from center with 0 width/height
                    self.active_patch = plt.Rectangle(
                        (self.current_shape["start_x_ms"] + (self.current_shape["end_x_ms"]-self.current_shape["start_x_ms"])/2, 
                         self.current_shape["min_y_mv"] + (self.current_shape["max_y_mv"]-self.current_shape["min_y_mv"])/2),
                        0, 0, color=geom_color, fill=False, linewidth=2.5, zorder=5
                    )
                    self.current_ax.add_patch(self.active_patch)
                elif self.current_shape["type"] == "line":
                    self.active_patch, = self.current_ax.plot(
                        [self.current_shape["start_x_ms"], self.current_shape["start_x_ms"]],
                        [self.current_shape["y_level_mv"], self.current_shape["y_level_mv"]],
                        color=geom_color, linewidth=3.0, marker="|", markersize=8, zorder=5
                    )
                
                self.animate_shape_drawing()
            else:
                self.finding_index += 1
                self.animation_job = self.root.after(10, self.plot_findings_slowly)
        else:
            self.animation_job = None

    def animate_shape_drawing(self):
        self.shape_anim_frame += 1
        progress = self.shape_anim_frame / self.shape_anim_max_frames
        
        # Smooth ease-out
        ease_progress = 1.0 - (1.0 - progress) * (1.0 - progress)
        
        if self.current_shape["type"] == "circle":
            self.active_patch.set_width(self.current_shape["radius_ms"] * 2 * ease_progress)
            self.active_patch.set_height(3.5 * ease_progress)
            
        elif self.current_shape["type"] == "rectangle":
            target_w = self.current_shape["end_x_ms"] - self.current_shape["start_x_ms"]
            target_h = self.current_shape["max_y_mv"] - self.current_shape["min_y_mv"]
            
            cur_w = target_w * ease_progress
            cur_h = target_h * ease_progress
            
            # Keep it centered as it grows
            center_x = self.current_shape["start_x_ms"] + target_w / 2
            center_y = self.current_shape["min_y_mv"] + target_h / 2
            
            self.active_patch.set_width(cur_w)
            self.active_patch.set_height(cur_h)
            self.active_patch.set_xy((center_x - cur_w/2, center_y - cur_h/2))
            
        elif self.current_shape["type"] == "line":
            target_len = self.current_shape["end_x_ms"] - self.current_shape["start_x_ms"]
            cur_len = target_len * ease_progress
            self.active_patch.set_xdata([self.current_shape["start_x_ms"], self.current_shape["start_x_ms"] + cur_len])

        self.canvas.draw_idle()
        
        if self.shape_anim_frame < self.shape_anim_max_frames:
            self.animation_job = self.root.after(50, self.animate_shape_drawing)
        else:
            # Draw text label after shape is fully drawn
            label_y_position = -2.1
            if self.current_shape["type"] in ["circle", "rectangle"]:
                if self.current_shape["type"] == "circle":
                    center_x = self.current_shape["center_x_ms"]
                else:
                    center_x = self.current_shape["start_x_ms"] + (self.current_shape["end_x_ms"] - self.current_shape["start_x_ms"]) / 2
                    
                self.current_ax.text(
                    center_x, label_y_position, f"↓ {self.current_shape['label']}",
                    color="#2c3e50", fontsize=9.5, fontweight="bold", ha="center", va="top"
                )
            elif self.current_shape["type"] == "line":
                center_x = (self.current_shape["start_x_ms"] + self.current_shape["end_x_ms"]) / 2
                self.current_ax.text(
                    center_x, label_y_position, f"↔ {self.current_shape['label']}",
                    color="#2c3e50", fontsize=9.5, fontweight="bold", ha="center", va="top"
                )
            self.canvas.draw_idle()
            
            self.finding_index += 1
            self.animation_job = self.root.after(800, self.plot_findings_slowly)


if __name__ == "__main__":
    root = tk.Tk()
    app = MedicalECGApp(root)
    root.mainloop()