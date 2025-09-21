import tkinter as tk
from tkinter import scrolledtext, messagebox, ttk
import joblib
from preprocess import preprocess_text
from features import FeatureExtractor
from train_model import load_model

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.colors as mcolors
import spacy
from PIL import Image, ImageTk
import time
import threading
import csv
from datetime import datetime


class ICDCodePredictorGUI:
    def __init__(self, root, model_path, vectorizer_prefix, mlb_path):
        self.root = root
        self.root.title("ICD Code Predictor")
        self.root.geometry("1200x900")
        self.root.configure(bg='#f8f9fa')
        
        # Set application icon if available
        try:
            self.root.iconbitmap("icon.ico")
        except:
            pass
        
        # Create a menu bar
        menubar = tk.Menu(root, bg='#f8f9fa', fg='#495057', activebackground='#e9ecef')
        root.config(menu=menubar)
        
        # File menu
        file_menu = tk.Menu(menubar, tearoff=0, bg='#f8f9fa', fg='#495057')
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="New", command=self.clear_text)
        file_menu.add_command(label="Export Results", command=self.export_results)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=root.quit)
        
        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0, bg='#f8f9fa', fg='#495057')
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="User Guide", command=self.show_help)
        help_menu.add_command(label="About", command=self.show_about)
        
        # Set style
        self.style = ttk.Style()
        self.style.theme_use('clam')
        self.configure_styles()
        
        # Main container with modern shadow effect
        main_container = tk.Frame(root, bg='#dee2e6', padx=10, pady=10)
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Header frame with gradient background
        header_frame = tk.Frame(main_container, bg='#0d6efd', height=100, 
                               relief=tk.RAISED, bd=0)
        header_frame.pack(fill=tk.X, pady=(0, 15))
        header_frame.pack_propagate(False)
        
        # Title with modern font styling
        title_label = tk.Label(header_frame, text="ICD Code Predictor", 
                              font=('Segoe UI', 24, 'bold'), 
                              fg='white', bg='#0d6efd')
        title_label.pack(side=tk.LEFT, padx=30, pady=20)
        
        # Loading animation setup
        self.loading = False
        self.loading_label = tk.Label(header_frame, text="", font=('Segoe UI', 12), 
                                     fg='white', bg='#0d6efd')
        self.loading_label.pack(side=tk.RIGHT, padx=30, pady=20)
        
        # Main content frame with rounded corners
        main_frame = tk.Frame(main_container, bg='#ffffff', relief=tk.RAISED, bd=1)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Status bar - MOVE THIS UP BEFORE MODEL LOADING
        self.status_bar = tk.Label(main_container, text="Loading models...", relief=tk.SUNKEN, anchor=tk.W, 
                                  font=('Segoe UI', 9), bg='#e9ecef', fg='#6c757d')
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X, pady=(10, 0))
        
        # Load spaCy model for biomedical/clinical entities if available, else fallback
        try:
            self.nlp = spacy.load("en_core_sci_sm")
            self.status_bar.config(text="Loaded spaCy model")
        except:
            try:
                self.nlp = spacy.load("en_core_web_sm")
                self.status_bar.config(text="Loaded spaCy web model")
            except:
                messagebox.showerror("Error", "spaCy model not found. Please install en_core_web_sm.")
                return

        # Load model, feature extractor and MultiLabelBinarizer
        try:
            self.model = load_model(model_path)
            self.fe = FeatureExtractor()
            self.fe.load(vectorizer_prefix)
            self.mlb = joblib.load(mlb_path)
            
            # Show success message in status bar
            self.status_bar.config(text="Model loaded successfully")
            
            # Load ICD code descriptions if available
            self.icd_descriptions = {
                "I21": "Acute myocardial infarction",
                "I10": "Essential (primary) hypertension",
                "E78": "Disorders of lipoprotein metabolism and other lipidemias",
                "R07": "Pain in throat and chest",
                "I20": "Angina pectoris",
                "R06": "Abnormalities of breathing",
                "J45": "Asthma",
                "E11": "Type 2 diabetes mellitus",
                "M54": "Dorsalgia (back pain)",
                "K21": "Gastro-esophageal reflux disease"
            }
            
        except Exception as e:
            error_msg = f"Failed to load model files: {str(e)}"
            messagebox.showerror("Error", error_msg)
            self.status_bar.config(text="Model loading failed")
            
            # Disable predict button if model failed to load
            self.predict_button.config(state=tk.DISABLED, bg='#adb5bd')
            return

        # Create notebook for tabbed interface
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Input tab
        input_tab = ttk.Frame(self.notebook)
        self.notebook.add(input_tab, text="Input")
        
        # Input section with modern styling
        input_frame = tk.LabelFrame(input_tab, text=" Clinical Note Input ", 
                                   font=('Segoe UI', 12, 'bold'),
                                   bg='#ffffff', fg='#0d6efd', 
                                   relief=tk.FLAT, bd=0)
        input_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)
        
        # Text area with modern styling
        self.text_area = scrolledtext.ScrolledText(input_frame, width=90, height=15, 
                                                  wrap=tk.WORD, font=('Segoe UI', 11), 
                                                  relief=tk.FLAT, bd=1,
                                                  highlightbackground='#ced4da', 
                                                  highlightcolor='#0d6efd', 
                                                  highlightthickness=1,
                                                  padx=10, pady=10)
        self.text_area.pack(padx=15, pady=15, fill=tk.BOTH, expand=True)
        
        # Confidence threshold slider with modern styling
        threshold_frame = tk.Frame(input_tab, bg='#ffffff')
        threshold_frame.pack(fill=tk.X, padx=15, pady=(0, 15))
        
        tk.Label(threshold_frame, text="Confidence Threshold:", 
                font=('Segoe UI', 10, 'bold'),
                bg='#ffffff', fg='#495057').pack(side=tk.LEFT, padx=(0, 10))
        
        self.threshold_var = tk.DoubleVar(value=0.5)
        self.threshold_slider = tk.Scale(threshold_frame, from_=0.1, to=0.9, 
                                        resolution=0.05, orient=tk.HORIZONTAL, 
                                        variable=self.threshold_var,
                                        length=250, showvalue=True, bg='#ffffff', 
                                        font=('Segoe UI', 9), 
                                        highlightthickness=0,
                                        troughcolor='#e9ecef',
                                        activebackground='#0d6efd')
        self.threshold_slider.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        # Button frame with modern styling
        button_frame = tk.Frame(input_tab, bg='#ffffff')
        button_frame.pack(fill=tk.X, padx=15, pady=(0, 15))
        
        # Predict button with modern styling
        self.predict_button = tk.Button(button_frame, text="Predict ICD Codes", 
                                       command=self.predict_icd_codes, 
                                       font=('Segoe UI', 12, 'bold'), 
                                       bg='#0d6efd', fg='white',
                                       activebackground='#0b5ed7', 
                                       activeforeground='white',
                                       relief=tk.FLAT, bd=0, 
                                       padx=25, pady=12, 
                                       cursor='hand2')
        self.predict_button.pack(pady=5, ipadx=10)
        
        # Utility buttons frame
        utility_frame = tk.Frame(button_frame, bg='#ffffff')
        utility_frame.pack(pady=10)
        
        # Sample button
        self.sample_button = tk.Button(utility_frame, text="Load Sample", 
                                      command=self.load_sample_text, 
                                      font=('Segoe UI', 10), 
                                      bg='#6c757d', fg='white',
                                      activebackground='#5c636a', 
                                      activeforeground='white',
                                      relief=tk.FLAT, bd=0, 
                                      padx=15, pady=8, cursor='hand2')
        self.sample_button.pack(side=tk.LEFT, padx=5)
        
        # Clear button
        self.clear_button = tk.Button(utility_frame, text="Clear", 
                                    command=self.clear_text, 
                                    font=('Segoe UI', 10), 
                                    bg='#dc3545', fg='white',
                                    activebackground='#bb2d3b', 
                                    activeforeground='white',
                                    relief=tk.FLAT, bd=0, 
                                    padx=15, pady=8, cursor='hand2')
        self.clear_button.pack(side=tk.LEFT, padx=5)
        
        # Export button
        self.export_button = tk.Button(utility_frame, text="Export Results", 
                                     command=self.export_results, 
                                     font=('Segoe UI', 10), 
                                     bg='#198754', fg='white',
                                     activebackground='#157347', 
                                     activeforeground='white',
                                     relief=tk.FLAT, bd=0, 
                                     padx=15, pady=8, cursor='hand2')
        self.export_button.pack(side=tk.LEFT, padx=5)
        
        # Results tab
        results_tab = ttk.Frame(self.notebook)
        self.notebook.add(results_tab, text="Results")
        
        # Results section with modern styling
        results_frame = tk.LabelFrame(results_tab, text=" Prediction Results ", 
                                     font=('Segoe UI', 12, 'bold'),
                                     bg='#ffffff', fg='#0d6efd', 
                                     relief=tk.FLAT, bd=0)
        results_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)
        
        # Result text with scrollbar
        result_text_frame = tk.Frame(results_frame, bg='#ffffff')
        result_text_frame.pack(fill=tk.X, padx=15, pady=(15, 10))
        
        tk.Label(result_text_frame, text="Predicted ICD Codes:", 
                font=('Segoe UI', 11, 'bold'),
                bg='#ffffff', fg='#495057').pack(anchor=tk.W)
        
        self.result_text = scrolledtext.ScrolledText(result_text_frame, 
                                                   width=90, height=4, 
                                                   state='disabled', 
                                                   font=('Segoe UI', 11), 
                                                   relief=tk.FLAT, bd=1,
                                                   highlightbackground='#ced4da', 
                                                   highlightthickness=1,
                                                   padx=10, pady=10)
        self.result_text.pack(fill=tk.X, pady=(5, 0))
        
        # Confidence chart frame
        chart_frame = tk.Frame(results_frame, bg='#ffffff')
        chart_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)
        
        # Configure matplotlib style with darker colors
        plt.style.use('default')  # Use default style for better control
        self.fig, self.ax = plt.subplots(figsize=(10, 5))
        self.fig.patch.set_facecolor('#ffffff')
        self.ax.set_facecolor('#ffffff')
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Initial message on chart
        self.ax.text(0.5, 0.5, "Enter clinical text and click 'Predict' to see results", 
                    ha='center', va='center', fontsize=14, alpha=0.5, 
                    color='#6c757d', transform=self.ax.transAxes)
        self.ax.axis('off')
        self.canvas.draw()
        
        # Highlighting tags
        self.text_area.tag_configure("highlight", background="#e7f1ff", 
                                   foreground="black", font=('Segoe UI', 11, 'bold'))
        self.text_area.tag_configure("fade", background="#f8f9fa")
        
        # Tooltip for button
        self.tooltip = None
        
        # Bind hover effects
        self.predict_button.bind("<Enter>", lambda e: self.on_enter(e, self.predict_button))
        self.predict_button.bind("<Leave>", lambda e: self.on_leave(e, self.predict_button))
        self.sample_button.bind("<Enter>", lambda e: self.on_enter(e, self.sample_button))
        self.sample_button.bind("<Leave>", lambda e: self.on_leave(e, self.sample_button))
        self.clear_button.bind("<Enter>", lambda e: self.on_enter(e, self.clear_button))
        self.clear_button.bind("<Leave>", lambda e: self.on_leave(e, self.clear_button))
        self.export_button.bind("<Enter>", lambda e: self.on_enter(e, self.export_button))
        self.export_button.bind("<Leave>", lambda e: self.on_leave(e, self.export_button))
        
        # Update status bar to ready
        self.status_bar.config(text="Ready")
        
    def configure_styles(self):
        # Configure ttk styles
        self.style.configure('TFrame', background='#f8f9fa')
        self.style.configure('TLabel', background='#f8f9fa', foreground='#495057')
        self.style.configure('TButton', font=('Segoe UI', 11), background='#0d6efd')
        self.style.map('TButton', background=[('active', '#0b5ed7')])
        self.style.configure('TNotebook', background='#f8f9fa', borderwidth=0)
        self.style.configure('TNotebook.Tab', font=('Segoe UI', 10, 'bold'), 
                           padding=[10, 5], background='#e9ecef', 
                           foreground='#495057')
        self.style.map('TNotebook.Tab', background=[('selected', '#ffffff')], 
                      foreground=[('selected', '#0d6efd')])
        
    def show_help(self):
        help_text = """ICD Code Predictor Help:

1. Enter clinical text in the input box
2. Adjust the confidence threshold if needed
3. Click 'Predict ICD Codes' to analyze
4. View results in the prediction section
5. Use 'Load Sample' to try an example
6. Use 'Clear' to start over
7. Export results with 'Export Results'"""

        messagebox.showinfo("User Guide", help_text)

    def show_about(self):
        about_text = """ICD Code Predictor

Version: 2.0
Description: This application predicts ICD codes from clinical text using machine learning.
Features modern UI with enhanced visualization."""
        messagebox.showinfo("About", about_text)
        
    def on_enter(self, event, button):
        button.configure(bg=self.get_hover_color(button))
        # Show tooltip
        if button == self.predict_button:
            self.show_tooltip("Click to analyze the clinical text and predict ICD codes")
        elif button == self.sample_button:
            self.show_tooltip("Load sample clinical text")
        elif button == self.clear_button:
            self.show_tooltip("Clear all text and results")
        elif button == self.export_button:
            self.show_tooltip("Export results to file")
        
    def get_hover_color(self, button):
        if button == self.predict_button:
            return '#0b5ed7'
        elif button == self.sample_button:
            return '#5c636a'
        elif button == self.clear_button:
            return '#bb2d3b'
        elif button == self.export_button:
            return '#157347'
        return '#0d6efd'
        
    def on_leave(self, event, button):
        if button == self.predict_button:
            button.configure(bg='#0d6efd')
        elif button == self.sample_button:
            button.configure(bg='#6c757d')
        elif button == self.clear_button:
            button.configure(bg='#dc3545')
        elif button == self.export_button:
            button.configure(bg='#198754')
        # Hide tooltip
        self.hide_tooltip()
        
    def show_tooltip(self, text):
        if self.tooltip:
            self.hide_tooltip()
            
        x, y, _, _ = self.predict_button.bbox("insert")
        x += self.predict_button.winfo_rootx() + 25
        y += self.predict_button.winfo_rooty() + 25
        
        self.tooltip = tk.Toplevel(self.predict_button)
        self.tooltip.wm_overrideredirect(True)
        self.tooltip.wm_geometry(f"+{x}+{y}")
        
        label = tk.Label(self.tooltip, text=text, background="#ffffe0", 
                        relief=tk.SOLID, borderwidth=1, 
                        font=('Segoe UI', 10))
        label.pack()
        
    def hide_tooltip(self):
        if self.tooltip:
            self.tooltip.destroy()
            self.tooltip = None
            
    def animate_loading(self):
        dots = ""
        while self.loading:
            dots = dots + "." if len(dots) < 3 else ""
            self.loading_label.config(text=f"Processing{dots}")
            time.sleep(0.5)
            self.root.update()
        self.loading_label.config(text="")
        
    def load_sample_text(self):
        sample_text = """Patient presents with acute chest pain radiating to left arm. 
        History of hypertension and hyperlipidemia. ECG shows ST elevation in anterior leads. 
        Troponin levels elevated. Suspected acute myocardial infarction."""
        self.text_area.delete("1.0", tk.END)
        self.text_area.insert(tk.END, sample_text)
        self.notebook.select(0)  # Switch to input tab
        
    def clear_text(self):
        self.text_area.delete("1.0", tk.END)
        self.result_text.config(state='normal')
        self.result_text.delete("1.0", tk.END)
        self.result_text.config(state='disabled')
        
        # Reset chart
        self.ax.clear()
        self.ax.text(0.5, 0.5, "Enter clinical text and click 'Predict' to see results", 
                    ha='center', va='center', fontsize=14, alpha=0.5, 
                    color='#6c757d', transform=self.ax.transAxes)
        self.ax.axis('off')
        self.canvas.draw()
        
        # Remove highlights
        self.text_area.tag_remove("highlight", "1.0", tk.END)
        self.text_area.tag_remove("fade", "1.0", tk.END)
        
    def export_results(self):
        try:
            # Get the text from result_text
            self.result_text.config(state='normal')
            results = self.result_text.get("1.0", tk.END).strip()
            self.result_text.config(state='disabled')
            
            if not results or "No ICD codes predicted" in results:
                messagebox.showwarning("Export Error", "No results to export.")
                return
                
            # Create filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"icd_predictions_{timestamp}.txt"
            
            # Write to file
            with open(filename, 'w') as f:
                f.write("ICD Code Predictions\n")
                f.write("Generated on: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "\n")
                f.write("\nPredicted Codes:\n")
                f.write(results)
                
            # Also save the chart if it exists
            if hasattr(self, 'fig') and self.fig:
                chart_filename = f"icd_chart_{timestamp}.png"
                self.fig.savefig(chart_filename, dpi=300, bbox_inches='tight', 
                               facecolor='#ffffff')
                
            messagebox.showinfo("Export Successful", f"Results exported to {filename}")
            
        except Exception as e:
            messagebox.showerror("Export Error", f"Failed to export results: {str(e)}")
        
    def highlight_medical_entities(self, text):
        """
        Use spaCy NER to highlight diseases/conditions/symptoms in input clinical note.
        """
        # First remove all existing tags
        self.text_area.tag_remove("highlight", "1.0", tk.END)
        self.text_area.tag_remove("fade", "1.0", tk.END)
        
        # Apply fade effect to all text first
        self.text_area.tag_add("fade", "1.0", tk.END)
        
        doc = self.nlp(text)

        # Typical clinical entity labels; adjust based on the NER model used
        medical_labels = {"DISEASE", "CONDITION", "SYMPTOM", "MEDICALCONDITION", "PROBLEM"}

        for ent in doc.ents:
            # Highlight if entity label matches clinical terms
            label_valid = (ent.label_ in medical_labels) or (ent.label_.lower() in medical_labels)
            if label_valid:
                start_index = f"1.0 + {ent.start_char}c"
                end_index = f"1.0 + {ent.end_char}c"
                
                # Animate the highlighting
                for i in range(3):
                    color = "#e7f1ff" if i % 2 == 0 else "#d0e2ff"
                    self.text_area.tag_configure("highlight", background=color)
                    self.text_area.tag_add("highlight", start_index, end_index)
                    self.root.update()
                    time.sleep(0.1)
                
    def predict_icd_codes(self):
        # Start loading animation in a separate thread
        self.loading = True
        loading_thread = threading.Thread(target=self.animate_loading)
        loading_thread.daemon = True
        loading_thread.start()
        
        # Disable button during processing
        self.predict_button.config(state=tk.DISABLED, bg='#adb5bd')
        self.status_bar.config(text="Processing...")
        
        # Process in separate thread to prevent GUI freezing
        def process_prediction():
            try:
                input_text = self.text_area.get("1.0", tk.END).strip()
                if not input_text:
                    messagebox.showwarning("Input Error", "Please enter clinical note text for prediction.")
                    return

                clean_text = preprocess_text(input_text)
                X = self.fe.transform([clean_text])
                y_prob = self.model.predict_proba(X)

                threshold = self.threshold_var.get()
                y_pred_labels = (y_prob >= threshold).astype(int)
                predicted_icd_codes = self.mlb.inverse_transform(y_pred_labels)

                # Update GUI in main thread
                self.root.after(0, self.update_results, input_text, y_prob, predicted_icd_codes, threshold)
                
            except Exception as e:
                self.root.after(0, self.show_error, str(e))
            finally:
                self.loading = False
                self.root.after(0, self.enable_button)
                
        # Start processing thread
        process_thread = threading.Thread(target=process_prediction)
        process_thread.daemon = True
        process_thread.start()
        
    def enable_button(self):
        self.predict_button.config(state=tk.NORMAL, bg='#0d6efd')
        self.status_bar.config(text="Ready")
        self.notebook.select(1)  # Switch to results tab after prediction
        
    def show_error(self, error_msg):
        messagebox.showerror("Error", f"An error occurred: {error_msg}")
        self.status_bar.config(text="Error occurred")
        
    def update_results(self, input_text, y_prob, predicted_icd_codes, threshold):
        # Display prediction text
        self.result_text.config(state='normal')
        self.result_text.delete("1.0", tk.END)

        if predicted_icd_codes and predicted_icd_codes[0]:
            result_lines = []
            for code in predicted_icd_codes[0]:
                desc = self.icd_descriptions.get(code, "Description not available")
                result_lines.append(f"{code}: {desc}")
            result_str = "\n".join(result_lines)
            self.result_text.insert(tk.END, result_str)
        else:
            self.result_text.insert(tk.END, "No ICD codes predicted with confidence above threshold.")

        self.result_text.config(state='disabled')

        # Plot Bar Chart with color gradient and labels
        self.ax.clear()

        codes = self.mlb.classes_
        probs = y_prob[0]

        code_prob_pairs = [(c, p) for c, p in zip(codes, probs) if p >= threshold]
        if not code_prob_pairs:
            self.ax.text(0.5, 0.5, "No ICD codes above threshold for visualization.", 
                        ha='center', fontsize=12, color='#6c757d')
            self.ax.axis('off')
            self.canvas.draw()
            # Highlight without predictions
            self.highlight_medical_entities(input_text)
            return

        # Sort descending by confidence score
        code_prob_pairs.sort(key=lambda x: x[1], reverse=True)
        # Limit to top 10 for better visualization
        code_prob_pairs = code_prob_pairs[:10]
        codes_filtered, probs_filtered = zip(*code_prob_pairs)

        y_pos = range(len(codes_filtered))

        # Use a color gradient with darker colors
        # Create a custom colormap with darker blues
        from matplotlib.colors import LinearSegmentedColormap
        colors = [(0.8, 0.9, 1.0), (0.4, 0.6, 0.9), (0.2, 0.4, 0.8), (0.1, 0.2, 0.6)]
        cmap = LinearSegmentedColormap.from_list('custom_blues', colors, N=100)
        
        norm = mcolors.Normalize(vmin=min(probs_filtered), vmax=max(probs_filtered))
        bar_colors = [cmap(norm(p)) for p in probs_filtered]

        bars = self.ax.barh(y_pos, probs_filtered, color=bar_colors, 
                           edgecolor='white', alpha=0.9, height=0.6)
        self.ax.set_yticks(y_pos)
        
        # Create labels with descriptions
        y_labels = []
        for code in codes_filtered:
            desc = self.icd_descriptions.get(code, "")
            if desc:
                y_labels.append(f"{code}\n{desc[:20]}..." if len(desc) > 20 else f"{code}\n{desc}")
            else:
                y_labels.append(code)
                
        self.ax.set_yticklabels(y_labels, fontsize=9)
        self.ax.invert_yaxis()  # Highest scores on top

        self.ax.set_xlim(0, 1)
        self.ax.set_xlabel("Confidence Score", fontsize=12, fontweight='bold', color='#495057')
        self.ax.set_ylabel("ICD Codes", fontsize=12, fontweight='bold', color='#495057')
        self.ax.set_title("Predicted ICD Codes Confidence", fontsize=14, fontweight='bold', color='#0d6efd')

        # Style the chart with darker elements
        self.ax.spines['top'].set_visible(False)
        self.ax.spines['right'].set_visible(False)
        self.ax.spines['left'].set_color('#495057')
        self.ax.spines['bottom'].set_color('#495057')
        self.ax.tick_params(colors='#495057', which='both')
        
        # Add grid with darker lines
        self.ax.grid(axis='x', linestyle='--', alpha=0.7, color='#adb5bd')

        # Add score labels on bars with better contrast
        for bar, score in zip(bars, probs_filtered):
            width = bar.get_width()
            label_color = 'white' if score > 0.7 else 'black'
            self.ax.text(width + 0.02, bar.get_y() + bar.get_height()/2, f"{score:.2f}", 
                        va='center', fontsize=10, color=label_color, fontweight='bold')

        self.fig.tight_layout()
        self.canvas.draw()

        # Highlight medical terms in the input text area with animation
        self.highlight_medical_entities(input_text)
        
        self.status_bar.config(text="Prediction complete")


def main():
    root = tk.Tk()
    model_path = "logreg_model.joblib"
    vectorizer_prefix = "feature_extractor"
    mlb_path = "mlb.joblib"
    
    # Set window icon if available
    try:
        img = Image.open('icon.png')  # Replace with your icon path if available
        photo = ImageTk.PhotoImage(img)
        root.wm_iconphoto(True, photo)
    except:
        pass
        
    app = ICDCodePredictorGUI(root, model_path, vectorizer_prefix, mlb_path)
    root.mainloop()


if __name__ == "__main__":
    main()