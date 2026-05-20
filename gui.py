import tkinter as tk
from tkinter import messagebox

import numpy as np
import joblib

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.image as mpimg


# Load Models

try:
    dt_model = joblib.load("models/decision_tree.pkl")
    cluster_model = joblib.load("models/cluster.pkl")
    reg_model = joblib.load("models/regression.pkl")
    scaler = joblib.load("models/scaler.pkl")

except:
    print("Please train models first using train.py")
    exit()


# GUI Window

window = tk.Tk()

window.title("Smart Agriculture Decision Support System")

window.geometry("1200x700")

window.configure(bg="#dff0d8")


# Title

heading = tk.Label(
    window,
    text="Smart Agriculture Decision Support System",
    font=("Arial", 20, "bold"),
    bg="#dff0d8",
    fg="green"
)

heading.pack(pady=10)


# Input Frame

input_frame = tk.Frame(window, bg="#dff0d8")

input_frame.pack(side=tk.LEFT, padx=20)


labels = [
    "Nitrogen",
    "Phosphorus",
    "Potassium",
    "Temperature",
    "Humidity",
    "pH",
    "Rainfall"
]

entries = []


for label in labels:

    tk.Label(
        input_frame,
        text=label,
        font=("Arial", 12),
        bg="#dff0d8"
    ).pack(pady=5)

    entry = tk.Entry(input_frame, width=20)

    entry.pack(pady=5)

    entries.append(entry)


# Result Labels

crop_result = tk.Label(
    input_frame,
    text="Crop Recommendation: ",
    font=("Arial", 12, "bold"),
    bg="#dff0d8"
)

crop_result.pack(pady=10)


cluster_result = tk.Label(
    input_frame,
    text="Soil Cluster: ",
    font=("Arial", 12, "bold"),
    bg="#dff0d8"
)

cluster_result.pack(pady=10)


yield_result = tk.Label(
    input_frame,
    text="Predicted Yield: ",
    font=("Arial", 12, "bold"),
    bg="#dff0d8"
)

yield_result.pack(pady=10)


guidance_result = tk.Label(
    input_frame,
    text="Agronomic Guidance: ",
    font=("Arial", 11),
    bg="#dff0d8",
    wraplength=300,
    justify="left"
)

guidance_result.pack(pady=10)


# Prediction Function

def predict():

    try:

        values = [float(entry.get()) for entry in entries]

        data = np.array([values])

        scaled_data = scaler.transform(data)

        crop = dt_model.predict(scaled_data)[0]

        cluster = cluster_model.predict(scaled_data)[0]

        yield_prediction = reg_model.predict(scaled_data)[0]


        # Guidance mapping
        guidance = {
            0: "High fertility zone suitable for cereals.",
            1: "Moderate irrigation recommended.",
            2: "Nutrient balancing and soil treatment required."
        }


        crop_result.config(
            text=f"Crop Recommendation: {crop}"
        )

        cluster_result.config(
            text=f"Soil Cluster: {cluster}"
        )

        yield_result.config(
            text=f"Predicted Yield: {yield_prediction:.2f} tons/hectare"
        )

        guidance_result.config(
            text=f"Agronomic Guidance: {guidance[cluster]}"
        )


    except Exception as e:

        messagebox.showerror(
            "Error",
            str(e)
        )


# Buttons

button_frame = tk.Frame(input_frame, bg="#dff0d8")

button_frame.pack(pady=20)


predict_button = tk.Button(
    button_frame,
    text="Predict",
    command=predict,
    bg="green",
    fg="white",
    width=15
)

predict_button.grid(row=0, column=0, padx=10)


clear_button = tk.Button(
    button_frame,
    text="Clear",
    command=lambda: [entry.delete(0, tk.END) for entry in entries],
    bg="orange",
    fg="white",
    width=15
)

clear_button.grid(row=0, column=1, padx=10)


exit_button = tk.Button(
    button_frame,
    text="Exit",
    command=window.destroy,
    bg="red",
    fg="white",
    width=15
)

exit_button.grid(row=0, column=2, padx=10)


# Visualization Frame

visual_frame = tk.Frame(window, bg="white")

visual_frame.pack(side=tk.RIGHT, padx=20)


# Display Graph Images

image_paths = [
    "results/feature_importance.png",
    "results/cluster_plot.png",
    "results/residual_plot.png"
]


for img_path in image_paths:

    try:

        fig = Figure(figsize=(3, 2))

        ax = fig.add_subplot(111)

        img = mpimg.imread(img_path)

        ax.imshow(img)

        ax.axis('off')

        canvas = FigureCanvasTkAgg(fig, master=visual_frame)

        canvas.draw()

        canvas.get_tk_widget().pack(pady=10)

    except:

        pass


# Run GUI
window.mainloop()