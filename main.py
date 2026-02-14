import tkinter as tk
from tkinter import messagebox
from tkinter import filedialog
from PIL import Image, ImageTk
import torch
from diffusers import StableDiffusionPipeline
from datetime import datetime
import os
import threading

# -------------------------------
# Configuration
# -------------------------------
MODEL_ID = "runwayml/stable-diffusion-v1-5"
OUTPUT_DIR = "generated_images"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading model... Please wait...")

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    safety_checker=None
)

pipe = pipe.to(device)

# Low VRAM optimization
if device == "cuda":
    pipe.enable_attention_slicing()
else:
    pipe.enable_attention_slicing()

print("Model loaded successfully!")

# -------------------------------
# Tkinter GUI Setup
# -------------------------------
root = tk.Tk()
root.title("AI Text-to-Image Compiler")
root.geometry("700x750")
root.configure(bg="#1e1e1e")

title_label = tk.Label(root, text="AI Text-to-Image Generator",
                       font=("Arial", 20, "bold"),
                       bg="#1e1e1e", fg="white")
title_label.pack(pady=10)

prompt_label = tk.Label(root, text="Enter Prompt:",
                        font=("Arial", 12),
                        bg="#1e1e1e", fg="white")
prompt_label.pack()

prompt_entry = tk.Text(root, height=4, width=60)
prompt_entry.pack(pady=10)

image_label = tk.Label(root, bg="#1e1e1e")
image_label.pack(pady=10)

status_label = tk.Label(root, text="Ready",
                        bg="#1e1e1e", fg="lightgreen")
status_label.pack(pady=5)


# -------------------------------
# Generate Function
# -------------------------------
def generate_image():
    prompt = prompt_entry.get("1.0", tk.END).strip()

    if prompt == "":
        messagebox.showwarning("Warning", "Please enter a prompt.")
        return

    status_label.config(text="Generating image... Please wait", fg="yellow")
    root.update()

    try:
        image = pipe(
            prompt,
            num_inference_steps=25,
            guidance_scale=7.5,
            height=512,
            width=512
        ).images[0]

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(OUTPUT_DIR, f"image_{timestamp}.png")
        image.save(filename)

        # Resize for preview
        preview = image.resize((400, 400))
        tk_image = ImageTk.PhotoImage(preview)

        image_label.config(image=tk_image)
        image_label.image = tk_image

        status_label.config(text=f"Saved: {filename}", fg="lightgreen")

    except Exception as e:
        messagebox.showerror("Error", str(e))
        status_label.config(text="Error occurred", fg="red")


# Run generation in separate thread (Prevents UI freeze)
def threaded_generate():
    thread = threading.Thread(target=generate_image)
    thread.start()


generate_button = tk.Button(root,
                            text="Generate Image",
                            command=threaded_generate,
                            bg="#4CAF50",
                            fg="white",
                            font=("Arial", 12, "bold"),
                            width=20)
generate_button.pack(pady=15)

# -------------------------------
# Run Application
# -------------------------------
root.mainloop()
