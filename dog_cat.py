import numpy as np
import cv2
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model
import threading

model = load_model(r"C:\Users\HP\OneDrive\Desktop\jupyter1\DL\neuralnetwork\vgg16_dog_vs_cat.h5")
classes = ["Cat", "Dog"]

def classify_image():
    global img_label, result_label

    file_path = filedialog.askopenfilename(filetypes=[("Image files", ".jpg;.png;*.jpeg")])
    if not file_path:
        return

    img = Image.open(file_path).convert("RGB").resize((150,150))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0) 

    print(f"Image shape: {img_array.shape}")

    prediction = model.predict(img_array)
    result = classes[np.argmax(prediction)]

    img_display = img.resize((200, 200))
    img_tk = ImageTk.PhotoImage(img_display)

    img_label.config(image=img_tk)
    img_label.image = img_tk

    result_label.config(text=f"Prediction: {result}", font=("Arial", 14, "bold"))

def classify_thread():
    threading.Thread(target=classify_image).start()

root = tk.Tk()
root.title("Cat vs Dog Classifier")
root.geometry("400x500")

heading = tk.Label(root, text="Image Classification", font=("Arial", 16, "bold"))
heading.pack(pady=10)

btn_select = tk.Button(root, text="Choose Image", command=classify_thread, font=("Arial", 12))
btn_select.pack(pady=10)

img_label = tk.Label(root)
img_label.pack()

result_label = tk.Label(root, text="", font=("Arial", 14))
result_label.pack(pady=10)

root.mainloop()







