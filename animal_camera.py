import queue
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import ttk

import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO


ANIMALS = {
    "Bird": 14, "Cat": 15, "Dog": 16, "Horse": 17, "Sheep": 18,
    "Cow": 19, "Elephant": 20, "Bear": 21, "Zebra": 22, "Giraffe": 23,
}
PHOTO_FOLDER = Path(__file__).resolve().parent / "photos"
PHOTO_DELAY = 10


class AnimalCamera:
    def __init__(self, root):
        self.root = root
        root.title("Animal Camera")
        root.geometry("760x650")

        controls = ttk.Frame(root, padding=10)
        controls.pack(fill="x")
        ttk.Label(controls, text="Detect:").pack(side="left")
        self.animal = tk.StringVar(value="All supported animals")
        self.dropdown = ttk.Combobox(controls, textvariable=self.animal, state="readonly",
                                     values=["All supported animals"] + list(ANIMALS), width=23)
        self.dropdown.pack(side="left", padx=8)
        self.start_button = ttk.Button(controls, text="Start camera", command=self.start)
        self.start_button.pack(side="left", padx=4)
        self.stop_button = ttk.Button(controls, text="Stop camera", command=self.stop, state="disabled")
        self.stop_button.pack(side="left")

        self.preview = ttk.Label(root, text="Choose an animal and start the camera.", anchor="center")
        self.preview.pack(expand=True, fill="both", padx=10, pady=10)
        self.status = tk.StringVar(value="Photos will be saved in the photos folder.")
        ttk.Label(root, textvariable=self.status, padding=10, wraplength=700).pack(fill="x")

        self.messages = queue.Queue(maxsize=3)
        self.running = threading.Event()
        self.worker = None
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(50, self.show_updates)

    def start(self):
        if self.worker and self.worker.is_alive():
            return
        selected = self.animal.get()
        classes = list(ANIMALS.values()) if selected == "All supported animals" else [ANIMALS[selected]]
        self.running.set()
        self.start_button.config(state="disabled")
        self.dropdown.config(state="disabled")
        self.stop_button.config(state="normal")
        self.status.set("Starting camera and loading the model. The first run may download it.")
        self.worker = threading.Thread(target=self.run_camera, args=(classes,), daemon=True)
        self.worker.start()

    def stop(self):
        self.running.clear()
        self.stop_button.config(state="disabled")
        self.status.set("Stopping camera...")

    def send(self, kind, value):
        try:
            self.messages.put_nowait((kind, value))
        except queue.Full:
            if kind != "frame":
                self.messages.get_nowait()
                self.messages.put_nowait((kind, value))

    def run_camera(self, classes):
        camera = None
        try:
            model = YOLO("yolo11n.pt")
            if not self.running.is_set():
                return
            camera = cv2.VideoCapture(0)
            if not camera.isOpened():
                raise RuntimeError("Couldn't open the camera. Check your camera permissions and try again.")

            last_photo = 0
            while self.running.is_set():
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Couldn't read from the camera.")

                result = model.predict(frame, classes=classes, conf=0.5, verbose=False)[0]
                marked = result.plot()
                if len(result.boxes) and time.monotonic() - last_photo >= PHOTO_DELAY:
                    PHOTO_FOLDER.mkdir(exist_ok=True)
                    name = datetime.now().strftime("animal_%Y-%m-%d_%H-%M-%S_%f.jpg")
                    if not cv2.imwrite(str(PHOTO_FOLDER / name), marked):
                        raise RuntimeError("Couldn't save a photo. Check the photos folder permissions.")
                    last_photo = time.monotonic()
                    self.send("status", "Saved " + name)

                rgb = cv2.cvtColor(marked, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb)
                image.thumbnail((720, 520))
                self.send("frame", image)
        except Exception as error:
            self.send("status", "Camera stopped: " + str(error))
        finally:
            if camera is not None:
                camera.release()
            self.running.clear()
            self.send("stopped", None)

    def show_updates(self):
        while not self.messages.empty():
            kind, value = self.messages.get_nowait()
            if kind == "frame":
                self.image = ImageTk.PhotoImage(value)
                self.preview.config(image=self.image, text="")
            elif kind == "status":
                self.status.set(value)
            elif kind == "stopped":
                self.start_button.config(state="normal")
                self.dropdown.config(state="readonly")
                self.stop_button.config(state="disabled")
                if self.status.get() == "Stopping camera...":
                    self.status.set("Camera stopped.")
        self.root.after(50, self.show_updates)

    def close(self):
        self.running.clear()
        self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    app = AnimalCamera(window)
    window.mainloop()
