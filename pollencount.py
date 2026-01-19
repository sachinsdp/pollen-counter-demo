import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk


class PollenCounterGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Pollen Counter – Circular Detection (OpenCV)")
        self.root.geometry("1000x700")

        self.image_path = None
        self.result_image = None

        # ---------- Controls ----------
        top = tk.Frame(root)
        top.pack(pady=10)

        tk.Button(top, text="Load Image", command=self.load_image, width=15).grid(row=0, column=0, padx=10)

        tk.Label(top, text="Detection Sensitivity (Low → High)").grid(row=0, column=1)

        self.sensitivity = tk.DoubleVar(value=0.6)
        tk.Scale(
            top,
            from_=0.4,
            to=0.9,
            resolution=0.01,
            orient=tk.HORIZONTAL,
            length=250,
            variable=self.sensitivity
        ).grid(row=0, column=2, padx=10)

        tk.Button(top, text="Run Detection", command=self.run_detection, width=15).grid(row=0, column=3, padx=10)
        tk.Button(top, text="Save Result", command=self.save_result, width=15).grid(row=0, column=4, padx=10)

        self.count_label = tk.Label(root, text="Detected pollen grains: 0", font=("Arial", 14))
        self.count_label.pack(pady=5)

        self.image_panel = tk.Label(root)
        self.image_panel.pack(pady=10)

    # ---------- Load Image ----------
    def load_image(self):
        self.image_path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.png *.tif *.bmp")]
        )
        if self.image_path:
            img = Image.open(self.image_path)
            img.thumbnail((900, 500))
            self.tk_img = ImageTk.PhotoImage(img)
            self.image_panel.config(image=self.tk_img)
            self.count_label.config(text="Detected pollen grains: 0")

    # ---------- Detection Logic ----------
    def run_detection(self):
        if not self.image_path:
            messagebox.showerror("Error", "Please load an image first.")
            return

        img = cv2.imread(self.image_path)
        output = img.copy()

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Contrast enhancement (CRITICAL for your image type)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        # Smooth but preserve edges
        blurred = cv2.GaussianBlur(gray, (9, 9), 1.5)

        # Sensitivity → Hough threshold
        param2 = int(30 + 40 * (1 - self.sensitivity.get()))

        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=120,
            param1=100,
            param2=param2,
            minRadius=55,
            maxRadius=90
        )

        count = 0
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for x, y, r in circles[0]:
                cv2.circle(output, (x, y), r, (0, 255, 0), 2)
                cv2.circle(output, (x, y), 2, (0, 0, 255), 2)
                count += 1

        self.result_image = output
        self.count_label.config(text=f"Detected pollen grains: {count}")

        display = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        display = Image.fromarray(display)
        display.thumbnail((900, 500))
        self.tk_img = ImageTk.PhotoImage(display)
        self.image_panel.config(image=self.tk_img)

    # ---------- Save Result ----------
    def save_result(self):
        if self.result_image is None:
            messagebox.showerror("Error", "No result to save.")
            return

        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPG", "*.jpg")]
        )
        if path:
            cv2.imwrite(path, self.result_image)
            messagebox.showinfo("Saved", f"Saved to:\n{path}")


# ---------- Run ----------
if __name__ == "__main__":
    root = tk.Tk()
    app = PollenCounterGUI(root)
    root.mainloop()
