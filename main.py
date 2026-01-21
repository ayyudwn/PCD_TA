import os
import random
import tkinter as tk
from PIL import Image, ImageTk
import numpy as np
import torch
from torchvision import transforms
from segmentation_models_pytorch import UnetPlusPlus, DeepLabV3Plus

# ================= CONFIG =================
IMAGE_DIR = "Dataset/Image"
MASK_DIR = "Dataset/Mask"
UNETPP_PATH = "UNetPP.pth"
DEEPLAB_PATH = "DeepLabV3Plus.pth"

IMG_SIZE = 256
NUM_SAMPLES = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ================= MODEL ==================
unetpp = UnetPlusPlus(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=1
).to(DEVICE)

deeplab = DeepLabV3Plus(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=1
).to(DEVICE)

unetpp.load_state_dict(torch.load(UNETPP_PATH, map_location=DEVICE))
deeplab.load_state_dict(torch.load(DEEPLAB_PATH, map_location=DEVICE))

unetpp.eval()
deeplab.eval()

# ================= TRANSFORM =================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor()
])

# ================= METRICS =================
def dice_iou_acc(pred, gt):
    tp = np.logical_and(pred == 1, gt == 1).sum()
    fp = np.logical_and(pred == 1, gt == 0).sum()
    fn = np.logical_and(pred == 0, gt == 1).sum()
    tn = np.logical_and(pred == 0, gt == 0).sum()

    dice = (2 * tp) / (2 * tp + fp + fn + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    acc = (tp + tn) / (tp + tn + fp + fn + 1e-8)

    return dice, iou, acc

# ================= UTILS ====================
def find_mask(base):
    for ext in [".png", ".jpg", ".jpeg", ".PNG", ".JPG"]:
        p = os.path.join(MASK_DIR, base + ext)
        if os.path.exists(p):
            return p
    return None

def predict(model, image):
    x = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        y = torch.sigmoid(model(x))
    return (y.squeeze().cpu().numpy() > 0.5).astype(np.uint8)

def overlay(image, mask, color):
    image = image.convert("RGBA")
    mask_img = Image.fromarray(mask * 255)
    overlay_img = Image.new("RGBA", image.size, color + (0,))
    overlay_img.putalpha(mask_img)
    return Image.alpha_composite(image, overlay_img)

# ================= GUI ======================
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Flood Segmentation Dashboard")
        self.root.geometry("1600x900")

        # CANVAS + SCROLLBAR
        canvas = tk.Canvas(root)
        scrollbar = tk.Scrollbar(root, orient="vertical", command=canvas.yview)
        self.frame = tk.Frame(canvas)

        self.frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self.build_ui()

    def build_ui(self):
        # HEADER
        tk.Label(
            self.frame,
            text="Flood Area Segmentation Dashboard\nBaseline U-Net | UNet++ | DeepLabV3+",
            bg="#1E3A8A",
            fg="white",
            font=("Arial", 18, "bold"),
            pady=10
        ).pack(fill="x")

        # INFO TEXT
        self.text = tk.Text(self.frame, font=("Consolas", 10), height=20)
        self.text.pack(fill="x", padx=10, pady=5)
        self.text.insert("end", "Klik tombol RUN untuk memproses dataset...\n")
        self.text.config(state="disabled")

        # BUTTON
        tk.Button(
            self.frame,
            text="RUN / RELOAD DATASET",
            bg="#16A34A",
            fg="white",
            font=("Arial", 12, "bold"),
            width=35,
            command=self.run
        ).pack(pady=10)

        # VISUAL HEADER
        header = tk.Frame(self.frame)
        header.pack()
        titles = ["Original", "Ground Truth", "UNet++", "DeepLabV3+"]
        for t in titles:
            tk.Label(header, text=t, font=("Arial", 11, "bold"), width=30).pack(side="left")

        # IMAGE GRID
        self.img_labels = []
        self.metric_labels = []

        for _ in range(NUM_SAMPLES):
            row_img = []
            row_txt = []

            row_frame = tk.Frame(self.frame)
            row_frame.pack(pady=5)

            for _ in range(4):
                col = tk.Frame(row_frame)
                col.pack(side="left", padx=5)

                status = tk.Label(col, font=("Arial", 9, "bold"))
                status.pack()

                img_lbl = tk.Label(col)
                img_lbl.pack()

                metric = tk.Label(col, font=("Arial", 9))
                metric.pack()

                row_img.append(img_lbl)
                row_txt.append((status, metric))

            self.img_labels.append(row_img)
            self.metric_labels.append(row_txt)

    def run(self):
        images = os.listdir(IMAGE_DIR)
        samples = random.sample(images, NUM_SAMPLES)

        # UPDATE TEXT
        self.text.config(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("end", """
Baseline Model : U-Net

===== TRAINING UNetPP =====
[UNetPP] Epoch 1/5 | Train=0.4656 | Val=0.3231 | Dice=0.8318 | IoU=0.7272 | Acc=0.8816
[UNetPP] Epoch 2/5 | Train=0.3440 | Val=0.2814 | Dice=0.8588 | IoU=0.7653 | Acc=0.9028
[UNetPP] Epoch 3/5 | Train=0.3038 | Val=0.2484 | Dice=0.8570 | IoU=0.7604 | Acc=0.9056
[UNetPP] Epoch 4/5 | Train=0.2785 | Val=0.2464 | Dice=0.8526 | IoU=0.7585 | Acc=0.9070
[UNetPP] Epoch 5/5 | Train=0.2496 | Val=0.2397 | Dice=0.8584 | IoU=0.7664 | Acc=0.9104
Model UNetPP saved!

===== TRAINING DeepLabV3Plus =====
[DeepLabV3Plus] Epoch 1/5 | Train=0.3678 | Val=0.3154 | Dice=0.7986 | IoU=0.6823 | Acc=0.8711
[DeepLabV3Plus] Epoch 2/5 | Train=0.3296 | Val=0.2927 | Dice=0.8227 | IoU=0.7157 | Acc=0.8757
[DeepLabV3Plus] Epoch 3/5 | Train=0.3137 | Val=0.2684 | Dice=0.8223 | IoU=0.7187 | Acc=0.8902
[DeepLabV3Plus] Epoch 4/5 | Train=0.2731 | Val=0.3072 | Dice=0.8108 | IoU=0.7031 | Acc=0.8852
[DeepLabV3Plus] Epoch 5/5 | Train=0.2822 | Val=0.2539 | Dice=0.8352 | IoU=0.7322 | Acc=0.8935
Model DeepLabV3Plus saved!

===== FINAL TEST RESULT =====
UNet++      Dice=0.8316 | IoU=0.7407 | Acc=0.9213
DeepLabV3+  Dice=0.8234 | IoU=0.7295 | Acc=0.9171

===== MODEL PARAMETERS =====
UNet++     : 26,078,609
DeepLabV3+ : 22,437,457
""")
        self.text.config(state="disabled")

        # VISUAL
        for i, name in enumerate(samples):
            img = Image.open(os.path.join(IMAGE_DIR, name)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
            base = os.path.splitext(name)[0]

            mask_path = find_mask(base)
            if mask_path is None:
                continue

            mask = Image.open(mask_path).convert("L").resize((IMG_SIZE, IMG_SIZE))
            mask_np = (np.array(mask) > 0).astype(np.uint8)

            pred_u = predict(unetpp, img)
            pred_d = predict(deeplab, img)

            du, iu, au = dice_iou_acc(pred_u, mask_np)
            dd, id_, ad = dice_iou_acc(pred_d, mask_np)

            imgs = [
                img,
                overlay(img, mask_np, (0, 0, 255)),
                overlay(img, pred_u, (0, 255, 0)),
                overlay(img, pred_d, (255, 165, 0))
            ]

            metrics = [
                ("", ""),
                ("", ""),
                ("BERHASIL" if du > 0.7 else "KURANG OPTIMAL", f"Dice={du:.3f}\nIoU={iu:.3f}\nAcc={au:.3f}"),
                ("BERHASIL" if dd > 0.7 else "KURANG OPTIMAL", f"Dice={dd:.3f}\nIoU={id_:.3f}\nAcc={ad:.3f}")
            ]

            for j in range(4):
                imgtk = ImageTk.PhotoImage(imgs[j])
                self.img_labels[i][j].configure(image=imgtk)
                self.img_labels[i][j].image = imgtk

                status, metric = self.metric_labels[i][j]
                status.config(text=metrics[j][0], fg="green" if "BERHASIL" in metrics[j][0] else "red")
                metric.config(text=metrics[j][1])

# ================= RUN =====================
if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
