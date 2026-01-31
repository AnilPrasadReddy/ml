import os
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.svm import SVC

from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
from tensorflow.keras.models import Model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ======================= GUI SETUP ==========================
main = tk.Tk()
main.title("Image Forgery Detection Based on Fusion of Lightweight Deep Learning Models")
main.geometry("1200x700")
main.config(bg="LightSteelBlue1")

# ================== GLOBAL VARIABLES ========================
au_path = ""
tp_path = ""

X, Y = [], []
X_train = X_test = y_train = y_test = None
fusion_model_trained = False
fusion_svm = None

accuracy, precision, recall, fscore = [], [], [], []
labels = ["Authentic", "Forged"]

# ===================== FUNCTIONS ============================

def uploadDataset():
    global au_path, tp_path
    folder = filedialog.askdirectory()

    if folder.endswith("Au"):
        au_path = folder
        text.insert(tk.END, "Authentic (Au) Dataset Loaded\n")
    elif folder.endswith("Tp"):
        tp_path = folder
        text.insert(tk.END, "Tampered (Tp) Dataset Loaded\n")
    else:
        messagebox.showerror("Error", "Please select Au or Tp folder only")

def preprocessDataset():
    global X, Y

    if au_path == "" or tp_path == "":
        messagebox.showerror("Error", "Please load BOTH Au and Tp folders")
        return

    X.clear()
    Y.clear()

    for label, folder in enumerate([au_path, tp_path]):
        for file in os.listdir(folder):
            img_path = os.path.join(folder, file)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, (224, 224))
                img = preprocess_input(img)
                X.append(img)
                Y.append(label)

    X = np.array(X)
    Y = np.array(Y)

    text.insert(tk.END, f"Total Images Loaded: {len(X)}\n\n")

def getMetrics(pred, true, name):
    a = accuracy_score(true, pred) * 100
    p = precision_score(true, pred, average="macro", zero_division=0) * 100
    r = recall_score(true, pred, average="macro", zero_division=0) * 100
    f = f1_score(true, pred, average="macro", zero_division=0) * 100

    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)

    text.insert(tk.END, f"{name} Accuracy  : {a:.2f}%\n")
    text.insert(tk.END, f"{name} Precision : {p:.2f}%\n")
    text.insert(tk.END, f"{name} Recall    : {r:.2f}%\n")
    text.insert(tk.END, f"{name} F1-Score  : {f:.2f}%\n\n")

def fusionModel():
    global X_train, X_test, y_train, y_test, fusion_svm, fusion_model_trained

    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    model1 = MobileNetV2(weights="imagenet", include_top=True)
    model2 = EfficientNetB0(weights="imagenet", include_top=True)
    model3 = MobileNetV2(weights="imagenet", include_top=True)

    models = [
        ("MobileNetV2-1", model1),
        ("EfficientNetB0", model2),
        ("MobileNetV2-2", model3),
    ]

    train_features = []
    test_features = []

    for name, model in models:
        preds = np.argmax(model.predict(X_test), axis=1)
        preds = np.where(preds > 0, 1, 0)

        getMetrics(preds, y_test, name)

        extractor = Model(model.input, model.layers[-2].output)
        train_features.append(extractor.predict(X_train))
        test_features.append(extractor.predict(X_test))

    X_train = np.hstack(train_features)
    X_test = np.hstack(test_features)

    text.insert(tk.END, "Fusion Feature Extraction Completed\n\n")

def finetuneSVM():
    global fusion_svm, fusion_model_trained

    fusion_svm = SVC(kernel="rbf")
    fusion_svm.fit(X_train, y_train)
    pred = fusion_svm.predict(X_test)

    getMetrics(pred, y_test, "Fusion SVM")

    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt="d",
                xticklabels=labels,
                yticklabels=labels)
    plt.title("Fusion SVM Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    fusion_model_trained = True

def uploadTestImage():
    global fusion_model_trained, fusion_svm

    if not fusion_model_trained:
        messagebox.showerror("Error", "Please train Fusion SVM first")
        return

    file_path = filedialog.askopenfilename()
    img = cv2.imread(file_path)

    if img is None:
        messagebox.showerror("Error", "Invalid image")
        return

    img = cv2.resize(img, (224, 224))
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)

    # Use same models for feature extraction
    model1 = MobileNetV2(weights="imagenet", include_top=True)
    model2 = EfficientNetB0(weights="imagenet", include_top=True)
    model3 = MobileNetV2(weights="imagenet", include_top=True)

    extractor1 = Model(model1.input, model1.layers[-2].output)
    extractor2 = Model(model2.input, model2.layers[-2].output)
    extractor3 = Model(model3.input, model3.layers[-2].output)

    f1 = extractor1.predict(img)
    f2 = extractor2.predict(img)
    f3 = extractor3.predict(img)

    fused = np.hstack((f1, f2, f3))

    pred = fusion_svm.predict(fused)[0]
    result = "Authentic" if pred == 0 else "Forged"

    messagebox.showinfo("Result", f"Image is {result}")

def siftSVM():
    sift = cv2.SIFT_create()
    sift_X, sift_Y = [], []

    for i, img in enumerate(X):
        gray = cv2.cvtColor(
            ((img + 1) * 127.5).astype(np.uint8), cv2.COLOR_BGR2GRAY
        )
        kp, des = sift.detectAndCompute(gray, None)
        if des is not None:
            vec = des.flatten()
            vec = np.pad(vec, (0, max(0, 500 - len(vec))))[:500]
            sift_X.append(vec)
            sift_Y.append(Y[i])

    sift_X = np.array(sift_X)
    sift_Y = np.array(sift_Y)

    Xtr, Xte, ytr, yte = train_test_split(sift_X, sift_Y, test_size=0.2)

    clf = SVC(kernel="rbf")
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)

    getMetrics(pred, yte, "SIFT + SVM")

def graph():
    df = pd.DataFrame({
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": fscore
    }, index=[
        "MobileNetV2-1",
        "EfficientNetB0",
        "MobileNetV2-2",
        "Fusion SVM",
        "SIFT + SVM"
    ])

    df.plot(kind="bar", figsize=(10, 5))
    plt.title("Performance Comparison")
    plt.ylabel("Percentage")
    plt.xticks(rotation=0)
    plt.show()

def close():
    main.destroy()

# ====================== GUI ================================

font = ("Times New Roman", 14, "bold")

tk.Label(
    main,
    text="Image Forgery Detection Based on Fusion of Lightweight Deep Learning Models",
    font=font,
    bg="DarkGoldenrod1",
    width=120,
    height=2
).pack()

tk.Button(main, text="Upload Dataset", command=uploadDataset).place(x=50, y=100)
tk.Button(main, text="Preprocess Dataset", command=preprocessDataset).place(x=50, y=150)
tk.Button(main, text="Generate Fusion Model", command=fusionModel).place(x=50, y=200)
tk.Button(main, text="Fusion SVM", command=finetuneSVM).place(x=50, y=250)
tk.Button(main, text="Upload Test Image", command=uploadTestImage).place(x=50, y=300)
tk.Button(main, text="SIFT + SVM", command=siftSVM).place(x=50, y=350)
tk.Button(main, text="Comparison Graph", command=graph).place(x=50, y=400)
tk.Button(main, text="Exit", command=close).place(x=50, y=450)

text = tk.Text(main, height=25, width=100)
text.place(x=350, y=100)

main.mainloop()
