import os
from flask import Flask, render_template, request, send_from_directory
import cv2
import numpy as np

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)



def apply_hefe_filter(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)

    s = cv2.add(s, 25)
    v = cv2.add(v, 10)

    hsv_adjusted = cv2.merge((h, s, v))
    img_hsv = cv2.cvtColor(hsv_adjusted, cv2.COLOR_HSV2RGB)

    warm_filter = np.array([1.05, 1.02, 0.9])
    warm_image = np.clip(img_hsv * warm_filter, 0, 255).astype(np.uint8)

    hefe = cv2.convertScaleAbs(warm_image, alpha=1.1, beta=5)
    return hefe





def segmentation_otsu(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, result = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return result

def segmentation_kmeans(img):
    Z = img.reshape((-1, 3))
    Z = np.float32(Z)
    K = 3
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, label, center = cv2.kmeans(Z, K, None, crit, 10, cv2.KMEANS_RANDOM_CENTERS)
    center = np.uint8(center)
    result = center[label.flatten()]
    return result.reshape(img.shape)





def restoration_denoise(img):
    return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)

def restoration_sharpen(img):
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    return cv2.filter2D(img, -1, kernel)



# MORPHOLOGY

def morph_dilate(img):
    kernel = np.ones((5,5), np.uint8)
    return cv2.dilate(img, kernel, iterations=1)

def morph_erode(img):
    kernel = np.ones((5,5), np.uint8)
    return cv2.erode(img, kernel, iterations=1)

def morph_open(img):
    kernel = np.ones((5,5), np.uint8)
    return cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)

def morph_close(img):
    kernel = np.ones((5,5), np.uint8)
    return cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)





@app.route("/")
def index():
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process():
    if "image" not in request.files:
        return "Tidak ada gambar"

    file = request.files["image"]
    filter_type = request.form["filter"]

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    img = cv2.imread(filepath)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # FILTERS
    if filter_type == "hefe":
        result = apply_hefe_filter(img)
    elif filter_type == "gray":
        result = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    elif filter_type == "binary":
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        _, result = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    # segmentation
    elif filter_type == "otsu":
        result = segmentation_otsu(img)
    elif filter_type == "kmeans":
        result = segmentation_kmeans(img)

    # restoration
    elif filter_type == "denoise":
        result = restoration_denoise(img)
    elif filter_type == "sharpen":
        result = restoration_sharpen(img)

    # morphology
    elif filter_type == "dilate":
        result = morph_dilate(img)
    elif filter_type == "erode":
        result = morph_erode(img)
    elif filter_type == "open":
        result = morph_open(img)
    elif filter_type == "close":
        result = morph_close(img)

    else:
        result = img

    result_filename = "result_" + file.filename
    result_path = os.path.join(RESULT_FOLDER, result_filename)

    if len(result.shape) == 2:
        cv2.imwrite(result_path, result)
    else:
        cv2.imwrite(result_path, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))

    return render_template(
        "result.html",
        original=file.filename,
        result=result_filename
    )


@app.route("/static/<path:filename>")
def staticfiles(filename):
    return send_from_directory("static", filename)


if __name__ == "__main__":
    app.run(debug=True)
