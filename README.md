# Smart Agriculture: Plant Disease Detection Using Leaf Image Processing

## 1. Project Overview
This project is a simple smart agriculture application that identifies possible plant leaf diseases from an uploaded image. It uses image processing and a Convolutional Neural Network (CNN).

The user uploads a leaf image through a web page. The trained model analyses the image and displays the predicted class with a confidence score. A small colour analysis section also shows approximate green, yellow and brown areas in the image.

**Note:** This is an academic demonstration project. Its prediction may be wrong and should not be used as the only basis for crop treatment decisions.

## 2. Main Objectives
- Detect possible plant leaf diseases from images.
- Apply basic image preprocessing before prediction.
- Train a CNN model using labelled leaf images.
- Display the predicted class and confidence score.
- Provide a simple web interface for users.

## 3. Technologies Used
- Python
- Flask
- TensorFlow / Keras
- NumPy
- Pillow
- HTML and CSS

## 4. Project Structure

```text
smart-agriculture-plant-disease-detection/
│
├── app.py
├── image_utils.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── dataset/
│   ├── README.md
│   └── PlantVillage/
│       └── (put dataset class folders here)
│
├── models/
│   └── .gitkeep
│
├── static/
│   ├── style.css
│   └── uploads/
│       └── .gitkeep
│
└── templates/
    └── index.html
```

## 5. Dataset Setup
The training script expects a folder-based image dataset. PlantVillage is a commonly used public dataset for plant leaf disease research. Download a copy from a source you are permitted to use, then place its class folders inside `dataset/PlantVillage/`.

Expected example:

```text
dataset/
└── PlantVillage/
    ├── Apple___Apple_scab/
    │   ├── image1.jpg
    │   └── image2.jpg
    ├── Apple___Black_rot/
    │   ├── image1.jpg
    │   └── image2.jpg
    └── Tomato___healthy/
        ├── image1.jpg
        └── image2.jpg
```

Each class folder name becomes a prediction label. Keep the original class folder names. The dataset is not included in this GitHub project because it is large and may have separate usage terms.

## 6. Installation

Use Python 3.10 or 3.11. Create and activate a virtual environment.

### Windows
```bash
python -m venv venv
venv\\Scripts\\activate
```

### macOS / Linux
```bash
python3 -m venv venv
source venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## 7. Train the Model
After placing the dataset in the correct folder, run:

```bash
python train_model.py
```

The script creates these files:

- `models/plant_disease_model.keras`
- `models/class_names.json`

Training time depends on the computer and dataset size. A GPU is not required, but training may take longer on a CPU.

## 8. Run the Web Application
After training finishes, start the Flask application:

```bash
python app.py
```

Open this address in your browser:

```text
http://127.0.0.1:5000
```

Upload a clear JPG, JPEG or PNG leaf image to see the prediction.

## 9. How the Project Works
1. The user uploads a leaf image.
2. The application checks the file type and size.
3. The image is converted to RGB and resized to 128 × 128 pixels.
4. Pixel values are converted to a numerical array.
5. The CNN model predicts the image class.
6. The application displays the predicted class and confidence score.
7. Basic colour ratios are shown as an additional image-processing observation.

## 10. Important Notes
- Train the model before using the prediction feature.
- Do not upload the trained model or full dataset to GitHub unless you intend to share them and have checked their size and usage terms.
- The colour percentages are simple visual estimates, not a disease test.
- A high confidence score does not guarantee a correct prediction.
- For better results, use clear leaf images with good lighting and a suitable labelled dataset.

## 11. Future Improvements
- Add more crop types and disease classes.
- Improve accuracy using transfer learning.
- Add a page with general plant-care information reviewed by an agriculture expert.
- Deploy the application online.
- Store previous predictions in a database.

## 12. Author
Student Project – Smart Agriculture
