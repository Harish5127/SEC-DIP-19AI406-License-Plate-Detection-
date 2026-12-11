# EXPERIMENT: RUSSIAN LICENSE PLATE DETECTION AND BLURRING USING HAAR CASCADE

**Name:** Harish R  
**Register No:** 212224230085

## 1. AIM

To detect Russian vehicle license plates from an input image using the Haar Cascade classifier and blur the detected license plate regions using the median blur technique in Python and OpenCV.

## 2. SOFTWARE USED

1. Programming Language – Python
2. IDE – Jupyter Notebook
3. Operating System – Windows 11
4. OpenCV – Image processing and license plate detection
5. NumPy – Image array manipulation
6. Matplotlib – Image visualization
7. Haar Cascade XML – Pre-trained license plate detection classifier

## 3. ALGORITHM

1. Start the program.
2. Import OpenCV, Matplotlib and NumPy libraries.
3. Read the input vehicle image using `cv2.imread()`.
4. Define a display function to convert BGR images into RGB format.
5. Load the Russian license plate Haar Cascade XML classifier.
6. Convert the input image into grayscale.
7. Detect license plates using the `detectMultiScale()` function.
8. Obtain the coordinates (x, y, w, h) of the detected license plates.
9. Draw green rectangular bounding boxes around the detected plates.
10. Extract the license plate region using NumPy slicing.
11. Apply median blur using `cv2.medianBlur()` with a kernel size of 15.
12. Replace the original license plate region with the blurred region.
13. Display the final processed image.
14. Stop the program.

## 4. PROGRAM

### Step 1: Import Libraries

```python
import cv2
import matplotlib.pyplot as plt
import numpy as np
```

### Step 2: Read the Input Image

```python
# Read the car image
img = cv2.imread(r"C:\Users\admin\Digital-mage-Processing-using-OpenCV--main\workshop5\SEC-DIP-19AI406-License-Plate-Detection-\car_plate2.jpg")

# Check image loading
if img is None:
    raise FileNotFoundError("Image not found. Check the file path.")
```

### Step 3: Display the Image

```python
def display(img):
    # Convert BGR image to RGB for Matplotlib
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Display image
    plt.figure(figsize=(10, 6))
    plt.imshow(img_rgb)
    plt.axis('off')
    plt.show()

display(img)
```

### Step 4: Load Haar Cascade XML File

```python
# Load Russian license plate Haar Cascade
plate_cascade = cv2.CascadeClassifier(
    r"C:\Users\admin\Digital-mage-Processing-using-OpenCV--main\workshop5\SEC-DIP-19AI406-License-Plate-Detection-\haarcascade_licence_plate_rus_16stages.xml"
)

# Check classifier loading
if plate_cascade.empty():
    raise FileNotFoundError("Haar Cascade XML file not found.")
```

### Step 5: Detect License Plate and Draw Rectangle

```python
def detect_plate(img):

    # Create a copy of the image
    img_copy = img.copy()

    # Convert image to grayscale
    gray = cv2.cvtColor(img_copy, cv2.COLOR_BGR2GRAY)

    # Detect license plates
    plates = plate_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4
    )

    # Draw rectangle around detected plates
    for (x, y, w, h) in plates:
        cv2.rectangle(
            img_copy,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )

    return img_copy


# Detect and display license plate
result = detect_plate(img)
display(result)
```

### Step 6: Detect and Blur License Plate

```python
def detect_and_blur_plate(img):

    # Create a copy of the original image
    img_copy = img.copy()

    # Convert image to grayscale
    gray = cv2.cvtColor(img_copy, cv2.COLOR_BGR2GRAY)

    # Detect license plates
    plates = plate_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4
    )

    # Blur each detected license plate
    for (x, y, w, h) in plates:

        # Extract Region of Interest (ROI)
        roi = img_copy[y:y+h, x:x+w]

        # Apply median blur
        blurred_roi = cv2.medianBlur(roi, 15)

        # Replace original plate region with blurred region
        img_copy[y:y+h, x:x+w] = blurred_roi

    return img_copy


# Detect and blur the license plate
result = detect_and_blur_plate(img)

# Display final output
display(result)
```

### Step 7: Save the Final Output

```python
# Save the blurred image
cv2.imwrite("blurred_result.jpg", result)

print("License plate detection and blurring completed successfully!")
print("Output saved as blurred_result.jpg")
```

## 5. OUTPUT

The following outputs are obtained after executing the program:

**Output 1: Original Input Image**


![alt text](image.png)

The original vehicle image is loaded and displayed using Matplotlib.




**Output 2: License Plate Detection**


![alt text](image-1.png)


The Haar Cascade classifier detects the license plate and displays a green rectangular bounding box around the detected region.

**Output 3: Final License Plate Blurring**


![alt text](image-2.png)


The detected license plate region is extracted and blurred using the median blur technique. The final processed image is displayed and saved as `blurred_result.jpg`.



## 6. RESULT

Thus, Russian vehicle license plate detection and blurring were implemented successfully using Python, OpenCV and the Haar Cascade classifier. The license plate region was identified using the `detectMultiScale()` function, and the detected region was blurred using the median blur technique. The final processed image was displayed successfully.