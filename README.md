# Vehicle-Object-Detection-CNN
Computer Vision: Multi-Task CNN for Vehicle Detection & Localization

Business Objective
This project deploys a custom Convolutional Neural Network (CNN) to automate the detection, classification, and spatial localization of vehicles and pedestrians in raw image data. By simultaneously predicting object categories and bounding box coordinates, this architecture provides a foundational model for traffic monitoring, autonomous safety systems, and intelligent video analytics.

Data Pipeline & Preprocessing
Image Processing: Ingested raw image data and standardized the dataset by converting any grayscale images to RGB format and resizing all inputs to a uniform 224x224 resolution.
Label Management: Processed a comprehensive dataset containing bounding box annotations (x_min, y_min, x_max, y_max), establishing a focused training subset of 1,000 images. 
Classification Mapping: Mapped 11 unique object classes—including cars, articulated trucks, buses, pedestrians, and bicycles—into an indexed dictionary for categorical encoding.
<img width="532" height="562" alt="car detection" src="https://github.com/user-attachments/assets/a97e87c4-08df-44f9-8b16-9533caf39bb8" />

Technical Architecture
The model utilizes a multi-task learning framework built with TensorFlow/Keras to output two distinct predictions simultaneously: 
Shared Convolutional Base: Engineered a feature extraction pipeline using sequential 2D Convolutional and MaxPooling layers to effectively capture spatial hierarchies.
Classification Branch: A dense layer utilizing softmax activation to predict the specific vehicle_class, evaluated using sparse categorical crossentropy.  Localization Branch: A parallel linear dense layer outputting the four exact coordinates for the bounding_box, optimized using Mean Squared Error (MSE) and tracked via Mean Absolute Error (MAE).

Execution & Evaluation
Model Training: Compiled and trained the dual-output model using the Adam optimizer across a 50-epoch training cycle.
Inference & Visualization: Deployed the trained model on test data to predict object coordinates, utilizing Matplotlib and OpenCV to dynamically render red bounding boxes and classification labels directly onto the test images. 
