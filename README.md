# Crop Recommendation System

![Crop Recommendation](static/crop.png)

A machine learning web application that recommends the most suitable crop to cultivate based on soil metrics and environmental conditions. By leveraging a Random Forest Classifier and a user-friendly Flask interface, this tool helps farmers and agricultural enthusiasts make data-driven planting decisions.

## Features

- **Soil & Weather Analysis:** Takes inputs for Nitrogen (N), Phosphorus (P), Potassium (K), Temperature, Humidity, pH, and Rainfall.
- **High Accuracy ML Model:** Utilizes a trained Random Forest model that can predict one of 22 different crops with ~99% accuracy.
- **Web Interface:** A simple and intuitive web interface built using Flask, HTML, and CSS.
- **Proper Preprocessing:** Incorporates robust data scaling (`MinMaxScaler` and `StandardScaler`) to ensure prediction integrity matches the training environment.

## Project Structure

- `app.py`: The main Flask application script that handles web routing, input processing, and model inference.
- `Crop_Recommend_Sys.ipynb`: The Jupyter Notebook containing exploratory data analysis (EDA), data preprocessing, model training, evaluation, and exporting.
- `Crop_recommendation.csv`: The agricultural dataset containing historical data for 22 different crops.
- `model.pkl`: The serialized Random Forest Classifier model.
- `minmaxscaler.pkl` & `standscaler.pkl`: The serialized scalers used to preprocess the user inputs before feeding them to the model.
- `templates/`: Directory containing the `index.html` file for the web interface.
- `static/`: Directory containing static assets like CSS and images.

## Supported Crops
The model is capable of recommending the following 22 crops:
Rice, Maize, Chickpea, Kidneybeans, Pigeonpeas, Mothbeans, Mungbean, Blackgram, Lentil, Pomegranate, Banana, Mango, Grapes, Watermelon, Muskmelon, Apple, Orange, Papaya, Coconut, Cotton, Jute, and Coffee.

## Installation and Setup

1. **Clone the repository or navigate to the project directory:**
   ```bash
   cd dCrop_Recommendation_SYS
   ```

2. **Ensure you have the required dependencies installed.**
   You can install the necessary packages using pip (make sure you are in your active environment, e.g., `ai_env`):
   ```bash
   pip install pandas numpy scikit-learn flask
   ```

3. **Run the Flask application:**
   ```bash
   python app.py
   ```

4. **Access the application:**
   Open your web browser and go to:
   `http://127.0.0.1:5000`

## How to Use
1. Open the web interface.
2. Enter the current conditions for your soil and environment (e.g., Nitrogen level, Temperature, Rainfall, etc.).
3. Click the **Predict** button.
4. The system will output the best crop recommendation for your specific conditions!

## Technologies Used
- **Language:** Python
- **Machine Learning:** Scikit-Learn (Random Forest, Preprocessing)
- **Data Manipulation:** Pandas, NumPy
- **Web Framework:** Flask
- **Frontend:** HTML, CSS
