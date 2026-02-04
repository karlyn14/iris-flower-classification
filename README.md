# Iris Flower Classification Project

## Overview
This project implements a machine learning classification system to identify iris flower species (Setosa, Versicolor, and Virginica) based on their physical measurements of petals and sepals.

## Dataset
The project uses the classic Iris dataset from scikit-learn, which contains:
- 150 samples (50 per species)
- 4 features: sepal length, sepal width, petal length, petal width
- 3 target classes: setosa, versicolor, virginica

## Project Structure
```
iris_classification/
│
├── iris_analysis.py          # Main analysis script
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Setup Instructions

### 1. Install Dependencies
Make sure you have Python 3.8+ installed, then run:

```bash
pip install -r requirements.txt
```

### 2. Run the Analysis
Simply execute the main script:

```bash
python iris_analysis.py
```

## What the Script Does

1. **Data Loading & Exploration**
   - Loads the Iris dataset
   - Displays basic statistics and information
   - Checks for missing values

2. **Data Visualization**
   - Creates pairplots showing relationships between features
   - Generates box plots for feature distributions
   - Produces correlation heatmap
   - Creates histograms for each feature

3. **Data Preparation**
   - Splits data into 80% training and 20% testing
   - Applies feature scaling using StandardScaler

4. **Model Training**
   - Trains three different classifiers:
     - Logistic Regression
     - K-Nearest Neighbors (k=5)
     - Decision Tree
   
5. **Model Evaluation**
   - Calculates accuracy, precision, recall, and F1-score
   - Generates confusion matrices for each model
   - Compares model performances

6. **Results Visualization**
   - Creates comparison charts
   - Saves all visualizations as PNG files

## Output Files

After running the script, you'll get:
- `pairplot.png` - Pairwise feature relationships
- `boxplots.png` - Feature distributions by species
- `correlation_heatmap.png` - Feature correlation matrix
- `histograms.png` - Individual feature distributions
- `confusion_matrices.png` - Confusion matrices for all models
- `model_comparison.png` - Bar chart comparing model accuracies

## Expected Results

All three models typically achieve very high accuracy (>95%) on the Iris dataset, as it's a relatively simple classification problem with well-separated classes.

## Skills Demonstrated
- Data loading and exploratory data analysis
- Data visualization using matplotlib and seaborn
- Train-test split methodology
- Feature scaling and preprocessing
- Multiple classification algorithms
- Model evaluation using various metrics
- Result interpretation and comparison

## Notes
- The random_state parameter is set to 42 for reproducibility
- Feature scaling is applied for Logistic Regression and KNN
- Decision Tree doesn't require scaling but uses max_depth=4 to prevent overfitting

## Author
Internship Project - February 2026
