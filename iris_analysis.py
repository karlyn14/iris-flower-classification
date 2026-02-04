"""
Iris Flower Classification Project
Author: Internship Project
Date: February 2026

This script performs classification on the Iris dataset to predict species
based on sepal and petal measurements.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# Set style for better looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

def load_and_explore_data():
    """
    Load the iris dataset and convert to pandas DataFrame for easier handling
    """
    print("="*60)
    print("LOADING IRIS DATASET")
    print("="*60)
    
    iris = load_iris()
    
    # Create a DataFrame for easier manipulation
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species_name'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    
    print("\nDataset Shape:", df.shape)
    print("\nFirst few rows:")
    print(df.head())
    
    print("\nBasic Statistics:")
    print(df.describe())
    
    print("\nSpecies Distribution:")
    print(df['species_name'].value_counts())
    
    print("\nChecking for missing values:")
    print(df.isnull().sum())
    
    return df, iris

def visualize_data(df):
    """
    Create various visualizations to understand the dataset better
    """
    print("\n" + "="*60)
    print("CREATING VISUALIZATIONS")
    print("="*60)
    
    # 1. Pairplot to see relationships between features
    print("\nGenerating pairplot...")
    plt.figure()
    pairplot = sns.pairplot(df, hue='species_name', palette='Set2', 
                           markers=['o', 's', 'D'], diag_kind='hist')
    pairplot.fig.suptitle('Iris Dataset - Pairwise Relationships', y=1.02, fontsize=16)
    plt.savefig('pairplot.png', dpi=300, bbox_inches='tight')
    print("Saved: pairplot.png")
    plt.close()
    
    # 2. Box plots for each feature
    print("Generating box plots...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Distribution of Features by Species', fontsize=16, fontweight='bold')
    
    features = ['sepal length (cm)', 'sepal width (cm)', 
                'petal length (cm)', 'petal width (cm)']
    
    for idx, feature in enumerate(features):
        ax = axes[idx//2, idx%2]
        sns.boxplot(data=df, x='species_name', y=feature, ax=ax, palette='Set2')
        ax.set_title(f'{feature.title()}', fontsize=12)
        ax.set_xlabel('Species')
        ax.set_ylabel('Measurement (cm)')
    
    plt.tight_layout()
    plt.savefig('boxplots.png', dpi=300, bbox_inches='tight')
    print("Saved: boxplots.png")
    plt.close()
    
    # 3. Correlation heatmap
    print("Generating correlation heatmap...")
    plt.figure(figsize=(10, 8))
    correlation_matrix = df[features].corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Feature Correlation Matrix', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
    print("Saved: correlation_heatmap.png")
    plt.close()
    
    # 4. Histograms
    print("Generating histograms...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Feature Distributions', fontsize=16, fontweight='bold')
    
    for idx, feature in enumerate(features):
        ax = axes[idx//2, idx%2]
        for species in df['species_name'].unique():
            data = df[df['species_name'] == species][feature]
            ax.hist(data, alpha=0.6, label=species, bins=15)
        ax.set_xlabel(feature.title())
        ax.set_ylabel('Frequency')
        ax.legend()
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('histograms.png', dpi=300, bbox_inches='tight')
    print("Saved: histograms.png")
    plt.close()

def prepare_data(df):
    """
    Split data into training and testing sets
    """
    print("\n" + "="*60)
    print("PREPARING DATA FOR TRAINING")
    print("="*60)
    
    # Features and target
    X = df.drop(['species', 'species_name'], axis=1)
    y = df['species']
    
    # Split into train and test sets (80-20 split)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining set size: {X_train.shape[0]} samples")
    print(f"Test set size: {X_test.shape[0]} samples")
    
    # Feature scaling - important for KNN and Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("\nFeature scaling completed using StandardScaler")
    
    return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled

def train_logistic_regression(X_train, X_test, y_train, y_test):
    """
    Train and evaluate Logistic Regression classifier
    """
    print("\n" + "-"*60)
    print("Training Logistic Regression")
    print("-"*60)
    
    lr_model = LogisticRegression(max_iter=200, random_state=42)
    lr_model.fit(X_train, y_train)
    
    # Predictions
    y_pred = lr_model.predict(X_test)
    
    # Evaluation
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    return lr_model, y_pred, accuracy

def train_knn(X_train, X_test, y_train, y_test):
    """
    Train and evaluate K-Nearest Neighbors classifier
    """
    print("\n" + "-"*60)
    print("Training K-Nearest Neighbors (k=5)")
    print("-"*60)
    
    knn_model = KNeighborsClassifier(n_neighbors=5)
    knn_model.fit(X_train, y_train)
    
    # Predictions
    y_pred = knn_model.predict(X_test)
    
    # Evaluation
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    return knn_model, y_pred, accuracy

def train_decision_tree(X_train, X_test, y_train, y_test):
    """
    Train and evaluate Decision Tree classifier
    """
    print("\n" + "-"*60)
    print("Training Decision Tree")
    print("-"*60)
    
    dt_model = DecisionTreeClassifier(max_depth=4, random_state=42)
    dt_model.fit(X_train, y_train)
    
    # Predictions
    y_pred = dt_model.predict(X_test)
    
    # Evaluation
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    return dt_model, y_pred, accuracy

def plot_confusion_matrices(y_test, predictions_dict, species_names):
    """
    Create confusion matrices for all models
    """
    print("\n" + "="*60)
    print("GENERATING CONFUSION MATRICES")
    print("="*60)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Confusion Matrices Comparison', fontsize=16, fontweight='bold')
    
    for idx, (model_name, y_pred) in enumerate(predictions_dict.items()):
        cm = confusion_matrix(y_test, y_pred)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                   xticklabels=species_names, yticklabels=species_names,
                   cbar_kws={"shrink": 0.8})
        axes[idx].set_title(model_name, fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('Actual')
        axes[idx].set_xlabel('Predicted')
    
    plt.tight_layout()
    plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
    print("Saved: confusion_matrices.png")
    plt.close()

def plot_model_comparison(results):
    """
    Create a bar chart comparing model performances
    """
    print("\n" + "="*60)
    print("CREATING MODEL COMPARISON CHART")
    print("="*60)
    
    models = list(results.keys())
    accuracies = list(results.values())
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, accuracies, color=['#3498db', '#2ecc71', '#e74c3c'], 
                   edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.xlabel('Model', fontsize=12, fontweight='bold')
    plt.ylabel('Accuracy', fontsize=12, fontweight='bold')
    plt.title('Model Performance Comparison', fontsize=14, fontweight='bold', pad=20)
    plt.ylim([0.9, 1.0])
    plt.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
    print("Saved: model_comparison.png")
    plt.close()

def main():
    """
    Main execution function
    """
    print("\n" + "="*60)
    print("IRIS FLOWER CLASSIFICATION PROJECT")
    print("="*60)
    
    # Step 1: Load and explore data
    df, iris = load_and_explore_data()
    
    # Step 2: Visualize the data
    visualize_data(df)
    
    # Step 3: Prepare data for training
    X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled = prepare_data(df)
    
    # Step 4: Train models
    print("\n" + "="*60)
    print("TRAINING CLASSIFIERS")
    print("="*60)
    
    lr_model, lr_pred, lr_acc = train_logistic_regression(
        X_train_scaled, X_test_scaled, y_train, y_test
    )
    
    knn_model, knn_pred, knn_acc = train_knn(
        X_train_scaled, X_test_scaled, y_train, y_test
    )
    
    dt_model, dt_pred, dt_acc = train_decision_tree(
        X_train, X_test, y_train, y_test
    )
    
    # Step 5: Create confusion matrices
    predictions_dict = {
        'Logistic Regression': lr_pred,
        'K-Nearest Neighbors': knn_pred,
        'Decision Tree': dt_pred
    }
    
    plot_confusion_matrices(y_test, predictions_dict, iris.target_names)
    
    # Step 6: Compare models
    results = {
        'Logistic Regression': lr_acc,
        'K-Nearest Neighbors': knn_acc,
        'Decision Tree': dt_acc
    }
    
    plot_model_comparison(results)
    
    # Step 7: Print final summary
    print("\n" + "="*60)
    print("FINAL RESULTS SUMMARY")
    print("="*60)
    
    for model, acc in results.items():
        print(f"{model}: {acc:.4f}")
    
    best_model = max(results, key=results.get)
    print(f"\nBest performing model: {best_model} with accuracy {results[best_model]:.4f}")
    
    print("\n" + "="*60)
    print("Classification report for best model:")
    print("="*60)
    
    if best_model == 'Logistic Regression':
        print(classification_report(y_test, lr_pred, target_names=iris.target_names))
    elif best_model == 'K-Nearest Neighbors':
        print(classification_report(y_test, knn_pred, target_names=iris.target_names))
    else:
        print(classification_report(y_test, dt_pred, target_names=iris.target_names))
    
    print("\n" + "="*60)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("\nGenerated files:")
    print("- pairplot.png")
    print("- boxplots.png")
    print("- correlation_heatmap.png")
    print("- histograms.png")
    print("- confusion_matrices.png")
    print("- model_comparison.png")

if __name__ == "__main__":
    main()
