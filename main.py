# ============================================================================
# ROCK vs MINE SONAR PREDICTION PROJECT
# A beginner-friendly machine learning project
# ============================================================================

# STEP 1: IMPORT ALL THE TOOLS WE NEED
# These are like importing tools from a toolbox
print("Loading libraries...")
import pandas as pd  # For reading data
import numpy as np  # For math operations
from sklearn.model_selection import train_test_split  # To split data
from sklearn.preprocessing import StandardScaler  # To normalize data
from sklearn.linear_model import LogisticRegression  # Our prediction model
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report  # To check how good our model is
import matplotlib.pyplot as plt  # For making graphs
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# STEP 2: LOAD THE DATA
# ============================================================================
print("\n--- Loading Dataset ---")
try:
    # Read the CSV file from the data folder
    data = pd.read_csv('data/sonar.csv')
    print(f"✓ Dataset loaded successfully!")
    print(f"  - Total records: {len(data)}")
    print(f"  - Total features: {len(data.columns)}")
except FileNotFoundError:
    print("ERROR: Could not find 'data/copy of sonar dATA CSV'")
    print("Make sure the file is in the 'data' folder!")
    exit()

# ============================================================================
# STEP 3: EXPLORE THE DATA
# ============================================================================
print("\n--- Data Overview ---")
print("First few rows of data:")
print(data.head())
print(f"\nData shape: {data.shape}")
print(f"\nData Info:")
print(data.info())

# ============================================================================
# STEP 4: PREPARE THE DATA FOR MACHINE LEARNING
# ============================================================================
print("\n--- Preparing Data ---")

# Separate features (X) from target (y)
# X = all columns except the last one (the features)
# y = the last column (what we want to predict)
X = data.iloc[:, :-1]  # All columns except the last
y = data.iloc[:, -1]   # Only the last column

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"Classes: {y.unique()}")

# ============================================================================
# STEP 5: SPLIT DATA INTO TRAINING AND TESTING SETS
# ============================================================================
print("\n--- Splitting Data ---")
# We use 80% for training and 20% for testing
# random_state=42 ensures we get the same split every time (for consistency)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training set size: {len(X_train)}")
print(f"Testing set size: {len(X_test)}")

# ============================================================================
# STEP 6: NORMALIZE THE DATA
# ============================================================================
print("\n--- Normalizing Features ---")
# Normalization makes all features have similar scale (0 to 1)
# This helps the model learn better
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✓ Data normalized successfully!")

# ============================================================================
# STEP 7: TRAIN THE MODEL
# ============================================================================
print("\n--- Training Machine Learning Model ---")
# We're using Logistic Regression - a simple but powerful algorithm
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)
print("✓ Model trained successfully!")

# ============================================================================
# STEP 8: MAKE PREDICTIONS
# ============================================================================
print("\n--- Making Predictions ---")
# Predict on training data
y_train_pred = model.predict(X_train_scaled)

# Predict on testing data
y_test_pred = model.predict(X_test_scaled)

print("✓ Predictions made successfully!")

# ============================================================================
# STEP 9: EVALUATE THE MODEL
# ============================================================================
print("\n" + "="*70)
print("MODEL PERFORMANCE RESULTS")
print("="*70)

# Calculate accuracy scores
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print(f"\nTraining Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"Testing Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

# Show confusion matrix
print("\n--- Confusion Matrix (Test Data) ---")
cm = confusion_matrix(y_test, y_test_pred)
print(cm)
print("\nExplanation:")
print(f"  True Negatives (Correctly predicted Rock): {cm[0, 0]}")
print(f"  False Positives (Rock predicted as Mine): {cm[0, 1]}")
print(f"  False Negatives (Mine predicted as Rock): {cm[1, 0]}")
print(f"  True Positives (Correctly predicted Mine): {cm[1, 1]}")

# Show detailed classification report
print("\n--- Classification Report ---")
print(classification_report(y_test, y_test_pred))

# ============================================================================
# STEP 10: MAKE A SAMPLE PREDICTION
# ============================================================================
print("\n" + "="*70)
print("MAKING A SAMPLE PREDICTION")
print("="*70)

# Take the first test sample
sample = X_test_scaled[0:1]
prediction = model.predict(sample)
probability = model.predict_proba(sample)

print(f"\nFirst test sample prediction:")
print(f"Predicted class: {prediction[0]}")
print(f"Confidence (Rock): {probability[0][0]:.4f}")
print(f"Confidence (Mine): {probability[0][1]:.4f}")

# ============================================================================
# STEP 11: VISUALIZE RESULTS
# ============================================================================
print("\n--- Creating Visualizations ---")

# Create a figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Accuracy Comparison
ax1 = axes[0, 0]
accuracies = [train_accuracy, test_accuracy]
labels = ['Training', 'Testing']
colors = ['#2ecc71', '#e74c3c']
bars = ax1.bar(labels, accuracies, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
ax1.set_ylabel('Accuracy Score', fontsize=12, fontweight='bold')
ax1.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
ax1.set_ylim([0, 1])
ax1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
# Add value labels on bars
for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
            f'{acc:.2%}', ha='center', va='bottom', fontweight='bold')

# Plot 2: Confusion Matrix Heatmap
ax2 = axes[0, 1]
im = ax2.imshow(cm, cmap='Blues', aspect='auto')
ax2.set_xticks([0, 1])
ax2.set_yticks([0, 1])
ax2.set_xticklabels(['Rock', 'Mine'])
ax2.set_yticklabels(['Rock', 'Mine'])
ax2.set_xlabel('Predicted', fontsize=12, fontweight='bold')
ax2.set_ylabel('Actual', fontsize=12, fontweight='bold')
ax2.set_title('Confusion Matrix (Test Data)', fontsize=14, fontweight='bold')
# Add text annotations
for i in range(2):
    for j in range(2):
        text = ax2.text(j, i, cm[i, j], ha="center", va="center", color="black", fontweight='bold', fontsize=14)
plt.colorbar(im, ax=ax2)

# Plot 3: Prediction Distribution
ax3 = axes[1, 0]
unique, counts = np.unique(y_test_pred, return_counts=True)
colors_pred = ['#3498db', '#e67e22']
bars = ax3.bar([f'Rock\n({u})' for u in unique], counts, color=colors_pred, alpha=0.7, edgecolor='black', linewidth=2)
ax3.set_ylabel('Count', fontsize=12, fontweight='bold')
ax3.set_title('Prediction Distribution (Test Data)', fontsize=14, fontweight='bold')
# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(height)}', ha='center', va='bottom', fontweight='bold')

# Plot 4: Model Information
ax4 = axes[1, 1]
ax4.axis('off')
info_text = f"""
MODEL SUMMARY

Algorithm: Logistic Regression
Training Samples: {len(X_train)}
Testing Samples: {len(X_test)}
Total Features: {X.shape[1]}

ACCURACY METRICS
Training Accuracy: {train_accuracy:.2%}
Testing Accuracy: {test_accuracy:.2%}

PREDICTION CLASSES
Class 0: Rock
Class 1: Mine

PROJECT COMPLETE! ✓
"""
ax4.text(0.1, 0.5, info_text, fontsize=11, verticalalignment='center',
        family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig('model_results.png', dpi=300, bbox_inches='tight')
print("✓ Visualization saved as 'model_results.png'")
plt.show()

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*70)
print("PROJECT COMPLETED SUCCESSFULLY! 🎉")
print("="*70)
print(f"\nYour model achieves {test_accuracy:.2%} accuracy on test data!")
print("\nWhat this means:")
print(f"  - Out of every 100 predictions, about {int(test_accuracy*100)} are correct")
print(f"  - The model learned to distinguish between Rock and Mine signals")
print("\nFiles created:")
print("  ✓ model_results.png - Visualization of results")
print("\n" + "="*70)