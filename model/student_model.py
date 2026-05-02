"""
Student Performance Prediction - WITH PROPER TRAIN/TEST SPLIT
No external libraries needed
"""

import csv
import os
import random
from datetime import datetime

# -----------------------------
# Simple Linear Regression from Scratch
# -----------------------------
class SimpleLinearRegression:
    """Custom linear regression - no external libraries needed"""
    
    def __init__(self):
        self.slope = 0
        self.intercept = 0
    
    def fit(self, X, y):
        """Train the model on training data only"""
        n = len(X)
        x_mean = sum(X) / n
        y_mean = sum(y) / n
        
        # Calculate slope
        numerator = 0
        denominator = 0
        for i in range(n):
            numerator += (X[i] - x_mean) * (y[i] - y_mean)
            denominator += (X[i] - x_mean) ** 2
        
        self.slope = numerator / denominator if denominator != 0 else 0
        self.intercept = y_mean - self.slope * x_mean
    
    def predict(self, X):
        """Make predictions"""
        return self.intercept + self.slope * X


# -----------------------------
# Train/Test Split Function
# -----------------------------
def train_test_split_data(features, targets, test_ratio=0.2, random_seed=42):
    """
    Split data into training (80%) and testing (20%)
    Training data: Used to teach the model
    Testing data: Used to evaluate the model (UNSEEN data)
    """
    random.seed(random_seed)
    
    # Create indices and shuffle
    indices = list(range(len(features)))
    random.shuffle(indices)
    
    # Calculate split point
    split_point = int(len(features) * (1 - test_ratio))
    
    # Split into train and test indices
    train_indices = indices[:split_point]
    test_indices = indices[split_point:]
    
    # Create training data (80%)
    X_train = [features[i] for i in train_indices]
    y_train = [targets[i] for i in train_indices]
    
    # Create testing data (20%)
    X_test = [features[i] for i in test_indices]
    y_test = [targets[i] for i in test_indices]
    
    return X_train, X_test, y_train, y_test


# -----------------------------
# Load dataset
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
file_path = os.path.join(BASE_DIR, "dataset", "student_data.csv")

print("="*70)
print("STUDENT PERFORMANCE PREDICTION SYSTEM (WITH TRAIN/TEST SPLIT)")
print("="*70)

print(f"\n[INFO] Loading dataset from: {file_path}")

# Read CSV data
hours_list = []
attendance_list = []
marks_list = []

try:
    with open(file_path, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        print(f"[INFO] Found columns: {header}")
        
        for row in reader:
            if len(row) >= 3:
                try:
                    hours_list.append(float(row[0]))
                    attendance_list.append(float(row[1]))
                    marks_list.append(float(row[2]))
                except ValueError:
                    continue
except FileNotFoundError:
    print("[WARNING] Dataset not found! Creating sample data...")
    hours_list = [1,2,3,4,5,6,7,8,9,10,1,2,3,4,5,6,7,8,9,10,
                  2,3,4,5,6,7,8,9,10,11,1,2,3,4,5,6,7,8,9,10]
    attendance_list = [50,55,60,65,70,75,80,85,90,95,40,45,50,55,60,65,70,75,80,85,
                       52,57,62,67,72,77,82,87,92,97,42,47,52,57,62,67,72,77,82,87]
    marks_list = [20,25,30,40,50,60,70,80,90,95,15,20,28,35,45,55,65,75,85,90,
                  22,27,32,42,52,62,72,82,92,97,18,23,31,38,48,58,68,78,88,93]

print(f"[SUCCESS] Loaded {len(marks_list)} student records")

# -----------------------------
# Calculate Combined Scores
# -----------------------------
combined_scores = []
for i in range(len(hours_list)):
    norm_hours = hours_list[i] / 12
    norm_attendance = attendance_list[i] / 100
    combined = (norm_hours * 0.6 + norm_attendance * 0.4) * 100
    combined_scores.append(combined)

print(f"\n[INFO] Data Summary:")
print(f"   Hours range: {min(hours_list):.1f} - {max(hours_list):.1f}")
print(f"   Attendance range: {min(attendance_list):.1f} - {max(attendance_list):.1f}")
print(f"   Marks range: {min(marks_list):.1f} - {max(marks_list):.1f}")
print(f"   Combined scores range: {min(combined_scores):.1f} - {max(combined_scores):.1f}")

# -----------------------------
# SPLIT DATA INTO TRAIN (80%) and TEST (20%)
# -----------------------------
print("\n" + "="*70)
print("DATA SPLITTING")
print("="*70)

X_train, X_test, y_train, y_test = train_test_split_data(
    combined_scores, marks_list, test_ratio=0.2, random_seed=42
)

print(f"\n[INFO] Training Data: {len(X_train)} students (80%)")
print(f"   - Used to TEACH the model")
print(f"\n[INFO] Testing Data: {len(X_test)} students (20%)")
print(f"   - Used to EVALUATE the model (UNSEEN data)")

# Show first few training examples
print(f"\n[INFO] Training Data Sample (first 5):")
for i in range(min(5, len(X_train))):
    print(f"   Student {i+1}: Score={X_train[i]:.1f} → Actual Marks={y_train[i]:.1f}")

print(f"\n[INFO] Testing Data Sample (first 5):")
for i in range(min(5, len(X_test))):
    print(f"   Student {i+1}: Score={X_test[i]:.1f} → Actual Marks={y_test[i]:.1f}")

# -----------------------------
# TRAIN MODEL ON TRAINING DATA ONLY
# -----------------------------
print("\n" + "="*70)
print("MODEL TRAINING (Using ONLY Training Data)")
print("="*70)

model = SimpleLinearRegression()
model.fit(X_train, y_train)

print(f"\n[SUCCESS] Model trained on {len(X_train)} students!")
print(f"   Formula Learned: Marks = {model.slope:.2f} x Score + {model.intercept:.2f}")

# -----------------------------
# EVALUATE ON TEST DATA (UNSEEN)
# -----------------------------
print("\n" + "="*70)
print("MODEL EVALUATION (Using UNSEEN Testing Data)")
print("="*70)

# Predict on test data
y_pred_test = [model.predict(x) for x in X_test]

# Calculate accuracy on TEST data (not training!)
ss_res_test = sum((y_test[i] - y_pred_test[i]) ** 2 for i in range(len(y_test)))
ss_tot_test = sum((y_test[i] - sum(y_test)/len(y_test)) ** 2 for i in range(len(y_test)))
r2_test = 1 - (ss_res_test / ss_tot_test) if ss_tot_test != 0 else 0

# Calculate MAE (Mean Absolute Error)
mae_test = sum(abs(y_test[i] - y_pred_test[i]) for i in range(len(y_test))) / len(y_test)

print(f"\n[INFO] Test Results (on {len(X_test)} UNSEEN students):")
print(f"   R² Score: {r2_test:.4f} ({r2_test*100:.1f}% of variation explained)")
print(f"   Mean Absolute Error: {mae_test:.2f} marks")

# Show prediction vs actual on test data
print(f"\n[INFO] Sample Predictions on UNSEEN Test Data:")
print("-"*60)
print(f"{'Actual':<10} {'Predicted':<10} {'Difference':<10}")
print("-"*60)
for i in range(min(5, len(y_test))):
    diff = y_test[i] - y_pred_test[i]
    print(f"{y_test[i]:<10.1f} {y_pred_test[i]:<10.1f} {diff:+<10.1f}")
print("-"*60)

# -----------------------------
# COMPARE TRAINING vs TESTING ACCURACY
# -----------------------------
print("\n" + "="*70)
print("ACCURACY COMPARISON")
print("="*70)

# Training accuracy (for comparison only)
y_pred_train = [model.predict(x) for x in X_train]
ss_res_train = sum((y_train[i] - y_pred_train[i]) ** 2 for i in range(len(y_train)))
ss_tot_train = sum((y_train[i] - sum(y_train)/len(y_train)) ** 2 for i in range(len(y_train)))
r2_train = 1 - (ss_res_train / ss_tot_train) if ss_tot_train != 0 else 0

print(f"\n   Training Accuracy (on data model SAW): {r2_train:.4f}")
print(f"   Testing Accuracy (on UNSEEN data):   {r2_test:.4f}")

if abs(r2_train - r2_test) < 0.1:
    print("\n   ✅ GOOD! Model generalizes well (similar accuracy on unseen data)")
else:
    print("\n   ⚠️  Model may be overfitting (big difference between train and test)")

# -----------------------------
# User Input Prediction
# -----------------------------
print("\n" + "="*70)
print("PREDICTION MODE (Using Trained Model)")
print("="*70)

try:
    hours = float(input("\nEnter study hours (0-12): "))
    attendance = float(input("Enter attendance percentage (0-100): "))
    
    hours = max(0, min(12, hours))
    attendance = max(0, min(100, attendance))
    
    norm_hours = hours / 12
    norm_attendance = attendance / 100
    combined_score = (norm_hours * 0.6 + norm_attendance * 0.4) * 100
    predicted_marks = model.predict(combined_score)
    predicted_marks = max(0, min(100, predicted_marks))
    
    if predicted_marks >= 90: grade = "A+"
    elif predicted_marks >= 80: grade = "A"
    elif predicted_marks >= 70: grade = "B+"
    elif predicted_marks >= 60: grade = "B"
    elif predicted_marks >= 50: grade = "C"
    elif predicted_marks >= 40: grade = "D"
    else: grade = "F"
    
    print("\n" + "="*70)
    print("PREDICTION RESULT")
    print("="*70)
    print(f"   Study Hours:     {hours} hours/day")
    print(f"   Attendance:      {attendance}%")
    print(f"   Combined Score:  {combined_score:.1f}")
    print(f"   Predicted Marks: {predicted_marks:.1f} / 100")
    print(f"   Grade:           {grade}")
    print("="*70)
    
except ValueError:
    print("\n[ERROR] Invalid input!")

# -----------------------------
# Save Output
# -----------------------------
output_dir = os.path.join(BASE_DIR, "output")
os.makedirs(output_dir, exist_ok=True)

output_file = os.path.join(output_dir, "prediction_results.txt")

with open(output_file, "w", encoding='utf-8') as f:
    f.write("="*50 + "\n")
    f.write("STUDENT PERFORMANCE PREDICTION REPORT\n")
    f.write("="*50 + "\n\n")
    f.write(f"Date & Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    f.write("DATA SPLIT:\n")
    f.write(f"  Training Data: {len(X_train)} students (80%)\n")
    f.write(f"  Testing Data:  {len(X_test)} students (20%)\n\n")
    f.write(f"Model Formula: Marks = {model.slope:.2f} x Score + {model.intercept:.2f}\n")
    f.write(f"Testing Accuracy (R²): {r2_test:.4f}\n")
    f.write(f"Testing MAE: {mae_test:.2f} marks\n\n")
    if 'hours' in locals():
        f.write(f"Sample Prediction:\n")
        f.write(f"  Hours: {hours}, Attendance: {attendance}%\n")
        f.write(f"  Predicted Marks: {predicted_marks:.1f}\n")
        f.write(f"  Grade: {grade}\n")

print(f"\n[SUCCESS] Output saved to: {output_file}")

print("\n" + "="*70)
print("[SUCCESS] Prediction completed successfully!")
print("="*70)
print("\n📊 SUMMARY:")
print(f"   ✅ Model trained on {len(X_train)} students")
print(f"   ✅ Model tested on {len(X_test)} UNSEEN students")
print(f"   ✅ Test Accuracy: {r2_test:.4f}")
print("="*70)