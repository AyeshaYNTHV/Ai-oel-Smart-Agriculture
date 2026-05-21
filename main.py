from src.preprocessing import load_data
from src.models import train_decision_tree, train_kmeans, train_regression
from src.utils import feature_importance, cluster_plot, residual_plot

# ---------------- LOAD DATA ----------------
X_train, X_test, y_train, y_test, X, df, encoder = load_data()

print("\n📊 Data Loaded Successfully")

# ---------------- TRAIN MODELS ----------------
dt = train_decision_tree(X_train, X_test, y_train, y_test)

km, clusters = train_kmeans(X)

reg, y, pred = train_regression(X)

# ---------------- SAVE GRAPHS ----------------
feature_importance(dt, df.drop("label", axis=1).columns)

cluster_plot(X, clusters)

residual_plot(y, pred)

# ---------------- FINAL OUTPUT ----------------
print("\n==============================")
print("🌾 SMART AGRICULTURE AI SYSTEM")
print("==============================")

print("\n✔ Decision Tree: Crop Recommendation Model Trained")
print("✔ KMeans: Soil Clustering Completed")
print("✔ Linear Regression: Yield Prediction Completed")

print("\n📁 Models Saved in /models folder")
print("📊 Graphs Saved in /results folder")

print("\n🚀 SYSTEM TRAINING COMPLETE SUCCESSFULLY!")
print("==============================\n")