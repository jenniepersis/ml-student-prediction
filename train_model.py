import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import pickle

# Sample data: 10 samples, 11 features (for placement), 12 features (for salary)
X = np.random.rand(100, 11)
y_class = np.random.choice(['Placed', 'Not Placed'], 100)
y_reg = np.random.randint(300000, 1000000, 100)

# Classifier Model for placement
clf = RandomForestClassifier()
clf.fit(X, y_class)

# Save model.pkl
with open('model.pkl', 'wb') as f:
    pickle.dump(clf, f)

# Add placement result as extra feature for salary model
X_salary = np.hstack([X, (y_class == 'Placed').astype(int).reshape(-1,1)])

# Regressor Model for salary prediction
reg = RandomForestRegressor()
reg.fit(X_salary, y_reg)

# Save model1.pkl
with open('model1.pkl', 'wb') as f:
    pickle.dump(reg, f)

print("✅ Models saved as model.pkl and model1.pkl")
