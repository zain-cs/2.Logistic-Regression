# 🍷 VinoClassify - Logistic Regression for Wine Quality Classification

## 📋 Project Overview
VinoClassify is a comprehensive and easy-to-use Logistic Regression implementation using scikit-learn for binary classification of wine quality. Built with clean architecture and statistical rigor, it includes feature correlation analysis, standardized preprocessing, class imbalance handling, and detailed performance metrics. The system supports CSV data upload, automated feature scaling, probability distribution analysis, and multi-metric evaluation for robust wine quality prediction based on physicochemical properties.

## 🎯 Objectives
- Classify wine quality into binary categories (Good/Not Good) using logistic regression
- Implement supervised binary classification following best practices
- Analyze feature correlations to understand quality indicators
- Handle class imbalance using balanced class weights
- Provide comprehensive evaluation metrics including confusion matrix and classification report
- Enable probability distribution visualization for model confidence analysis
- Support interactive CSV file upload in Google Colab environment

## 📊 Dataset Information
| Attribute | Details |
|-----------|---------|
| **Input Features** | Multiple physicochemical properties (alcohol, acidity, pH, sulfates, etc.) |
| **Target Variable** | Good_Quality (1 if quality >= 6, else 0) |
| **Input Format** | CSV file with wine properties and quality ratings |
| **Data Split** | 80% training, 20% testing with stratified sampling |
| **Processing** | Feature scaling using StandardScaler, automatic CSV upload |
| **Class Balancing** | Balanced class weights to handle imbalanced datasets |

## 🔧 Technical Implementation

### 📌 Model Architecture
- **Algorithm**: Logistic Regression (Binary Classification)
- **Model Type**: Supervised learning, classification problem
- **Optimization**: Iterative optimization with max 1000 iterations
- **Framework**: scikit-learn's LogisticRegression class
- **Class Handling**: Balanced class weights for imbalanced data
- **Output**: Binary predictions (0/1) with probability scores

### 🧹 Data Preprocessing
**Preprocessing Pipeline:**
- CSV file upload through Google Colab interface
- Automatic DataFrame creation with pandas
- Binary target creation (quality >= 6 → Good Quality = 1)
- Feature correlation analysis with target variable
- Feature and target separation
- Stratified train-test split (80-20 ratio) to maintain class distribution
- StandardScaler normalization for feature standardization

### ⚙️ Training Architecture
**Model Training Process:**
1. **Data Loading**: Upload CSV file containing wine properties and quality ratings
2. **Target Engineering**: Convert multi-class quality to binary classification
3. **Correlation Analysis**: Identify most important features for quality prediction
4. **Data Splitting**: Stratified split to maintain class balance in train/test sets
5. **Feature Scaling**: StandardScaler to normalize features (mean=0, std=1)
6. **Model Training**: Fit logistic regression with balanced class weights
7. **Prediction**: Generate binary predictions and probability scores
8. **Evaluation**: Comprehensive metrics including accuracy, confusion matrix, and classification report

### 📊 Evaluation Metrics
**Model Performance Indicators:**
- **Accuracy Score**: Overall correct prediction percentage
- **Confusion Matrix**: True Positives, True Negatives, False Positives, False Negatives
- **Precision**: Accuracy of positive predictions
- **Recall**: Coverage of actual positive cases
- **F1-Score**: Harmonic mean of precision and recall
- **Support**: Number of samples in each class
- **Probability Distribution**: Confidence scores for predictions

### 🔍 Feature Analysis
**Correlation Analysis:**
- Correlation coefficients between features and target variable
- Bar chart visualization of feature importance
- Identification of strongest quality predictors
- Understanding relationships between physicochemical properties and quality

## 📊 Visualizations
- **Correlation Bar Chart**: Features ranked by correlation with wine quality
- **Probability Distribution Histogram**: Distribution of predicted probabilities
- **Grid Layout**: Enhanced readability with grid lines
- **Color-Coded Charts**: Intuitive visual distinction with themed colors
- **Statistical Insights**: Comprehensive classification metrics display

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- Google Colab environment (recommended)
- Required libraries: pandas, numpy, matplotlib, scikit-learn

### Installation
1. Clone the repository:
```bash
git clone https://github.com/zain-cs/2.-Logistic-Regression.git
cd 2.-Logistic-Regression
```

2. Install required libraries:
```bash
pip install pandas numpy matplotlib scikit-learn
```

### Dataset Setup
The dataset should be a CSV file with wine properties including:
- **Physicochemical Features**: fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol
- **Quality Rating**: Integer rating (typically 0-10)

Example CSV format:
```
fixed acidity,volatile acidity,citric acid,residual sugar,chlorides,free sulfur dioxide,total sulfur dioxide,density,pH,sulphates,alcohol,quality
7.4,0.7,0.0,1.9,0.076,11.0,34.0,0.9978,3.51,0.56,9.4,5
7.8,0.88,0.0,2.6,0.098,25.0,67.0,0.9968,3.2,0.68,9.8,5
```

### Running the Model
1. Open the script in Google Colab or Jupyter Notebook
2. Run the cells sequentially
3. Upload your wine quality CSV file when prompted
4. View correlation analysis, training results, and evaluation metrics
5. Analyze probability distributions and classification performance

## 📈 Usage Examples

### Complete Pipeline Execution
```python
# Upload and load data
uploaded = files.upload()
filename = list(uploaded.keys())[0]
df = pd.read_csv(filename)

# Create binary target
df['Good_Quality'] = df['quality'].apply(lambda x: 1 if x >= 6 else 0)

# Prepare features and target
X = df.drop(columns=['quality', 'Good_Quality'])
y = df['Good_Quality']

# Train model
model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train_scaled, y_train)
```

### Feature Correlation Analysis
```python
# Analyze feature correlations
corr = df.corr()['Good_Quality'].sort_values(ascending=False)
print(corr)

# Visualize correlations
corr[:-1].plot(kind='bar', color='skyblue', edgecolor='black')
plt.title("Feature Correlation with Good_Quality")
plt.show()
```

### Model Evaluation
```python
# Make predictions
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

# Evaluate performance
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.3f}")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
```

### Custom Prediction
```python
# Predict quality for new wine sample
new_wine = scaler.transform([[7.5, 0.5, 0.3, 2.0, 0.08, 15, 50, 0.995, 3.3, 0.6, 10.5]])
prediction = model.predict(new_wine)
probability = model.predict_proba(new_wine)[0, 1]
print(f"Predicted Quality: {'Good' if prediction[0] == 1 else 'Not Good'}")
print(f"Confidence: {probability:.2%}")
```

### Probability Analysis
```python
# Visualize prediction confidence
plt.hist(y_prob, bins=30, color='lightcoral', edgecolor='black')
plt.title('Probability Distribution of Good Quality Wines')
plt.xlabel('Predicted Probability')
plt.ylabel('Frequency')
plt.show()
```

## 🔮 Future Enhancements
- Multi-class classification for detailed quality ratings (3-9 scale)
- Random Forest and Gradient Boosting implementations for comparison
- Feature engineering with polynomial and interaction terms
- Cross-validation for robust performance estimation
- ROC curve and AUC score analysis
- Hyperparameter tuning using GridSearchCV
- SHAP values for model interpretability
- Web dashboard using Streamlit for interactive predictions
- Integration with wine recommendation systems
- API deployment using Flask or FastAPI

## 🍇 Wine Quality Insights
**Key Quality Indicators (Typical Correlations):**
- **Positive Indicators**: Higher alcohol content, optimal sulphate levels, balanced acidity
- **Negative Indicators**: High volatile acidity, excessive chlorides, poor pH balance

**Classification Threshold:**
- Quality Rating >= 6: Classified as "Good Quality" (1)
- Quality Rating < 6: Classified as "Not Good Quality" (0)

## 🤝 Contributing
Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

## 🙌 Acknowledgments
- **scikit-learn** for the machine learning framework
- **pandas** for data manipulation and analysis
- **matplotlib** for visualization capabilities
- **NumPy** for numerical computing support
- Wine quality dataset contributors and UCI Machine Learning Repository
- Google Colab for providing an accessible development environment

## 📞 Contact
Zain - [GitHub Profile](https://github.com/zain-cs)

Project Link: [https://github.com/zain-cs/2.-Logistic-Regression](https://github.com/zain-cs/2.-Logistic-Regression)

⭐ Star this repository if you found it helpful!