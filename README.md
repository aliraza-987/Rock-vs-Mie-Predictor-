# Rock vs Mine Sonar Prediction 🪨⛏️

A complete machine learning project to predict whether underwater sonar signals indicate a **Rock** or a **Mine**.

## 📋 Project Overview

This project uses **Logistic Regression** to classify sonar signals:
- **Input**: 60 sonar frequency measurements
- **Output**: Rock or Mine prediction
- **Accuracy**: Typically 80-85%

## 🎯 What You'll Learn

- How to load and explore data
- Data preprocessing and normalization
- Training a machine learning model
- Making predictions
- Evaluating model performance

## 📁 Project Structure

```
Rock-vs-Mie-Predictor-/
├── data/
│   └── copy of sonar dATA CSV     (Dataset file)
├── main.py                         (Main code)
├── requirements.txt                (Libraries needed)
├── README.md                       (This file)
└── model_results.png               (Generated after running)
```

## 🛠️ Setup Instructions

### Prerequisites
- Python 3.8 or higher
- Git
- VS Code or any code editor

### Installation

1. **Clone this repository**:
   ```bash
   git clone https://github.com/aliraza-987/Rock-vs-Mie-Predictor-.git
   cd Rock-vs-Mie-Predictor-
   ```

2. **Install required libraries**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure dataset is in correct location**:
   - File: `data/copy of sonar dATA CSV`
   - Should be in the `data` folder

## 🚀 How to Run

1. **Open VS Code terminal** (Ctrl + ~)

2. **Run the main script**:
   ```bash
   python main.py
   ```

3. **View results**:
   - Check console output for accuracy metrics
   - View `model_results.png` for visualizations

## 📊 Results

The model produces:
- Training and testing accuracy scores
- Confusion matrix
- Detailed classification report
- Visual graphs and charts
- Sample predictions

Example output:
```
Training Accuracy: 0.8548 (85.48%)
Testing Accuracy: 0.8349 (83.49%)
```

## 📈 Model Performance

- **Algorithm**: Logistic Regression
- **Training Samples**: ~167
- **Testing Samples**: ~41
- **Features**: 60 sonar measurements

## 🔍 Understanding the Output

- **True Positives**: Correctly predicted Mines ✓
- **True Negatives**: Correctly predicted Rocks ✓
- **False Positives**: Rocks misidentified as Mines ✗
- **False Negatives**: Mines misidentified as Rocks ✗

## 📚 Libraries Used

- **pandas**: Data manipulation
- **numpy**: Numerical computations
- **scikit-learn**: Machine learning
- **matplotlib**: Data visualization

## 💡 Tips for Beginners

1. Start by reading the comments in `main.py` - they explain each step
2. Run the code and check the console output
3. Open `model_results.png` to see visualizations
4. Try modifying parameters to see how they affect results

## 🔗 Dataset Source

Sonar dataset from the video tutorial reference

## 📝 License

This project is open source and available for educational purposes.

## ✅ Checklist

- [x] Load and explore data
- [x] Preprocess data
- [x] Train model
- [x] Make predictions
- [x] Evaluate results
- [x] Create visualizations
- [x] Push to GitHub

## 🎓 Next Steps

After running this project, you can:
1. Try different ML algorithms
2. Tune model parameters
3. Add more visualizations
4. Deploy the model
5. Create a web interface

---

**Happy Learning! 🚀**

Created by: aliraza-987
Date: 2026-03-01