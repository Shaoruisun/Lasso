# Battery Feature Selection and Capacity Prediction

TITLE: **Capacity Degradation Prediction of Lithium-Ion Batteries Using Intermittent Current Interruption and Lasso Regression**

This repository contains the implementation for **feature selection and battery capacity prediction** using Lasso regression and voltage-based features from commercial 18650 lithium-ion batteries. The code evaluates the optimal feature groups and predicts battery capacity across different datasets.

---

## Feature Selection and Evaluation

### 1. Optimal Feature Group from 202 Features

1. Open the `202_features` folder.
2. Run the notebook:
   `run_G1_G9.ipynb`
3. This notebook will **screen nine feature groups (G1~G9)** to identify the optimal feature group based on prediction performance.
4. Specify battery paths for evaluation:

   ```python
   battery_1 = ["#1", "#2", "#3"]
   ```

---

### 2. Three Optimal Features from 202_3 Features

#### 2.1 Weight-Based Feature Selection

1. Open the `202_3_features` folder.
2. Run `run_202.ipynb`
3. The notebook evaluates feature importance weights and selects the **top three features**.
4. Specify battery paths:

   ```python
   battery_1 = ["#1", "#2", "#3"]
   ```

#### 2.2 Compare Prediction Results

1. Run `run_3.ipynb`
2. Compare the prediction performance between:

   * 202 feature group
   * 3 selected features
3. Specify battery paths:

   ```python
   battery_1 = ["#1", "#2", "#3"]
   ```

---

## Full Battery Prediction

1. Run `run_3_prediction.ipynb`
2. Evaluate prediction results across four batteries.
3. Specify battery paths:

   ```python
   battery_2 = ["#4", "#5", "#6", "#7"]
   ```

---

## Notes

* To simplify the code structure, the above code does not generate **CSV files for capacity evaluation** or predicted capacity for the **first 10 cycles** of the test set.
* All notebooks do not provide a save path, which needs to be added manually.
* Adjust battery paths according to your dataset if needed.
