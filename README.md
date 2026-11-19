# FIFA 23 Player Analytics Dashboard

> An interactive Streamlit dashboard that cleans the FIFA 23 player dataset, explores it, and runs machine learning on it: classification, regression and clustering.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)

---

## Overview

The raw FIFA 23 data stores most numbers as text: values like `€91M`, wages like `€115K`, heights like `189cm`, and positions wrapped in HTML. The dashboard converts these into numeric and categorical columns. You can then filter players, read business insights such as value and wage per rating point, and train ML models without writing code.

### Features

- **Executive Dashboard.** KPI cards and charts for ratings, market value and wages.
- **Data.** Previews the original and cleaned data, plus the engineered features, data types and missing values.
- **Correlation & EDA.** A correlation heatmap and exploratory charts.
- **Business Insight.** Value and wage per overall rating, and player recommendations based on age, rating, growth potential and value.
- **ML Analysis.** Classification, regression (prediction) or K-Means clustering on a target or features you choose.
- **Filters.** Sidebar filters narrow every tab.

## Dataset

The dataset is included at [`data/FIFA23_official_data.csv`](data/FIFA23_official_data.csv). It has 17,660 players and 29 columns, including name, age, nationality, club, overall and potential rating, value, wage, position, height, weight and release clause.

## How to Run

1. Make sure Python 3.9 or newer is installed:
   ```bash
   python --version
   ```
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start the dashboard:
   ```bash
   streamlit run app.py
   ```
   It opens in your browser at http://localhost:8501.
4. In the sidebar, upload `data/FIFA23_official_data.csv`. The dashboard also accepts other `.csv`, `.xlsx` and `.xls` files.

## How to Use

1. **Upload the data** in the sidebar.
2. **Filter** players with the sidebar checkboxes and sliders.
3. **Explore** the Executive Dashboard, Data, Correlation & EDA and Business Insight tabs.
4. **Pick an ML type:** Classification, Prediction (regression) or Clustering.
5. **Pick a target or features,** then run the model to see the results.

| ML type | When to use it | Example |
|---|---|---|
| Classification | Predict a category | Rating level |
| Prediction (Regression) | Predict a number | Market value, wage |
| Clustering | Group similar players | Player segments |

Missing values are filled automatically (median for numbers, mode for categories), and categorical columns are encoded automatically.

## Project Structure

```
FIFA23 Analytics/
├── app.py              # Streamlit dashboard (run this)
├── data_handler.py     # Loading, FIFA data cleaning and preprocessing
├── ml_engine.py        # Machine learning logic
├── data/
│   └── FIFA23_official_data.csv
├── requirements.txt
└── README.md
```
