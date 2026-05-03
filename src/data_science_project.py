import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def load_data(data_dir: str = 'dataset'):
    data_path = Path(data_dir)
    orders = pd.read_csv(data_path / 'List of Orders.csv')
    details = pd.read_csv(data_path / 'Order Details.csv')
    targets = pd.read_csv(data_path / 'Sales target.csv')
    return orders, details, targets


def clean_orders(orders: pd.DataFrame) -> pd.DataFrame:
    orders = orders.copy()
    orders['Order Date'] = pd.to_datetime(orders['Order Date'], dayfirst=True, errors='coerce')
    orders['CustomerName'] = orders['CustomerName'].astype(str).str.strip()
    orders['State'] = orders['State'].astype(str).str.strip()
    orders['City'] = orders['City'].astype(str).str.strip()
    return orders


def clean_details(details: pd.DataFrame) -> pd.DataFrame:
    details = details.copy()
    details['Amount'] = pd.to_numeric(details['Amount'], errors='coerce')
    details['Profit'] = pd.to_numeric(details['Profit'], errors='coerce')
    details['Quantity'] = pd.to_numeric(details['Quantity'], errors='coerce')
    details['Category'] = details['Category'].astype(str).str.strip()
    details['Sub-Category'] = details['Sub-Category'].astype(str).str.strip()
    return details


def clean_targets(targets: pd.DataFrame) -> pd.DataFrame:
    targets = targets.copy()
    targets['Month'] = pd.to_datetime(targets['Month of Order Date'], format='%b-%y', errors='coerce')
    targets['Category'] = targets['Category'].astype(str).str.strip()
    targets['Target'] = pd.to_numeric(targets['Target'], errors='coerce')
    targets = targets[['Month', 'Category', 'Target']]
    return targets


def merge_data(orders: pd.DataFrame, details: pd.DataFrame) -> pd.DataFrame:
    master = details.merge(orders, on='Order ID', how='left')
    return master


def engineer_features(master: pd.DataFrame) -> pd.DataFrame:
    master = master.copy()
    if 'Order Date' in master.columns:
        master['Order Month'] = master['Order Date'].dt.month_name()
        master['Order Year'] = master['Order Date'].dt.year
    else:
        master['Order Month'] = pd.NA
        master['Order Year'] = pd.NA

    master['Profit Ratio'] = master['Profit'] / master['Amount'].replace({0: np.nan})
    master['Revenue per Transaction'] = master['Amount'] / master['Quantity'].replace({0: np.nan})
    master['Profit Ratio'] = master['Profit Ratio'].replace([np.inf, -np.inf], np.nan).fillna(0)
    master['Revenue per Transaction'] = master['Revenue per Transaction'].replace([np.inf, -np.inf], np.nan).fillna(0)
    return master


def preprocess_data(data_dir: str = 'dataset') -> tuple[pd.DataFrame, pd.DataFrame]:
    orders, details, targets = load_data(data_dir)
    orders = clean_orders(orders)
    details = clean_details(details)
    targets = clean_targets(targets)

    orders = orders.drop_duplicates().reset_index(drop=True)
    details = details.drop_duplicates().reset_index(drop=True)
    targets = targets.drop_duplicates().reset_index(drop=True)

    master = merge_data(orders, details)
    master = engineer_features(master)
    master = master.dropna(subset=['Order ID', 'Order Date', 'Amount']).reset_index(drop=True)
    return master, targets


def get_summary_metrics(master: pd.DataFrame) -> dict:
    return {
        'total_sales': float(master['Amount'].sum()),
        'total_profit': float(master['Profit'].sum()),
        'total_orders': int(master['Order ID'].nunique()),
    }


def get_sales_by_city(master: pd.DataFrame, top_n: int = 10) -> pd.Series:
    return master.groupby('City')['Amount'].sum().sort_values(ascending=False).head(top_n)


def get_profit_by_category(master: pd.DataFrame) -> pd.Series:
    return master.groupby('Category')['Profit'].sum().sort_values(ascending=False)


def get_top_products(master: pd.DataFrame, top_n: int = 10) -> pd.Series:
    return master.groupby('Sub-Category')['Amount'].sum().sort_values(ascending=False).head(top_n)


def get_loss_products(master: pd.DataFrame, top_n: int = 10) -> pd.Series:
    return master.loc[master['Profit'] < 0].groupby('Sub-Category')['Profit'].sum().sort_values().head(top_n)


def get_monthly_sales(master: pd.DataFrame) -> pd.DataFrame:
    monthly_sales = (
        master.groupby(master['Order Date'].dt.to_period('M'))['Amount']
        .sum()
        .reset_index()
    )
    monthly_sales['Month'] = monthly_sales['Order Date'].dt.to_timestamp()
    return monthly_sales[['Month', 'Amount']].rename(columns={'Amount': 'Sales'})


def build_sales_model(master: pd.DataFrame, model_name: str = 'Random Forest') -> dict:
    clean_df = master.dropna(subset=['Quantity', 'Profit', 'Order Year', 'Category', 'Amount']).copy()
    X = clean_df[['Quantity', 'Profit', 'Order Year', 'Category']]
    y = clean_df['Amount']

    numeric_features = ['Quantity', 'Profit', 'Order Year']
    categorical_features = ['Category']
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', 'passthrough', numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
        ]
    )

    pipelines = {
        'Linear Regression': Pipeline([('preprocessor', preprocessor), ('regressor', LinearRegression())]),
        'Random Forest': Pipeline([('preprocessor', preprocessor), ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))]),
    }

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    results = {}

    for name, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        results[name] = {
            'model': pipeline,
            'mae': float(mean_absolute_error(y_test, preds)),
            'rmse': float(mean_squared_error(y_test, preds, squared=False)),
            'r2': float(r2_score(y_test, preds)),
            'sample_predictions': pd.DataFrame({'Actual': y_test.reset_index(drop=True).head(5), 'Predicted': preds[:5]}),
        }
    return results


def get_dashboard_data(
    master: pd.DataFrame,
    targets: pd.DataFrame,
    selected_cities: list[str] | None = None,
    selected_categories: list[str] | None = None,
) -> dict:
    filtered = master.copy()
    if selected_cities:
        filtered = filtered[filtered['City'].isin(selected_cities)]
    if selected_categories:
        filtered = filtered[filtered['Category'].isin(selected_categories)]

    metrics = get_summary_metrics(filtered)
    top_products = get_top_products(filtered)
    monthly_sales = get_monthly_sales(filtered)

    targets_report = targets.copy()
    targets_report = targets_report.merge(
        filtered.assign(Month=filtered['Order Date'].dt.to_period('M').dt.to_timestamp()),
        on=['Month', 'Category'],
        how='left',
    )
    summary = targets_report.groupby(['Month', 'Category'])[['Target', 'Amount']].sum().reset_index()
    if not summary.empty:
        summary['Gap'] = summary['Amount'].fillna(0) - summary['Target'].fillna(0)
    return {
        'filtered': filtered,
        'metrics': metrics,
        'top_products': top_products,
        'monthly_sales': monthly_sales,
        'target_summary': summary,
    }
