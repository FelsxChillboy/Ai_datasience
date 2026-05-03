import streamlit as st
from src.data_science_project import preprocess_data, get_dashboard_data, build_sales_model


def main():
    st.set_page_config(page_title='E-Commerce Sales Dashboard', layout='wide')
    st.title('E-Commerce Sales Performance Dashboard')

    master, targets = preprocess_data('dataset')

    st.sidebar.header('Filter Data')
    city_options = sorted(master['City'].dropna().unique())
    category_options = sorted(master['Category'].dropna().unique())

    selected_cities = st.sidebar.multiselect('City', city_options, default=city_options)
    selected_categories = st.sidebar.multiselect('Category', category_options, default=category_options)

    dashboard_data = get_dashboard_data(master, targets, selected_cities, selected_categories)

    st.metric('Total Sales', f"{dashboard_data['metrics']['total_sales']:,.2f}")
    st.metric('Total Profit', f"{dashboard_data['metrics']['total_profit']:,.2f}")
    st.metric('Total Orders', dashboard_data['metrics']['total_orders'])

    st.subheader('Sales Trend')
    st.line_chart(dashboard_data['monthly_sales'].set_index('Month')['Sales'])

    st.subheader('Top Products by Revenue')
    st.bar_chart(dashboard_data['top_products'])

    st.subheader('Target vs Actual')
    if not dashboard_data['target_summary'].empty:
        st.dataframe(dashboard_data['target_summary'].reset_index(drop=True))
    else:
        st.write('Tidak ada data target untuk filter yang dipilih.')

    with st.expander('Model Regression Summary'):
        model_results = build_sales_model(master)
        for name, result in model_results.items():
            st.write(f'**{name}**')
            st.write(f"MAE: {result['mae']:.2f}")
            st.write(f"RMSE: {result['rmse']:.2f}")
            st.write(f"R²: {result['r2']:.3f}")
            st.dataframe(result['sample_predictions'])


if __name__ == '__main__':
    main()
