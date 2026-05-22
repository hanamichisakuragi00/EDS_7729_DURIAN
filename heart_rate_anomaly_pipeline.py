import pandas as pd
import numpy as np
import os
import plotly.express as px
from scipy.stats import skew

class CardiacDataPipeline:
    """
    Final Project: Engineering Data Systems Pipeline
    Topic: BIO-01 Heart Rate Telemetry
    """
    def __init__(self, file_path):
        self.file_path = file_path
        self.raw_data = None
        self.cleaned_data = None
        self.filtered_data = None
        
        # Create mandatory project folders
        os.makedirs('data', exist_ok=True)
        os.makedirs('outputs', exist_ok=True)

    def load_data(self):
        """Module 1: Data Ingestion"""
        try:
            self.raw_data = pd.read_csv(self.file_path)
            print("Successfully loaded engineering dataset.")
        except Exception as e:
            print(f"Ingestion Error: {e}")

    def clean_data(self):
        """Module 2: Automated Cleaning Pipeline"""
        if self.raw_data is None: return
        df = self.raw_data.copy()
        # Handle missing/null values using NumPy-based median
        df = df.fillna(df.median(numeric_only=True))
        df = df.drop_duplicates()
        self.cleaned_data = df
        self.cleaned_data.to_csv('data/dataset_cleaned.csv', index=False)
        print("Data cleaning complete.")

    def apply_unique_filter(self):
        """Module 3: Unique Filter (Bradycardia & Tachycardia)"""
        df = self.cleaned_data.copy()
        
        # Unique programmatic filter logic for your assigned tracking criteria
        conditions = [
            (df['hbpermin'] < 60),
            (df['hbpermin'] >= 60) & (df['hbpermin'] <= 100),
            (df['hbpermin'] > 100)
        ]
        choices = ['Bradycardia', 'Normal', 'Tachycardia']
        df['Cardiac_State'] = np.select(conditions, choices, default='Normal')
        self.filtered_data = df
        print("Unique filter logic applied to heart rate data.")

    def compute_statistics(self):
        """Module 4: Engineering Analytics (NumPy)"""
        hr = self.filtered_data['hbpermin'].values
        print("\n--- Engineering Statistical Interpretation (NumPy) ---")
        print(f"Mean Heart Rate: {np.mean(hr):.2f}")
        print(f"Median Heart Rate: {np.median(hr):.2f}")
        print(f"Std Deviation: {np.std(hr):.2f}")
        print(f"Variance: {np.var(hr):.2f}")
        print(f"Skewness: {skew(hr):.2f}")

    def generate_visualizations(self):
        """Module 5: VII. VISUALIZATION & ANIMATION"""
        df = self.filtered_data
        print("Generating visualization suite...")
        
        # --- STATIC GRAPHS (Now safely saving as PNG images again) ---
        # 1. Histogram
        fig1 = px.histogram(df, x="hbpermin", color="Cardiac_State", 
                           title="[Static 1] Distribution of Heart Rates",
                           labels={'hbpermin': 'Heart Rate (BPM)'},
                           color_discrete_map={'Normal':'green', 'Tachycardia':'red', 'Bradycardia':'blue'})
        fig1.write_image("outputs/static_histogram.png")

        # 2. Boxplot
        fig2 = px.box(df, x="Cardiac_State", y="RMSSD", 
                     title="[Static 2] HRV (RMSSD) Variance by Cardiac State")
        fig2.write_image("outputs/static_boxplot.png")

        # 3. Scatter Plot
        fig3 = px.scatter(df, x="hbpermin", y="RMSSD", color="Cardiac_State",
                         title="[Static 3] Heart Rate vs. RMSSD Correlation")
        fig3.write_image("outputs/static_scatter.png")

        # --- ANIMATED GRAPHS (Must stay as HTML to support motion playbacks) ---
        # 4. Animated Scatter
        df_anim = df.head(100).sort_values('RECORD')
        fig4 = px.scatter(df_anim, x="RECORD", y="hbpermin", 
                         animation_frame="RECORD", color="Cardiac_State",
                         title="[Animated 1] Heart Rate Trend over Time (Record Sequence)",
                         range_y=[df['hbpermin'].min()-10, df['hbpermin'].max()+10])
        fig4.write_html("outputs/animation_heart_rate.html")

        # 5. Animated Violin
        fig5 = px.violin(df, y="hbpermin", x="Cardiac_State", 
                        animation_frame="Cardiac_State", color="Cardiac_State",
                        title="[Animated 2] Distribution Shift across Cardiac Categories")
        fig5.write_html("outputs/animation_distribution_shift.html")
        
        print("\n--- Project Deliverables Successfully Generated ---")
        print("Static Images: static_histogram.png, static_boxplot.png, static_scatter.png")
        print("Animated Web Graphs: animation_heart_rate.html, animation_distribution_shift.html")

if __name__ == "__main__":
    # Standard engineering execution block
    pipeline = CardiacDataPipeline('ECGCvdata.csv')
    pipeline.load_data()
    pipeline.clean_data()
    pipeline.apply_unique_filter()
    pipeline.compute_statistics()
    pipeline.generate_visualizations()