"""
Engineering Data Systems Pipeline
Topic: AIM-01 - Tool Wear Degradation Analysis
Course: Computer Programming 1

This module implements a complete data analytics pipeline for analyzing
tool wear degradation patterns in industrial predictive maintenance systems.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
import warnings
import os

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set style for matplotlib
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


class DataPipeline:
    """
    A class to handle the complete data processing pipeline.
    
    This class manages data ingestion, cleaning, transformation,
    and preparation for analysis.
    
    Attributes:
        raw_data (pd.DataFrame): Original unprocessed dataset
        cleaned_data (pd.DataFrame): Processed and cleaned dataset
        data_path (str): Path to the data directory
    """
    
    def __init__(self, data_path: str = "data/"):
        """
        Initialize the DataPipeline with the specified data directory.
        
        Args:
            data_path (str): Path to the directory containing datasets
        """
        self.raw_data = None
        self.cleaned_data = None
        self.data_path = data_path
        self.cleaning_report = {}
    
    def load_data(self, filename: str = "dataset_original.csv") -> pd.DataFrame:
        """
        Load dataset from CSV file with comprehensive error handling.
        
        Args:
            filename (str): Name of the CSV file to load
            
        Returns:
            pd.DataFrame: Loaded dataset
            
        Raises:
            FileNotFoundError: If the specified file doesn't exist
            pd.errors.EmptyDataError: If the file is empty
        """
        filepath = os.path.join(self.data_path, filename)
        
        try:
            print(f"[INFO] Attempting to load data from: {filepath}")
            self.raw_data = pd.read_csv(filepath)
            print(f"[SUCCESS] Loaded {len(self.raw_data)} records with {len(self.raw_data.columns)} columns")
            print(f"[INFO] Columns found: {list(self.raw_data.columns)}")
            return self.raw_data
            
        except FileNotFoundError:
            print(f"[ERROR] File not found: {filepath}")
            print("[TIP] Make sure 'dataset_original.csv' is in the 'data/' folder")
            raise
            
        except pd.errors.EmptyDataError:
            print(f"[ERROR] The file {filepath} is empty")
            raise
            
        except Exception as e:
            print(f"[ERROR] Unexpected error loading data: {str(e)}")
            raise
    
    def apply_unique_filter(self, filter_type: str = "product_type_M") -> pd.DataFrame:
        """
        Apply a unique programmatic filter to ensure data slice uniqueness.
        
        IMPORTANT: Change this filter based on what you submitted to your instructor!
        
        Args:
            filter_type (str): Type of filter to apply
            
        Returns:
            pd.DataFrame: Filtered dataset
        """
        if self.raw_data is None:
            raise ValueError("No data loaded. Call load_data() first.")
        
        df = self.raw_data.copy()
        original_count = len(df)
        
        # =====================================================
        # MODIFY THIS SECTION BASED ON YOUR APPROVED FILTER
        # =====================================================
        
        if filter_type == "product_type_M":
            # Filter for Medium quality products only
            df = df[df['Type'] == 'M']
            filter_description = "Product Type = 'M' (Medium quality)"
            
        elif filter_type == "tool_wear_range":
            # Filter for specific tool wear range
            df = df[(df['Tool wear [min]'] >= 50) & (df['Tool wear [min]'] <= 150)]
            filter_description = "Tool wear between 50-150 minutes"
            
        elif filter_type == "high_speed":
            # Filter for high rotational speed
            df = df[df['Rotational speed [rpm]'] > 1500]
            filter_description = "Rotational speed > 1500 rpm"
        
        else:
            filter_description = "No filter applied"
        
        print(f"\n[FILTER APPLIED] {filter_description}")
        print(f"[INFO] Records: {original_count} → {len(df)} ({len(df)/original_count*100:.1f}% retained)")
        
        self.raw_data = df
        self.cleaning_report['filter_applied'] = filter_description
        self.cleaning_report['records_after_filter'] = len(df)
        
        return df
    
    def clean_data(self) -> pd.DataFrame:
        """
        Execute the complete data cleaning pipeline.
        
        This method handles:
        - Missing value detection and imputation
        - Duplicate record removal
        - Data type correction
        - Outlier flagging
        
        Returns:
            pd.DataFrame: Cleaned dataset
        """
        if self.raw_data is None:
            raise ValueError("No data loaded. Call load_data() first.")
        
        print("\n" + "="*60)
        print("INITIATING DATA CLEANING PIPELINE")
        print("="*60)
        
        df = self.raw_data.copy()
        initial_shape = df.shape
        
        # Step 1: Handle Missing Values
        print("\n[STEP 1] Checking for missing values...")
        missing_before = df.isnull().sum().sum()
        missing_by_column = df.isnull().sum()
        
        if missing_before > 0:
            print(f"  → Found {missing_before} missing values")
            for col in df.columns:
                if df[col].isnull().sum() > 0:
                    if df[col].dtype in ['float64', 'int64']:
                        # Impute numerical columns with median
                        median_val = df[col].median()
                        df[col].fillna(median_val, inplace=True)
                        print(f"    • {col}: Imputed with median ({median_val:.2f})")
                    else:
                        # Impute categorical columns with mode
                        mode_val = df[col].mode()[0]
                        df[col].fillna(mode_val, inplace=True)
                        print(f"    • {col}: Imputed with mode ({mode_val})")
        else:
            print("  → No missing values detected ✓")
        
        self.cleaning_report['missing_values_found'] = missing_before
        
        # Step 2: Remove Duplicates
        print("\n[STEP 2] Checking for duplicate records...")
        duplicates_before = df.duplicated().sum()
        
        if duplicates_before > 0:
            df = df.drop_duplicates()
            print(f"  → Removed {duplicates_before} duplicate records")
        else:
            print("  → No duplicate records found ✓")
        
        self.cleaning_report['duplicates_removed'] = duplicates_before
        
        # Step 3: Correct Data Types
        print("\n[STEP 3] Validating and correcting data types...")
        
        # Define expected numeric columns for this dataset
        numeric_columns = [
            'Air temperature [K]', 'Process temperature [K]',
            'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]'
        ]
        
        for col in numeric_columns:
            if col in df.columns:
                try:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                    print(f"  → {col}: Confirmed as numeric ✓")
                except Exception as e:
                    print(f"  → {col}: Conversion warning - {str(e)}")
        
        # Step 4: Handle any new missing values from type conversion
        new_missing = df.isnull().sum().sum()
        if new_missing > missing_before:
            print(f"\n[STEP 4] Handling {new_missing - missing_before} values that couldn't be converted...")
            df = df.dropna()
        
        # Step 5: Validate value ranges
        print("\n[STEP 5] Validating value ranges...")
        
        # Temperature should be in reasonable Kelvin range (250-350K typical)
        if 'Air temperature [K]' in df.columns:
            invalid_temp = ((df['Air temperature [K]'] < 250) | (df['Air temperature [K]'] > 400)).sum()
            if invalid_temp > 0:
                print(f"  → Found {invalid_temp} records with unusual temperature values (flagged)")
        
        # Tool wear should be non-negative
        if 'Tool wear [min]' in df.columns:
            negative_wear = (df['Tool wear [min]'] < 0).sum()
            if negative_wear > 0:
                df = df[df['Tool wear [min]'] >= 0]
                print(f"  → Removed {negative_wear} records with negative tool wear")
        
        # Final Report
        final_shape = df.shape
        print("\n" + "-"*60)
        print("CLEANING PIPELINE COMPLETE")
        print("-"*60)
        print(f"  Initial shape: {initial_shape}")
        print(f"  Final shape:   {final_shape}")
        print(f"  Records processed: {initial_shape[0] - final_shape[0]} removed")
        print("="*60 + "\n")
        
        self.cleaned_data = df
        self.cleaning_report['initial_records'] = initial_shape[0]
        self.cleaning_report['final_records'] = final_shape[0]
        
        return df
    
    def save_cleaned_data(self, filename: str = "dataset_cleaned.csv") -> None:
        """
        Save the cleaned dataset to a CSV file.
        
        Args:
            filename (str): Name for the output file
        """
        if self.cleaned_data is None:
            raise ValueError("No cleaned data available. Run clean_data() first.")
        
        filepath = os.path.join(self.data_path, filename)
        
        try:
            self.cleaned_data.to_csv(filepath, index=False)
            print(f"[SUCCESS] Cleaned data saved to: {filepath}")
        except Exception as e:
            print(f"[ERROR] Failed to save cleaned data: {str(e)}")
            raise


class StatisticalAnalyzer:
    """
    A class for performing comprehensive statistical analysis.
    
    This class computes descriptive statistics, distribution analysis,
    correlation analysis, and comparative analysis using NumPy.
    
    Attributes:
        data (pd.DataFrame): Dataset for analysis
        results (dict): Storage for all analysis results
    """
    
    def __init__(self, data: pd.DataFrame):
        """
        Initialize the analyzer with a dataset.
        
        Args:
            data (pd.DataFrame): Cleaned dataset for analysis
        """
        self.data = data
        self.results = {}
        self.numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
    
    def compute_descriptive_statistics(self) -> dict:
        """
        Calculate descriptive statistics using NumPy.
        
        Computes mean, median, standard deviation, and variance
        for all numeric columns.
        
        Returns:
            dict: Dictionary containing all descriptive statistics
        """
        print("\n" + "="*60)
        print("DESCRIPTIVE STATISTICS ANALYSIS")
        print("="*60)
        
        stats_dict = {}
        
        for col in self.numeric_columns:
            data_array = np.array(self.data[col].dropna())
            
            # NumPy computations (REQUIRED by project)
            mean_val = np.mean(data_array)
            median_val = np.median(data_array)
            std_val = np.std(data_array, ddof=1)  # Sample standard deviation
            var_val = np.var(data_array, ddof=1)  # Sample variance
            min_val = np.min(data_array)
            max_val = np.max(data_array)
            
            stats_dict[col] = {
                'mean': mean_val,
                'median': median_val,
                'std_dev': std_val,
                'variance': var_val,
                'min': min_val,
                'max': max_val,
                'count': len(data_array)
            }
            
            print(f"\n📊 {col}")
            print(f"   Mean:     {mean_val:.4f}")
            print(f"   Median:   {median_val:.4f}")
            print(f"   Std Dev:  {std_val:.4f}")
            print(f"   Variance: {var_val:.4f}")
            print(f"   Range:    [{min_val:.2f}, {max_val:.2f}]")
        
        self.results['descriptive'] = stats_dict
        return stats_dict
    
    def compute_distribution_analysis(self) -> dict:
        """
        Analyze data distributions including skewness and outliers.
        
        Returns:
            dict: Distribution metrics for each numeric column
        """
        print("\n" + "="*60)
        print("DISTRIBUTION ANALYSIS")
        print("="*60)
        
        dist_dict = {}
        
        for col in self.numeric_columns:
            data_array = np.array(self.data[col].dropna())
            
            # Skewness calculation
            n = len(data_array)
            mean = np.mean(data_array)
            std = np.std(data_array, ddof=1)
            skewness = np.mean(((data_array - mean) / std) ** 3) * (n / ((n-1) * (n-2))) * n if n > 2 else 0
            
            # Use scipy for more accurate skewness
            skewness = stats.skew(data_array)
            kurtosis = stats.kurtosis(data_array)
            
            # Outlier detection using IQR method
            q1 = np.percentile(data_array, 25)
            q3 = np.percentile(data_array, 75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            outliers = np.sum((data_array < lower_bound) | (data_array > upper_bound))
            outlier_percentage = (outliers / len(data_array)) * 100
            
            dist_dict[col] = {
                'skewness': skewness,
                'kurtosis': kurtosis,
                'q1': q1,
                'q3': q3,
                'iqr': iqr,
                'outliers_count': outliers,
                'outlier_percentage': outlier_percentage
            }
            
            # Interpret skewness
            if abs(skewness) < 0.5:
                skew_interpretation = "approximately symmetric"
            elif skewness > 0:
                skew_interpretation = "positively skewed (right-tailed)"
            else:
                skew_interpretation = "negatively skewed (left-tailed)"
            
            print(f"\n📈 {col}")
            print(f"   Skewness: {skewness:.4f} → {skew_interpretation}")
            print(f"   Kurtosis: {kurtosis:.4f}")
            print(f"   IQR:      {iqr:.4f}")
            print(f"   Outliers: {outliers} ({outlier_percentage:.2f}%)")
        
        self.results['distribution'] = dist_dict
        return dist_dict
    
    def compute_correlation_analysis(self) -> pd.DataFrame:
        """
        Calculate correlation matrix and identify significant relationships.
        
        Returns:
            pd.DataFrame: Correlation matrix
        """
        print("\n" + "="*60)
        print("CORRELATION ANALYSIS")
        print("="*60)
        
        # Compute correlation matrix using NumPy
        numeric_data = self.data[self.numeric_columns]
        correlation_matrix = numeric_data.corr()
        
        # Find strong correlations (excluding self-correlations)
        print("\n🔗 Significant Correlations (|r| > 0.5):")
        print("-" * 50)
        
        strong_correlations = []
        for i, col1 in enumerate(self.numeric_columns):
            for j, col2 in enumerate(self.numeric_columns):
                if i < j:  # Avoid duplicates and self-correlation
                    corr_val = correlation_matrix.loc[col1, col2]
                    if abs(corr_val) > 0.5:
                        # Interpret correlation strength
                        if abs(corr_val) > 0.8:
                            strength = "Very Strong"
                        elif abs(corr_val) > 0.6:
                            strength = "Strong"
                        else:
                            strength = "Moderate"
                        
                        direction = "Positive" if corr_val > 0 else "Negative"
                        
                        strong_correlations.append({
                            'var1': col1,
                            'var2': col2,
                            'correlation': corr_val,
                            'strength': strength,
                            'direction': direction
                        })
                        
                        print(f"   {col1[:20]:20} ↔ {col2[:20]:20}")
                        print(f"   r = {corr_val:.4f} ({strength} {direction})")
                        print()
        
        if not strong_correlations:
            print("   No correlations with |r| > 0.5 found")
        
        self.results['correlation_matrix'] = correlation_matrix
        self.results['strong_correlations'] = strong_correlations
        
        return correlation_matrix
    
    def compute_comparative_analysis(self) -> dict:
        """
        Compare tool wear patterns between failed and non-failed machines.
        
        This is the core engineering analysis for predictive maintenance.
        
        Returns:
            dict: Comparative statistics between groups
        """
        print("\n" + "="*60)
        print("COMPARATIVE ANALYSIS: Failed vs Non-Failed Machines")
        print("="*60)
        
        # Check if Machine failure column exists
        failure_col = 'Machine failure'
        if failure_col not in self.data.columns:
            print("[WARNING] Machine failure column not found")
            return {}
        
        # Split data into two groups
        failed = self.data[self.data[failure_col] == 1]
        not_failed = self.data[self.data[failure_col] == 0]
        
        print(f"\n📊 Group Sizes:")
        print(f"   Failed machines:     {len(failed)} ({len(failed)/len(self.data)*100:.1f}%)")
        print(f"   Non-failed machines: {len(not_failed)} ({len(not_failed)/len(self.data)*100:.1f}%)")
        
        comparative_stats = {}
        
        # Key columns to compare
        compare_columns = ['Tool wear [min]', 'Rotational speed [rpm]', 
                          'Torque [Nm]', 'Air temperature [K]', 'Process temperature [K]']
        
        print(f"\n📈 Comparison of Key Variables:")
        print("-" * 70)
        print(f"{'Variable':<25} {'Failed Mean':>15} {'Non-Failed Mean':>15} {'Difference':>12}")
        print("-" * 70)
        
        for col in compare_columns:
            if col in self.data.columns:
                failed_mean = np.mean(failed[col].dropna())
                not_failed_mean = np.mean(not_failed[col].dropna())
                difference = failed_mean - not_failed_mean
                pct_diff = (difference / not_failed_mean * 100) if not_failed_mean != 0 else 0
                
                # Perform t-test for statistical significance
                t_stat, p_value = stats.ttest_ind(
                    failed[col].dropna(), 
                    not_failed[col].dropna()
                )
                
                comparative_stats[col] = {
                    'failed_mean': failed_mean,
                    'not_failed_mean': not_failed_mean,
                    'difference': difference,
                    'percent_difference': pct_diff,
                    't_statistic': t_stat,
                    'p_value': p_value,
                    'significant': p_value < 0.05
                }
                
                sig_marker = "*" if p_value < 0.05 else ""
                print(f"{col:<25} {failed_mean:>15.2f} {not_failed_mean:>15.2f} {difference:>+12.2f}{sig_marker}")
        
        print("-" * 70)
        print("* indicates statistically significant difference (p < 0.05)")
        
        self.results['comparative'] = comparative_stats
        self.results['failed_count'] = len(failed)
        self.results['not_failed_count'] = len(not_failed)
        
        return comparative_stats
    
    def get_summary_table(self) -> pd.DataFrame:
        """
        Generate a summary table of all descriptive statistics.
        
        Returns:
            pd.DataFrame: Formatted summary table
        """
        if 'descriptive' not in self.results:
            self.compute_descriptive_statistics()
        
        summary_data = []
        for col, stats in self.results['descriptive'].items():
            summary_data.append({
                'Variable': col,
                'Mean': f"{stats['mean']:.4f}",
                'Median': f"{stats['median']:.4f}",
                'Std Dev': f"{stats['std_dev']:.4f}",
                'Variance': f"{stats['variance']:.4f}",
                'Min': f"{stats['min']:.2f}",
                'Max': f"{stats['max']:.2f}"
            })
        
        return pd.DataFrame(summary_data)


class Visualizer:
    """
    A class for creating static and animated visualizations.
    
    Generates publication-ready charts for the IEEE paper including
    histograms, boxplots, scatter plots, heatmaps, and animations.
    
    Attributes:
        data (pd.DataFrame): Dataset for visualization
        output_path (str): Directory to save output files
    """
    
    def __init__(self, data: pd.DataFrame, output_path: str = "outputs/"):
        """
        Initialize the visualizer.
        
        Args:
            data (pd.DataFrame): Dataset to visualize
            output_path (str): Directory for saving output files
        """
        self.data = data
        self.output_path = output_path
        
        # Create output directory if it doesn't exist
        os.makedirs(output_path, exist_ok=True)
    
    def create_tool_wear_histogram(self) -> None:
        """
        Create a histogram of tool wear distribution.
        
        Static Visualization #1
        """
        print("\n[VIZ] Creating Tool Wear Distribution Histogram...")
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Create histogram with KDE
        data = self.data['Tool wear [min]'].dropna()
        
        ax.hist(data, bins=30, edgecolor='black', alpha=0.7, 
                color='steelblue', density=True, label='Histogram')
        
        # Add KDE curve
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(data)
        x_range = np.linspace(data.min(), data.max(), 200)
        ax.plot(x_range, kde(x_range), 'r-', linewidth=2, label='KDE')
        
        # Add mean and median lines
        mean_val = np.mean(data)
        median_val = np.median(data)
        ax.axvline(mean_val, color='green', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.1f}')
        ax.axvline(median_val, color='orange', linestyle='--', linewidth=2, label=f'Median: {median_val:.1f}')
        
        ax.set_xlabel('Tool Wear (minutes)', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title('Distribution of Tool Wear Duration', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        filepath = os.path.join(self.output_path, 'static_01_tool_wear_histogram.png')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   → Saved: {filepath}")
    
    def create_correlation_heatmap(self) -> None:
        """
        Create a correlation heatmap of all numeric variables.
        
        Static Visualization #2
        """
        print("\n[VIZ] Creating Correlation Heatmap...")
        
        # Select numeric columns
        numeric_cols = ['Air temperature [K]', 'Process temperature [K]', 
                       'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
        
        # Filter to only existing columns
        available_cols = [col for col in numeric_cols if col in self.data.columns]
        
        correlation_matrix = self.data[available_cols].corr()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Create heatmap
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool), k=1)
        
        sns.heatmap(correlation_matrix, 
                   annot=True, 
                   fmt='.3f',
                   cmap='RdBu_r',
                   center=0,
                   square=True,
                   linewidths=0.5,
                   cbar_kws={'label': 'Correlation Coefficient'},
                   ax=ax,
                   vmin=-1, vmax=1)
        
        ax.set_title('Correlation Matrix: Sensor Variables', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        filepath = os.path.join(self.output_path, 'static_02_correlation_heatmap.png')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   → Saved: {filepath}")
    
    def create_failure_comparison_boxplot(self) -> None:
        """
        Create boxplots comparing variables between failed and non-failed machines.
        
        Static Visualization #3
        """
        print("\n[VIZ] Creating Failure Comparison Boxplots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        variables = ['Tool wear [min]', 'Rotational speed [rpm]', 
                    'Torque [Nm]', 'Process temperature [K]']
        
        colors = ['#3498db', '#e74c3c']  # Blue for no failure, Red for failure
        
        for idx, var in enumerate(variables):
            if var in self.data.columns and 'Machine failure' in self.data.columns:
                # Create boxplot
                box_data = [
                    self.data[self.data['Machine failure'] == 0][var].dropna(),
                    self.data[self.data['Machine failure'] == 1][var].dropna()
                ]
                
                bp = axes[idx].boxplot(box_data, patch_artist=True, labels=['No Failure', 'Failure'])
                
                # Color the boxes
                for patch, color in zip(bp['boxes'], colors):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)
                
                axes[idx].set_ylabel(var, fontsize=10)
                axes[idx].set_title(f'{var} by Machine Status', fontsize=11, fontweight='bold')
                axes[idx].grid(True, alpha=0.3)
        
        plt.suptitle('Comparison of Sensor Values: Failed vs Non-Failed Machines', 
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        filepath = os.path.join(self.output_path, 'static_03_failure_comparison_boxplot.png')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   → Saved: {filepath}")
    
    def create_scatter_torque_vs_speed(self) -> None:
        """
        Create scatter plot of Torque vs Rotational Speed colored by failure.
        
        Static Visualization #4 (Bonus)
        """
        print("\n[VIZ] Creating Torque vs Speed Scatter Plot...")
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Separate by failure status
        no_fail = self.data[self.data['Machine failure'] == 0]
        fail = self.data[self.data['Machine failure'] == 1]
        
        ax.scatter(no_fail['Rotational speed [rpm]'], no_fail['Torque [Nm]'], 
                  alpha=0.5, c='#3498db', label='No Failure', s=20)
        ax.scatter(fail['Rotational speed [rpm]'], fail['Torque [Nm]'], 
                  alpha=0.8, c='#e74c3c', label='Failure', s=40, marker='x')
        
        ax.set_xlabel('Rotational Speed (rpm)', fontsize=12)
        ax.set_ylabel('Torque (Nm)', fontsize=12)
        ax.set_title('Torque vs Rotational Speed (Colored by Failure Status)', 
                    fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        filepath = os.path.join(self.output_path, 'static_04_torque_vs_speed_scatter.png')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   → Saved: {filepath}")
    
    def create_tool_wear_animation(self) -> None:
        """
        Create an animated visualization showing tool wear accumulation over time.
        
        Animated Visualization #1
        """
        print("\n[VIZ] Creating Tool Wear Animation (this may take a moment)...")
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Sort data by tool wear to simulate time progression
        sorted_data = self.data.sort_values('Tool wear [min]').reset_index(drop=True)
        
        # Prepare data for animation
        tool_wear = sorted_data['Tool wear [min]'].values
        failures = sorted_data['Machine failure'].values if 'Machine failure' in sorted_data.columns else np.zeros(len(sorted_data))
        
        # Number of frames
        n_frames = min(100, len(sorted_data))
        frame_indices = np.linspace(0, len(sorted_data)-1, n_frames, dtype=int)
        
        # Colors based on failure
        colors = np.where(failures == 1, 'red', 'steelblue')
        
        def animate(frame):
            ax.clear()
            current_idx = frame_indices[frame]
            
            # Plot data up to current point
            ax.scatter(range(current_idx+1), tool_wear[:current_idx+1], 
                      c=colors[:current_idx+1], alpha=0.6, s=10)
            
            # Add running statistics
            current_mean = np.mean(tool_wear[:current_idx+1])
            current_std = np.std(tool_wear[:current_idx+1])
            
            ax.axhline(current_mean, color='green', linestyle='--', 
                      label=f'Running Mean: {current_mean:.1f}')
            ax.fill_between(range(current_idx+1), 
                           current_mean - current_std, 
                           current_mean + current_std, 
                           alpha=0.2, color='green')
            
            ax.set_xlim(0, len(sorted_data))
            ax.set_ylim(0, tool_wear.max() * 1.1)
            ax.set_xlabel('Machine Index (sorted by wear)', fontsize=11)
            ax.set_ylabel('Tool Wear (minutes)', fontsize=11)
            ax.set_title(f'Tool Wear Accumulation Pattern\n'
                        f'Samples: {current_idx+1}/{len(sorted_data)}', 
                        fontsize=12, fontweight='bold')
            ax.legend(loc='upper left')
            ax.grid(True, alpha=0.3)
            
            return ax,
        
        anim = animation.FuncAnimation(fig, animate, frames=n_frames, 
                                       interval=100, blit=False)
        
        # Save as GIF
        filepath = os.path.join(self.output_path, 'animation_01_tool_wear_accumulation.gif')
        anim.save(filepath, writer='pillow', fps=10)
        plt.close()
        
        print(f"   → Saved: {filepath}")
        
        # Also save key frames for IEEE paper
        self._save_animation_frames(sorted_data, tool_wear, colors, 'animation_01')
    
    def create_failure_distribution_animation(self) -> None:
        """
        Create animated histogram showing failure rate by tool wear bins.
        
        Animated Visualization #2
        """
        print("\n[VIZ] Creating Failure Distribution Animation...")
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Create tool wear bins
        tool_wear = self.data['Tool wear [min]'].values
        failures = self.data['Machine failure'].values if 'Machine failure' in self.data.columns else np.zeros(len(self.data))
        
        # Define bins
        n_bins = 20
        bins = np.linspace(tool_wear.min(), tool_wear.max(), n_bins + 1)
        
        def animate(frame):
            ax.clear()
            
            # Show bins up to current frame
            current_bins = frame + 1
            
            failure_rates = []
            bin_centers = []
            
            for i in range(min(current_bins, n_bins)):
                mask = (tool_wear >= bins[i]) & (tool_wear < bins[i+1])
                if mask.sum() > 0:
                    rate = failures[mask].mean() * 100
                else:
                    rate = 0
                failure_rates.append(rate)
                bin_centers.append((bins[i] + bins[i+1]) / 2)
            
            colors = ['#e74c3c' if r > 10 else '#f39c12' if r > 5 else '#27ae60' 
                     for r in failure_rates]
            
            ax.bar(bin_centers, failure_rates, width=(bins[1]-bins[0])*0.8, 
                  color=colors, edgecolor='black', alpha=0.7)
            
            ax.set_xlim(bins[0], bins[-1])
            ax.set_ylim(0, 50)
            ax.set_xlabel('Tool Wear (minutes)', fontsize=11)
            ax.set_ylabel('Failure Rate (%)', fontsize=11)
            ax.set_title(f'Machine Failure Rate by Tool Wear Duration\n'
                        f'Bins Analyzed: {current_bins}/{n_bins}', 
                        fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            
            # Add threshold line
            ax.axhline(10, color='red', linestyle='--', alpha=0.5, 
                      label='Warning Threshold (10%)')
            ax.legend(loc='upper right')
            
            return ax,
        
        anim = animation.FuncAnimation(fig, animate, frames=n_bins, 
                                       interval=300, blit=False)
        
        filepath = os.path.join(self.output_path, 'animation_02_failure_rate_by_wear.gif')
        anim.save(filepath, writer='pillow', fps=5)
        plt.close()
        
        print(f"   → Saved: {filepath}")
        
        # Save final frame for paper
        self._save_final_failure_frame(tool_wear, failures, bins, n_bins)
    
    def _save_animation_frames(self, sorted_data, tool_wear, colors, prefix):
        """Save key frames from animation for IEEE paper."""
        frames_to_save = [0.25, 0.5, 0.75, 1.0]  # 25%, 50%, 75%, 100%
        
        for pct in frames_to_save:
            idx = int(len(sorted_data) * pct) - 1
            
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.scatter(range(idx+1), tool_wear[:idx+1], 
                      c=colors[:idx+1], alpha=0.6, s=10)
            
            current_mean = np.mean(tool_wear[:idx+1])
            ax.axhline(current_mean, color='green', linestyle='--', 
                      label=f'Mean: {current_mean:.1f}')
            
            ax.set_xlim(0, len(sorted_data))
            ax.set_ylim(0, tool_wear.max() * 1.1)
            ax.set_xlabel('Machine Index', fontsize=11)
            ax.set_ylabel('Tool Wear (minutes)', fontsize=11)
            ax.set_title(f'Tool Wear Pattern - {int(pct*100)}% of Data', fontsize=12)
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            filepath = os.path.join(self.output_path, f'{prefix}_frame_{int(pct*100)}.png')
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            plt.close()
    
    def _save_final_failure_frame(self, tool_wear, failures, bins, n_bins):
        """Save final frame of failure animation."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        failure_rates = []
        bin_centers = []
        
        for i in range(n_bins):
            mask = (tool_wear >= bins[i]) & (tool_wear < bins[i+1])
            rate = failures[mask].mean() * 100 if mask.sum() > 0 else 0
            failure_rates.append(rate)
            bin_centers.append((bins[i] + bins[i+1]) / 2)
        
        colors = ['#e74c3c' if r > 10 else '#f39c12' if r > 5 else '#27ae60' 
                 for r in failure_rates]
        
        ax.bar(bin_centers, failure_rates, width=(bins[1]-bins[0])*0.8, 
              color=colors, edgecolor='black', alpha=0.7)
        ax.axhline(10, color='red', linestyle='--', alpha=0.5)
        
        ax.set_xlabel('Tool Wear (minutes)', fontsize=11)
        ax.set_ylabel('Failure Rate (%)', fontsize=11)
        ax.set_title('Machine Failure Rate by Tool Wear Duration', fontsize=12)
        ax.grid(True, alpha=0.3, axis='y')
        
        filepath = os.path.join(self.output_path, 'animation_02_final_frame.png')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_interactive_plotly_scatter(self) -> None:
        """
        Create an interactive Plotly scatter plot for deeper exploration.
        
        Bonus visualization - saves as HTML
        """
        print("\n[VIZ] Creating Interactive Plotly Visualization...")
        
        fig = px.scatter(
            self.data,
            x='Rotational speed [rpm]',
            y='Torque [Nm]',
            color='Machine failure',
            size='Tool wear [min]',
            hover_data=['Air temperature [K]', 'Process temperature [K]'],
            title='Interactive: Torque vs Speed (Size = Tool Wear)',
            color_discrete_map={0: 'blue', 1: 'red'},
            labels={'Machine failure': 'Failure Status'}
        )
        
        fig.update_layout(
            xaxis_title='Rotational Speed (rpm)',
            yaxis_title='Torque (Nm)',
            template='plotly_white'
        )
        
        filepath = os.path.join(self.output_path, 'interactive_scatter.html')
        fig.write_html(filepath)
        
        print(f"   → Saved: {filepath}")
    
    def generate_all_visualizations(self) -> None:
        """Generate all required visualizations."""
        print("\n" + "="*60)
        print("GENERATING ALL VISUALIZATIONS")
        print("="*60)
        
        # Static visualizations (minimum 3 required)
        self.create_tool_wear_histogram()
        self.create_correlation_heatmap()
        self.create_failure_comparison_boxplot()
        self.create_scatter_torque_vs_speed()  # Bonus 4th static
        
        # Animated visualizations (minimum 2 required)
        self.create_tool_wear_animation()
        self.create_failure_distribution_animation()
        
        # Interactive (bonus)
        self.create_interactive_plotly_scatter()
        
        print("\n" + "="*60)
        print("ALL VISUALIZATIONS COMPLETE")
        print("="*60)


def generate_report(pipeline: DataPipeline, analyzer: StatisticalAnalyzer) -> str:
    """
    Generate a text summary report of all analyses.
    
    Args:
        pipeline: The data pipeline object
        analyzer: The statistical analyzer object
        
    Returns:
        str: Formatted report text
    """
    report = []
    report.append("="*70)
    report.append("ENGINEERING DATA SYSTEMS PIPELINE - ANALYSIS REPORT")
    report.append("Topic: AIM-01 - Tool Wear Degradation Analysis")
    report.append("="*70)
    
    # Data Pipeline Summary
    report.append("\n--- DATA PIPELINE SUMMARY ---")
    if hasattr(pipeline, 'cleaning_report'):
        cr = pipeline.cleaning_report
        report.append(f"Filter Applied: {cr.get('filter_applied', 'None')}")
        report.append(f"Initial Records: {cr.get('initial_records', 'N/A')}")
        report.append(f"Final Records: {cr.get('final_records', 'N/A')}")
        report.append(f"Missing Values Found: {cr.get('missing_values_found', 0)}")
        report.append(f"Duplicates Removed: {cr.get('duplicates_removed', 0)}")
    
    # Statistical Summary
    report.append("\n--- KEY STATISTICAL FINDINGS ---")
    if 'descriptive' in analyzer.results:
        tw_stats = analyzer.results['descriptive'].get('Tool wear [min]', {})
        report.append(f"Tool Wear Mean: {tw_stats.get('mean', 0):.2f} minutes")
        report.append(f"Tool Wear Std Dev: {tw_stats.get('std_dev', 0):.2f} minutes")
        report.append(f"Tool Wear Range: [{tw_stats.get('min', 0):.1f}, {tw_stats.get('max', 0):.1f}]")
    
    # Comparative Analysis
    report.append("\n--- FAILURE ANALYSIS ---")
    if 'comparative' in analyzer.results:
        tw_comp = analyzer.results['comparative'].get('Tool wear [min]', {})
        report.append(f"Failed Machines - Avg Tool Wear: {tw_comp.get('failed_mean', 0):.2f} min")
        report.append(f"Non-Failed Machines - Avg Tool Wear: {tw_comp.get('not_failed_mean', 0):.2f} min")
        report.append(f"Difference: {tw_comp.get('difference', 0):+.2f} min")
        report.append(f"Statistically Significant: {'Yes' if tw_comp.get('significant', False) else 'No'}")
    
    report.append("\n" + "="*70)
    report.append("END OF REPORT")
    report.append("="*70)
    
    return "\n".join(report)


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():
    """
    Main execution function for the Engineering Data Systems Pipeline.
    
    This function orchestrates the complete data analytics workflow:
    1. Data ingestion
    2. Unique filter application
    3. Data cleaning
    4. Statistical analysis
    5. Visualization generation
    6. Report creation
    """
    
    print("\n" + "="*70)
    print("  ENGINEERING DATA SYSTEMS PIPELINE")
    print("  Topic: AIM-01 - Tool Wear Degradation Analysis")
    print("  Course: Computer Programming 1")
    print("="*70)
    
    # =====================================================
    # PHASE 1: DATA INGESTION
    # =====================================================
    
    print("\n▶ PHASE 1: DATA INGESTION")
    pipeline = DataPipeline(data_path="data/")
    
    try:
        pipeline.load_data("dataset_original.csv")
    except FileNotFoundError:
        print("\n[CRITICAL ERROR] Could not find dataset!")
        print("Please ensure 'dataset_original.csv' is in the 'data/' folder")
        print("Download from Kaggle: Search 'AI4I 2020 Predictive Maintenance'")
        return
    
    # =====================================================
    # PHASE 2: APPLY UNIQUE FILTER
    # =====================================================
    
    print("\n▶ PHASE 2: APPLYING UNIQUE FILTER")
    
    # ⚠️ CHANGE THIS to match your approved filter!
    # Options: "product_type_M", "tool_wear_range", "high_speed"
    pipeline.apply_unique_filter(filter_type="product_type_M")
    
    # =====================================================
    # PHASE 3: DATA CLEANING
    # =====================================================
    
    print("\n▶ PHASE 3: DATA CLEANING")
    pipeline.clean_data()
    pipeline.save_cleaned_data("dataset_cleaned.csv")
    
    # =====================================================
    # PHASE 4: STATISTICAL ANALYSIS
    # =====================================================
    
    print("\n▶ PHASE 4: STATISTICAL ANALYSIS")
    analyzer = StatisticalAnalyzer(pipeline.cleaned_data)
    
    analyzer.compute_descriptive_statistics()
    analyzer.compute_distribution_analysis()
    analyzer.compute_correlation_analysis()
    analyzer.compute_comparative_analysis()
    
    # Print summary table
    print("\n--- SUMMARY STATISTICS TABLE ---")
    summary_table = analyzer.get_summary_table()
    print(summary_table.to_string(index=False))
    
    # =====================================================
    # PHASE 5: VISUALIZATION
    # =====================================================
    
    print("\n▶ PHASE 5: VISUALIZATION GENERATION")
    visualizer = Visualizer(pipeline.cleaned_data, output_path="outputs/")
    visualizer.generate_all_visualizations()
    
    # =====================================================
    # PHASE 6: GENERATE REPORT
    # =====================================================
    
    print("\n▶ PHASE 6: GENERATING FINAL REPORT")
    report = generate_report(pipeline, analyzer)
    print(report)
    
    # Save report to file
    with open("outputs/analysis_report.txt", "w") as f:
        f.write(report)
    print("\n[SUCCESS] Report saved to: outputs/analysis_report.txt")
    
    # =====================================================
    # COMPLETION
    # =====================================================
    
    print("\n" + "="*70)
    print("  PIPELINE EXECUTION COMPLETE")
    print("="*70)
    print("\n📁 Output files generated:")
    print("   • data/dataset_cleaned.csv")
    print("   • outputs/static_01_tool_wear_histogram.png")
    print("   • outputs/static_02_correlation_heatmap.png")
    print("   • outputs/static_03_failure_comparison_boxplot.png")
    print("   • outputs/static_04_torque_vs_speed_scatter.png")
    print("   • outputs/animation_01_tool_wear_accumulation.gif")
    print("   • outputs/animation_02_failure_rate_by_wear.gif")
    print("   • outputs/interactive_scatter.html")
    print("   • outputs/analysis_report.txt")
    print("\n✅ Ready for IEEE paper and GitHub submission!")


if __name__ == "__main__":
    main()
