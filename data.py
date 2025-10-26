
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# Configure plotting
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 7)


class DataAnalyzer:
    """Main class for data analysis and visualization"""
    
    def __init__(self, data_path):
        self.data_path = Path(data_path)
        self.df = None
        self.numeric_cols = None
        self.categorical_cols = None
        
    def load_data(self):
        """Load CSV file"""
        try:
            self.df = pd.read_csv(self.data_path)
            print(f"✓ Loaded {self.data_path.name}: {self.df.shape[0]} rows, {self.df.shape[1]} cols")
            return True
        except Exception as e:
            print(f"✗ Error loading data: {e}")
            return False
    
    def analyze_columns(self):
        """Separate numeric and categorical columns"""
        self.numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = self.df.select_dtypes(include=['object']).columns.tolist()
        
    def get_summary_stats(self):
        """Calculate summary statistics"""
        return self.df[self.numeric_cols].describe().round(2)
    
    def check_missing(self):
        """Check for missing values"""
        missing = self.df.isnull().sum()
        return missing[missing > 0] if missing.sum() > 0 else "No missing values"
    
    def plot_distribution(self, col, output_file='distribution.png'):
        """Plot distribution of a numeric column"""
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        self.df[col].hist(bins=30, ax=ax, color='steelblue', edgecolor='black', alpha=0.7)
        ax.set_title(f'Distribution of {col}', fontsize=12, fontweight='bold')
        ax.set_xlabel(col)
        ax.set_ylabel('Frequency')
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: {output_file}")
    
    def plot_categorical(self, col, value_col=None, output_file='categorical.png'):
        """Plot categorical column with counts or averages"""
        fig, ax = plt.subplots(figsize=(10, 5))
        
        if value_col:
            grouped = self.df.groupby(col)[value_col].mean().sort_values(ascending=False)
            grouped.plot(kind='bar', ax=ax, color='coral', edgecolor='black')
            ax.set_ylabel(f'Average {value_col}')
        else:
            self.df[col].value_counts().plot(kind='bar', ax=ax, color='skyblue', edgecolor='black')
            ax.set_ylabel('Count')
        
        ax.set_title(f'{col} Analysis', fontsize=12, fontweight='bold')
        ax.set_xlabel(col)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: {output_file}")
    
    def plot_scatter(self, x_col, y_col, hue=None, output_file='scatter.png'):
        """Create scatter plot"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        if hue and hue in self.df.columns:
            sns.scatterplot(data=self.df, x=x_col, y=y_col, hue=hue, ax=ax, s=80, alpha=0.6)
        else:
            sns.scatterplot(data=self.df, x=x_col, y=y_col, ax=ax, s=80, alpha=0.6, color='darkblue')
        
        ax.set_title(f'{x_col} vs {y_col}', fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: {output_file}")
    
    def plot_correlation_matrix(self, output_file='correlation.png'):
        """Create correlation heatmap"""
        if len(self.numeric_cols) < 2:
            print("✗ Not enough numeric columns for correlation")
            return
        
        corr_matrix = self.df[self.numeric_cols].corr()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
                    square=True, linewidths=1, ax=ax, cbar_kws={'shrink': 0.8})
        ax.set_title('Correlation Matrix', fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: {output_file}")
    
    def plot_boxplot(self, col, by=None, output_file='boxplot.png'):
        """Create boxplot for outlier detection"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        if by and by in self.categorical_cols:
            self.df.boxplot(column=col, by=by, ax=ax)
            ax.set_title(f'{col} by {by}', fontsize=12, fontweight='bold')
        else:
            self.df.boxplot(column=col, ax=ax)
            ax.set_title(f'Boxplot: {col}', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: {output_file}")
    
    def export_summary(self, output_file='analysis_summary.txt'):
        """Export analysis summary to text file"""
        with open(output_file, 'w') as f:
            f.write("="*60 + "\n")
            f.write("DATA ANALYSIS SUMMARY\n")
            f.write("="*60 + "\n\n")
            
            f.write(f"Dataset Shape: {self.df.shape[0]} rows, {self.df.shape[1]} columns\n\n")
            
            f.write("SUMMARY STATISTICS:\n")
            f.write(str(self.get_summary_stats()) + "\n\n")
            
            f.write("MISSING VALUES:\n")
            f.write(str(self.check_missing()) + "\n\n")
            
            f.write("COLUMN INFO:\n")
            f.write(f"Numeric: {self.numeric_cols}\n")
            f.write(f"Categorical: {self.categorical_cols}\n")
        
        print(f"✓ Saved: {output_file}")


def main():
    # Load sample data (or use your own CSV)
    print("="*60)
    print("DATA ANALYSIS PROJECT")
    print("="*60 + "\n")
    
    # Create sample dataset if doesn't exist
    if not Path('data.csv').exists():
        print("Creating sample dataset...")
        df_sample = sns.load_dataset('tips')
        df_sample.to_csv('data.csv', index=False)
        print("✓ Sample data created: data.csv\n")
    
    # Initialize analyzer
    analyzer = DataAnalyzer('data.csv')
    
    # Load and explore
    if not analyzer.load_data():
        return
    
    analyzer.analyze_columns()
    
    print("\n📊 QUICK STATS:")
    print(analyzer.get_summary_stats())
    print(f"\n{analyzer.check_missing()}\n")
    
    # Generate visualizations
    print("📈 GENERATING VISUALIZATIONS...\n")
    
    # Distribution plots for numeric columns
    for col in analyzer.numeric_cols[:2]:  # First 2 numeric columns
        analyzer.plot_distribution(col, f'{col}_distribution.png')
    
    # Categorical analysis (if exists)
    if analyzer.categorical_cols:
        analyzer.plot_categorical(analyzer.categorical_cols[0], output_file='categorical_count.png')
        if analyzer.numeric_cols:
            analyzer.plot_categorical(analyzer.categorical_cols[0], analyzer.numeric_cols[0], 
                                    output_file='categorical_avg.png')
    
    # Scatter plot (first 2 numeric columns)
    if len(analyzer.numeric_cols) >= 2:
        analyzer.plot_scatter(analyzer.numeric_cols[0], analyzer.numeric_cols[1], 
                            output_file='scatter_plot.png')
    
    # Correlation heatmap
    analyzer.plot_correlation_matrix('correlation_heatmap.png')
    
    # Boxplot for outliers
    if analyzer.numeric_cols:
        analyzer.plot_boxplot(analyzer.numeric_cols[0], output_file='boxplot.png')
    
    # Export summary
    analyzer.export_summary('analysis_summary.txt')
    
    print("\n✓ Analysis complete!")
    print("\n📁 Generated files:")
    print("   - distribution plots")
    print("   - scatter plots")
    print("   - correlation heatmap")
    print("   - boxplots")
    print("   - analysis_summary.txt")


if __name__ == '__main__':
    main()

