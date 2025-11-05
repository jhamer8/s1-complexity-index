"""
Main analysis script for S-1 filing complexity and financial metrics correlation.

This script orchestrates:
1. Risk factor extraction and financial metric calculation (S1FilingAnalyzer)
2. Complexity index calculation (CICalculator)
3. Correlation analysis between complexity metrics and financial performance
"""

import json
import numpy as np
import pandas as pd
from typing import List, Dict, Optional
from extract_risk_factors import S1FilingAnalyzer
from calc_ci_score import CICalculator


class FilingAnalysisOrchestrator:
    """
    Orchestrates the analysis of S-1 filings by combining risk factor extraction,
    financial metrics calculation, and complexity index computation.
    """
    
    def __init__(self, sec_api_key: Optional[str] = None, alpha: float = 10.0, jargon_threshold: float = 0.3):
        """
        Initialize the orchestrator.
        
        Args:
            sec_api_key: SEC API key (optional, will use env var if not provided)
            alpha: Weight factor for jargon density in CI calculation
            jargon_threshold: Threshold for jargon detection
        """
        self.analyzer = S1FilingAnalyzer(api_key=sec_api_key)
        self.alpha = alpha
        self.jargon_threshold = jargon_threshold
        self.results = {}
    
    def analyze_filings(self, filings_data: List[Dict]) -> Dict[str, Dict]:
        """
        Analyze multiple filings and compute both financial metrics and complexity indices.
        
        Args:
            filings_data: List of dictionaries, each containing:
                - filing_url: URL to the SEC S-1 filing (required)
                - ticker: Stock ticker symbol (required)
                - ipo_date: IPO date as string YYYY-MM-DD (required)
                - company_name: Optional company name (defaults to ticker)
        
        Returns:
            Dictionary with company names as keys and complete analysis results
        """
        print("=" * 80)
        print("FILING ANALYSIS ORCHESTRATOR")
        print("=" * 80)
        print(f"\nAnalyzing {len(filings_data)} filing(s)...\n")
        
        # Step 1: Extract risk factors and calculate financial metrics
        print("Step 1: Extracting risk factors and calculating financial metrics...")
        filing_results = self.analyzer.analyze_filings(filings_data)
        
        # Step 2: Calculate complexity metrics for each filing
        print("\nStep 2: Calculating complexity metrics...")
        self.results = {}
        
        for company_name, filing_data in filing_results.items():
            print(f"\n  Processing: {company_name}")
            
            risk_factors = filing_data.get('risk_factors')
            
            if not risk_factors:
                print(f"    ⚠️  No risk factors found for {company_name}")
                self.results[company_name] = {
                    **filing_data,
                    "fog_score": None,
                    "jargon_density": None,
                    "ci_score": None,
                    "alpha": self.alpha
                }
                continue
            
            # Calculate complexity metrics
            calculator = CICalculator(risk_factors)
            
            print("    - Calculating Gunning Fog Score...")
            fog_score = calculator.calculate_fog_score()
            
            print("    - Calculating Jargon Density (this may take a few minutes)...")
            jargon_density = calculator.calculate_jargon_density(threshold=self.jargon_threshold)
            
            print("    - Calculating Complexity Index...")
            ci_result = calculator.calculate_ci_score(alpha=self.alpha, jargon_threshold=self.jargon_threshold)
            
            # Combine all results
            self.results[company_name] = {
                **filing_data,
                "fog_score": fog_score,
                "jargon_density": jargon_density,
                "ci_score": ci_result['ci_score'],
                "alpha": self.alpha
            }
        
        return self.results
    
    def get_results_dataframe(self) -> pd.DataFrame:
        """
        Convert results to a pandas DataFrame for easier analysis.
        
        Returns:
            DataFrame with one row per company and all metrics as columns
        """
        if not self.results:
            return pd.DataFrame()
        
        rows = []
        for company_name, data in self.results.items():
            row = {
                "company_name": company_name,
                "ticker": data.get('ticker'),
                "ipo_date": data.get('ipo_date'),
                "fog_score": data.get('fog_score'),
                "jargon_density": data.get('jargon_density'),
                "ci_score": data.get('ci_score'),
                "1_month_return": data.get('1_month_return'),
                "6_month_return": data.get('6_month_return'),
                "1_year_return": data.get('1_year_return'),
                "volatility": data.get('volatility')
            }
            rows.append(row)
        
        return pd.DataFrame(rows)
    
    def analyze_correlations(self) -> Dict[str, float]:
        """
        Analyze correlations between complexity metrics and financial performance.
        
        Returns:
            Dictionary with correlation coefficients for each metric pair
        """
        df = self.get_results_dataframe()
        
        if df.empty or len(df) < 2:
            print("⚠️  Not enough data for correlation analysis (need at least 2 filings)")
            return {}
        
        # Filter out rows with missing values for correlation
        numeric_cols = ['ci_score', 'fog_score', 'jargon_density', 
                       '1_month_return', '6_month_return', '1_year_return', 'volatility']
        df_numeric = df[numeric_cols].dropna()
        
        if len(df_numeric) < 2:
            print("⚠️  Not enough complete data for correlation analysis")
            return {}
        
        correlations = {}
        
        # Complexity metrics
        complexity_metrics = ['ci_score', 'fog_score', 'jargon_density']
        # Financial metrics
        financial_metrics = ['1_month_return', '6_month_return', '1_year_return', 'volatility']
        
        # Calculate correlations
        for comp_metric in complexity_metrics:
            for fin_metric in financial_metrics:
                if comp_metric in df_numeric.columns and fin_metric in df_numeric.columns:
                    corr = df_numeric[comp_metric].corr(df_numeric[fin_metric])
                    if not np.isnan(corr):
                        key = f"{comp_metric}_vs_{fin_metric}"
                        correlations[key] = float(corr)
        
        return correlations
    
    def print_summary(self):
        """Print a formatted summary of all results."""
        print("\n" + "=" * 80)
        print("ANALYSIS SUMMARY")
        print("=" * 80 + "\n")
        
        for company_name, data in self.results.items():
            print(f"Company: {company_name} ({data.get('ticker', 'N/A')})")
            print(f"  IPO Date: {data.get('ipo_date', 'N/A')}")
            print(f"  CI Score: {data.get('ci_score', 'N/A'):.2f}" if data.get('ci_score') is not None else "  CI Score: N/A")
            print(f"  Fog Score: {data.get('fog_score', 'N/A'):.2f}" if data.get('fog_score') is not None else "  Fog Score: N/A")
            print(f"  Jargon Density: {data.get('jargon_density', 'N/A'):.4f}" if data.get('jargon_density') is not None else "  Jargon Density: N/A")
            
            print("  Financial Metrics:")
            for metric in ['1_month_return', '6_month_return', '1_year_return', 'volatility']:
                value = data.get(metric)
                metric_name = metric.replace('_', ' ').title()
                if value is not None:
                    print(f"    {metric_name}: {value:.2f}%")
                else:
                    print(f"    {metric_name}: N/A")
            print()
    
    def print_correlation_analysis(self):
        """Print correlation analysis results."""
        correlations = self.analyze_correlations()
        
        if not correlations:
            return
        
        print("\n" + "=" * 80)
        print("CORRELATION ANALYSIS")
        print("=" * 80 + "\n")
        print("Correlations between Complexity Metrics and Financial Performance:\n")
        
        # Group by complexity metric
        complexity_metrics = ['ci_score', 'fog_score', 'jargon_density']
        
        for comp_metric in complexity_metrics:
            print(f"{comp_metric.replace('_', ' ').title()}:")
            for key, corr in correlations.items():
                if key.startswith(comp_metric):
                    fin_metric = key.split('_vs_')[1]
                    fin_metric_name = fin_metric.replace('_', ' ').title()
                    print(f"  vs {fin_metric_name}: {corr:.4f}")
            print()
        
        # Summary interpretation
        print("Interpretation:")
        print("  - Correlation close to +1.0: Strong positive relationship")
        print("  - Correlation close to -1.0: Strong negative relationship")
        print("  - Correlation close to 0.0: Weak or no relationship")
        print()
    
    def save_results(self, filename: str = "analysis_results.json"):
        """Save results to JSON file."""
        with open(filename, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"Results saved to {filename}")


def main():
    """Main execution function."""
    # Example filings data - replace with your actual filings
    filings_data = [
        {
            "filing_url": "https://www.sec.gov/Archives/edgar/data/1318605/000156459021004599/tsla-10k_20201231.htm",
            "ticker": "TSLA",
            "ipo_date": "2010-06-29",
            "company_name": "Tesla, Inc."
        }
        # Add more filings here for correlation analysis
        # {
        #     "filing_url": "...",
        #     "ticker": "...",
        #     "ipo_date": "...",
        #     "company_name": "..."
        # },
    ]
    
    # Initialize orchestrator
    orchestrator = FilingAnalysisOrchestrator(alpha=10.0, jargon_threshold=0.3)
    
    # Analyze filings
    results = orchestrator.analyze_filings(filings_data)
    
    # Print summary
    orchestrator.print_summary()
    
    # Print correlation analysis (if multiple filings)
    orchestrator.print_correlation_analysis()
    
    # Save results
    orchestrator.save_results()
    
    # Display DataFrame
    df = orchestrator.get_results_dataframe()
    if not df.empty:
        print("\n" + "=" * 80)
        print("DATA SUMMARY (DataFrame)")
        print("=" * 80 + "\n")
        print(df.to_string())
    
    # JSON output
    print("\n" + "=" * 80)
    print("JSON OUTPUT")
    print("=" * 80 + "\n")
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()

