"""
S-1 Filing Risk Factor Extractor with Financial Metrics

This module provides a class to extract risk factor sections from S-1 IPO filings
and calculate post-IPO financial metrics using yfinance.

Requirements:
    pip install sec-api python-dotenv yfinance

Usage:
    from extract_risk_factors import S1FilingAnalyzer
    
    analyzer = S1FilingAnalyzer()
    filings_data = [
        {
            "filing_url": "https://www.sec.gov/Archives/edgar/data/...",
            "ticker": "TSLA",
            "ipo_date": "2020-06-29",
            "company_name": "Tesla, Inc."
        }
    ]
    results = analyzer.analyze_filings(filings_data)
"""

from sec_api import ExtractorApi
import os
from dotenv import load_dotenv
from datetime import datetime
from typing import List, Dict, Optional, Union
import yfinance as yf
import pandas as pd

load_dotenv()


class S1FilingAnalyzer:
    """
    Analyzes S-1 IPO filings to extract risk factors and calculate post-IPO financial metrics.
    
    Output Structure:
        analyze_filings() returns: Dict[str, Dict]
        
        {
            "Company Name": {
                "company_name": str,           # Company name (or ticker if not provided)
                "ticker": str,                 # Stock ticker symbol
                "filing_url": str,             # URL to the SEC S-1 filing
                "ipo_date": str,               # IPO date in YYYY-MM-DD format
                "risk_factors": str,           # Plaintext risk factor section (or None if error)
                "1_month_return": float | None,  # 1 month post-IPO return as percentage
                "6_month_return": float | None,  # 6 month post-IPO return as percentage
                "1_year_return": float | None,   # 1 year post-IPO return as percentage
                "volatility": float | None,      # Annualized volatility as percentage
                "error": str                     # Error message (only present if error occurred)
            },
            ...
        }
        
        Returns are calculated as percentage change from IPO price.
        Volatility is the annualized standard deviation of daily returns.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the analyzer.
        
        Args:
            api_key: SEC API key. If None, will try to get from SEC_API_KEY env variable.
        """
        self.api_key = api_key or os.getenv("SEC_API_KEY")
        if not self.api_key:
            raise ValueError("SEC_API_KEY must be provided either as parameter or environment variable")
        
        self.extractor_api = ExtractorApi(self.api_key)
    
    def extract_risk_factors(self, filing_url: str) -> str:
        """
        Extract the risk factor section from an S-1 filing.
        
        Args:
            filing_url: URL to the SEC S-1 filing
        
        Returns:
            Plaintext risk factor section
        """
        # S-1 filings typically use section "1A" for risk factors
        section_id = "1A"
        
        try:
            risk_factors_text = self.extractor_api.get_section(filing_url, section_id, "text")
            return risk_factors_text
        except Exception as e:
            # Try alternative section identifier if "1A" doesn't work
            try:
                section_id = "Risk Factors"
                risk_factors_text = self.extractor_api.get_section(filing_url, section_id, "text")
                return risk_factors_text
            except Exception:
                raise Exception(f"Failed to extract risk factors: {e}")
    
    def calculate_returns(self, ticker: str, ipo_date: Union[str, datetime]) -> Dict[str, Optional[float]]:
        """
        Calculate post-IPO returns and volatility for a given ticker.
        
        Args:
            ticker: Stock ticker symbol
            ipo_date: IPO date as string (YYYY-MM-DD) or datetime object
        
        Returns:
            Dictionary with 1_month_return, 6_month_return, 1_year_return, and volatility
        """
        # Convert IPO date to pandas Timestamp (timezone-naive)
        ipo_date = pd.Timestamp(ipo_date)
        
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period="max")
            
            if hist.empty:
                return {
                    "1_month_return": None,
                    "6_month_return": None,
                    "1_year_return": None,
                    "volatility": None
                }
            
            # Convert index to timezone-naive if it's timezone-aware
            if hist.index.tz is not None:
                hist.index = hist.index.tz_localize(None)
            
            # Filter data from IPO date onwards
            hist = hist[hist.index >= ipo_date]
            
            if len(hist) < 2:
                return {
                    "1_month_return": None,
                    "6_month_return": None,
                    "1_year_return": None,
                    "volatility": None
                }
            
            # Get IPO price (first close price)
            ipo_price = hist.iloc[0]['Close']
            
            # Calculate returns
            results = {}
            
            # 1 month return
            one_month_date = ipo_date + pd.Timedelta(days=30)
            one_month_data = hist[hist.index <= one_month_date]
            if len(one_month_data) > 0:
                one_month_price = one_month_data.iloc[-1]['Close']
                results["1_month_return"] = ((one_month_price - ipo_price) / ipo_price) * 100
            else:
                results["1_month_return"] = None
            
            # 6 month return
            six_month_date = ipo_date + pd.Timedelta(days=180)
            six_month_data = hist[hist.index <= six_month_date]
            if len(six_month_data) > 0:
                six_month_price = six_month_data.iloc[-1]['Close']
                results["6_month_return"] = ((six_month_price - ipo_price) / ipo_price) * 100
            else:
                results["6_month_return"] = None
            
            # 1 year return
            one_year_date = ipo_date + pd.Timedelta(days=365)
            one_year_data = hist[hist.index <= one_year_date]
            if len(one_year_data) > 0:
                one_year_price = one_year_data.iloc[-1]['Close']
                results["1_year_return"] = ((one_year_price - ipo_price) / ipo_price) * 100
            else:
                results["1_year_return"] = None
            
            # Calculate volatility (annualized standard deviation of daily returns)
            if len(hist) > 1:
                daily_returns = hist['Close'].pct_change().dropna()
                if len(daily_returns) > 0:
                    # Annualized volatility (assuming 252 trading days)
                    volatility = daily_returns.std() * (252 ** 0.5) * 100
                    results["volatility"] = volatility
                else:
                    results["volatility"] = None
            else:
                results["volatility"] = None
            
            return results
            
        except Exception as e:
            print(f"Error calculating returns for {ticker}: {e}")
            return {
                "1_month_return": None,
                "6_month_return": None,
                "1_year_return": None,
                "volatility": None
            }
    
    def analyze_filing(self, filing_url: str, ticker: str, ipo_date: Union[str, datetime], 
                      company_name: Optional[str] = None) -> Dict:
        """
        Analyze a single S-1 filing and return risk factors with financial metrics.
        
        Args:
            filing_url: URL to the SEC S-1 filing
            ticker: Stock ticker symbol
            ipo_date: IPO date as string (YYYY-MM-DD) or datetime object
            company_name: Optional company name (defaults to ticker if not provided)
        
        Returns:
            Dictionary with company name, risk factors, and financial metrics
        """
        key = company_name or ticker
        
        try:
            # Extract risk factors
            risk_factors = self.extract_risk_factors(filing_url)
            
            # Calculate financial metrics
            financial_metrics = self.calculate_returns(ticker, ipo_date)
            
            return {
                "company_name": key,
                "ticker": ticker,
                "filing_url": filing_url,
                "ipo_date": ipo_date if isinstance(ipo_date, str) else ipo_date.strftime("%Y-%m-%d"),
                "risk_factors": risk_factors,
                "1_month_return": financial_metrics["1_month_return"],
                "6_month_return": financial_metrics["6_month_return"],
                "1_year_return": financial_metrics["1_year_return"],
                "volatility": financial_metrics["volatility"]
            }
        except Exception as e:
            print(f"Error analyzing filing for {key}: {e}")
            return {
                "company_name": key,
                "ticker": ticker,
                "filing_url": filing_url,
                "ipo_date": ipo_date if isinstance(ipo_date, str) else ipo_date.strftime("%Y-%m-%d"),
                "risk_factors": None,
                "error": str(e),
                "1_month_return": None,
                "6_month_return": None,
                "1_year_return": None,
                "volatility": None
            }
    
    def analyze_filings(self, filings_data: List[Dict]) -> Dict[str, Dict]:
        """
        Analyze multiple S-1 filings and return results as a dictionary.
        
        Args:
            filings_data: List of dictionaries, each containing:
                - filing_url: URL to the SEC S-1 filing (required)
                - ticker: Stock ticker symbol (required)
                - ipo_date: IPO date as string YYYY-MM-DD or datetime (required)
                - company_name: Optional company name (defaults to ticker)
        
        Returns:
            Dictionary with company names as keys and analysis results as values.
            
            Output shape:
            {
                "Company Name": {
                    "company_name": str,           # Company name (or ticker)
                    "ticker": str,                 # Stock ticker symbol
                    "filing_url": str,             # SEC filing URL
                    "ipo_date": str,               # IPO date (YYYY-MM-DD)
                    "risk_factors": str | None,    # Risk factor text or None
                    "1_month_return": float | None,  # Percentage return
                    "6_month_return": float | None,  # Percentage return
                    "1_year_return": float | None,   # Percentage return
                    "volatility": float | None,      # Annualized volatility %
                    "error": str                     # Error message (if error)
                },
                ...
            }
        """
        results = {}
        
        for filing_info in filings_data:
            filing_url = filing_info.get("filing_url")
            ticker = filing_info.get("ticker")
            ipo_date = filing_info.get("ipo_date")
            company_name = filing_info.get("company_name")
            
            if not filing_url or not ticker or not ipo_date:
                print("Skipping filing: missing required fields (filing_url, ticker, ipo_date)")
                continue
            
            key = company_name or ticker
            results[key] = self.analyze_filing(filing_url, ticker, ipo_date, company_name)
        
        return results


def main():
    """Example usage of the S1FilingAnalyzer class."""
    try:
        analyzer = S1FilingAnalyzer()
        
        # Example filings data
        filings_data = [
            {
                "filing_url": "https://www.sec.gov/Archives/edgar/data/1318605/000156459021004599/tsla-10k_20201231.htm",
                "ticker": "TSLA",
                "ipo_date": "2010-06-29",
                "company_name": "Tesla, Inc."
            }
        ]
        
        results = analyzer.analyze_filings(filings_data)
        
        # Print results
        for company_name, data in results.items():
            print(f"\n{'='*80}")
            print(f"Company: {company_name} ({data['ticker']})")
            print(f"IPO Date: {data['ipo_date']}")
            print("\nFinancial Metrics:")
            print(f"  1 Month Return: {data.get('1_month_return', 'N/A'):.2f}%" if data.get('1_month_return') is not None else "  1 Month Return: N/A")
            print(f"  6 Month Return: {data.get('6_month_return', 'N/A'):.2f}%" if data.get('6_month_return') is not None else "  6 Month Return: N/A")
            print(f"  1 Year Return: {data.get('1_year_return', 'N/A'):.2f}%" if data.get('1_year_return') is not None else "  1 Year Return: N/A")
            print(f"  Volatility: {data.get('volatility', 'N/A'):.2f}%" if data.get('volatility') is not None else "  Volatility: N/A")
            if data.get('risk_factors'):
                print("\nRisk Factors (first 2000 chars):")
                print(data['risk_factors'][:2000] + "...")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
