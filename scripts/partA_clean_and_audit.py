from src.cleaning import main as run_cleaning
from src.analysis import main as run_analysis
from src.statistical_tests import main as run_statistics
from src.reporting import generate_audit_report


def main():

    print("=" * 70)
    print("PART A - DATA FOUNDATION AND STATISTICAL AUDIT")
    print("=" * 70)

    print("\n[A2-A4] Data cleaning and preprocessing\n")
    cleaning_results = run_cleaning()

    print("\n[A5-A7] Data analysis and verification\n")
    analysis_results = run_analysis()

    print("\n[A8] Statistical hypothesis testing\n")
    statistical_results = run_statistics()

    print("\nResults collected successfully:")
    print("Cleaning:", len(cleaning_results), "entries")
    print("Analysis:", len(analysis_results), "entries")
    print("Statistics:", len(statistical_results), "entries")

    print("\nGenerating Part A audit report...")

    report_path = generate_audit_report(
        cleaning_results,
        analysis_results,
        statistical_results
    )

    print("Audit report saved to:", report_path)

    print("\n" + "=" * 70)
    print("PART A COMPUTATIONAL PIPELINE COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()