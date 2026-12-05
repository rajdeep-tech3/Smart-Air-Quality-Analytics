"""Run the whole workflow from the command line.

Usage:
    python run_pipeline.py                      # uses the bundled SYNTHETIC demo data
    python run_pipeline.py --input data/raw/my_dataset.csv

Steps: load -> clean -> save processed data -> build features -> train and compare
models -> save the best model -> write figures, EDA findings and result tables.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # draw charts to files, no window needed
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import visualization as viz  # noqa: E402
from src.data_cleaning import clean_dataset, save_processed  # noqa: E402
from src.data_loader import (RAW_DIR, SYNTHETIC_LABEL, generate_synthetic_sample,  # noqa: E402
                             is_synthetic, load_csv, load_sample_data, SAMPLE_PATH)
from src.eda import answer_eda_questions  # noqa: E402
from src.feature_engineering import build_feature_table  # noqa: E402
from src.model_training import (get_feature_importance, save_model_bundle,  # noqa: E402
                                save_results, train_and_compare)


def main():
    parser = argparse.ArgumentParser(description="Train the air-quality models and create reports.")
    parser.add_argument("--input", help="CSV file to use (default: bundled synthetic sample)")
    parser.add_argument("--regenerate-sample", action="store_true", help="re-create the synthetic sample CSV")
    args = parser.parse_args()

    if args.regenerate_sample or (not args.input and not SAMPLE_PATH.exists()):
        generate_synthetic_sample()
        print(f"Synthetic sample written to {SAMPLE_PATH}")

    if args.input:
        raw, report = load_csv(args.input)
    else:
        raw, report = load_sample_data()
    for warning in report["warnings"]:
        print("Warning:", warning)

    synthetic = is_synthetic(raw)
    footnote = f"{SYNTHETIC_LABEL} - not real measurements" if synthetic else None
    if synthetic:
        print(f"NOTE: using {SYNTHETIC_LABEL}. Results below do NOT describe real air quality.")

    cleaned, clean_report = clean_dataset(raw)
    print("Cleaning report:", clean_report)
    print("Saved:", save_processed(cleaned))

    table = build_feature_table(cleaned)
    save_processed(table, "model_features.csv")
    outcome = train_and_compare(table)
    print(outcome["results_table"].round(3).to_string(index=False))
    print(f"Best model: {outcome['best_model_name']} (beats baseline: {outcome['beats_baseline']})")
    print("Model saved to:", save_model_bundle(outcome, data_label="synthetic" if synthetic else "user dataset"))
    save_results(outcome)

    # Figures for reports/figures
    importance = get_feature_importance(outcome["pipelines"][outcome["best_model_name"]])
    first_city = sorted(cleaned["city"].unique())[0]
    charts = {
        "city_average_pm25.png": viz.plot_city_bar(cleaned, "pm25"),
        "pm25_histogram.png": viz.plot_histogram(cleaned, "pm25"),
        "pm25_boxplot_by_city.png": viz.plot_boxplot_by_city(cleaned, "pm25"),
        "pm25_monthly_trend.png": viz.plot_monthly_trend(cleaned, "pm25"),
        "pm25_seasonal_boxplot.png": viz.plot_seasonal_boxplot(cleaned, "pm25"),
        "correlation_heatmap.png": viz.plot_correlation_heatmap(cleaned),
        f"pm25_timeseries_{first_city}.png": viz.plot_timeseries(cleaned, first_city, "pm25"),
        "actual_vs_predicted.png": viz.plot_actual_vs_predicted(outcome["test_predictions"]),
        "residuals.png": viz.plot_residuals(outcome["test_predictions"]),
        "model_comparison.png": viz.plot_model_comparison(outcome["results_table"]),
        "feature_importance.png": viz.plot_feature_importance(importance),
    }
    for weather in ("temperature", "humidity", "wind_speed"):
        if weather in cleaned.columns and cleaned[weather].notna().any():
            charts[f"pm25_vs_{weather}.png"] = viz.plot_scatter_trend(cleaned, weather)
    for filename, figure in charts.items():
        viz.save_figure(figure, filename, footnote)
    print(f"Saved {len(charts)} figures to reports/figures/")

    # EDA findings as a Markdown file
    lines = ["# EDA findings", ""]
    if synthetic:
        lines += [f"> **{SYNTHETIC_LABEL}** - these answers describe random demo numbers, not real air quality.", ""]
    for item in answer_eda_questions(cleaned):
        lines += [f"**{item['question']}**", "", item["answer"], ""]
    Path("reports").mkdir(exist_ok=True)
    Path("reports/eda_findings.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote reports/eda_findings.md")
    print("Done. Start the dashboard with:  streamlit run app.py")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        print(f"\nERROR: {error}")
        sys.exit(1)
