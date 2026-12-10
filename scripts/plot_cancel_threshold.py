import json

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

SWEEP_PATH = (
    ROOT / "reports" /
    "partB_cancel_threshold_sweep.csv"
)

THRESHOLD_PATH = (
    ROOT / "models" / "cancel_threshold.json"
)

PLOT_PATH = (
    ROOT / "reports" /
    "partB_cancel_threshold_cost.svg"
)


def main():

    results = pd.read_csv(SWEEP_PATH)

    config = json.loads(
        THRESHOLD_PATH.read_text()
    )

    selected = config["threshold"]

    assert len(results) == 91

    width = 1000
    height = 600

    left = 100
    right = 950

    top = 80
    bottom = 500

    y_min = 5000
    y_max = 8500

    def x_position(threshold):

        return left + (
            (threshold - 0.05) / 0.90
        ) * (right - left)

    def y_position(cost):

        return bottom - (
            (cost - y_min) /
            (y_max - y_min)
        ) * (bottom - top)

    assert results["cost_per_1000"].between(
        y_min, y_max
    ).all()

    points = " ".join(
        f"{x_position(row.threshold):.2f},"
        f"{y_position(row.cost_per_1000):.2f}"
        for row in results.itertuples()
    )

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',

        '<rect width="100%" height="100%" fill="white"/>',

        '<g font-family="Arial, sans-serif" fill="#222">',

        '<text x="500" y="35" text-anchor="middle" '
        'font-size="24" font-weight="bold">'
        'Cancellation Threshold vs Business Cost'
        '</text>',

        '<text x="500" y="60" text-anchor="middle" '
        'font-size="14">'
        'Training out-of-fold predictions only'
        '</text>'
    ]

    for cost in range(5000, 8501, 500):

        y = y_position(cost)

        elements.append(
            f'<line x1="{left}" y1="{y}" '
            f'x2="{right}" y2="{y}" stroke="#ddd"/>'
        )

        elements.append(
            f'<text x="90" y="{y + 5}" '
            f'text-anchor="end" font-size="13">'
            f'{cost}</text>'
        )

    for threshold in [
        0.05, 0.10, 0.25, 0.50, 0.75, 0.95
    ]:

        x = x_position(threshold)

        elements.append(
            f'<text x="{x}" y="525" '
            f'text-anchor="middle" font-size="13">'
            f'{threshold:.2f}</text>'
        )

    elements.append(
        f'<path d="M{left} {top} V{bottom} H{right}" '
        'stroke="#333" fill="none"/>'
    )

    elements.append(
        f'<polyline points="{points}" '
        'fill="none" stroke="#2563eb" '
        'stroke-width="3"/>'
    )

    for threshold, color in [
        (selected, "#15803d"),
        (0.50, "#b45309")
    ]:

        row = results.loc[
            results["threshold"] == threshold
        ].iloc[0]

        x = x_position(threshold)
        y = y_position(row["cost_per_1000"])

        elements.append(
            f'<line x1="{x}" y1="{y}" '
            f'x2="{x}" y2="{bottom}" '
            f'stroke="{color}" stroke-dasharray="5 4"/>'
        )

        elements.append(
            f'<circle cx="{x}" cy="{y}" r="6" '
            f'fill="{color}"/>'
        )

        elements.append(
            f'<text x="{x + 12}" y="{y - 18}" '
            f'font-size="14" fill="{color}">'
            f't={threshold:.2f}: '
            f'INR {row["cost_per_1000"]:,.2f}'
            '</text>'
        )

    elements.extend([
        '<text x="525" y="565" text-anchor="middle" '
        'font-size="16">Classification threshold</text>',

        '<text x="25" y="290" text-anchor="middle" '
        'font-size="16" transform="rotate(-90 25 290)">'
        'Cost per 1000 orders (INR)</text>',

        '</g>',
        '</svg>'
    ])

    PLOT_PATH.write_text(
        "\n".join(elements) + "\n",
        encoding="utf-8"
    )

    print("Business cost plot saved:")
    print(PLOT_PATH)


if __name__ == "__main__":

    main()