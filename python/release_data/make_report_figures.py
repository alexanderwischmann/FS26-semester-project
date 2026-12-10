from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, MaxNLocator
import numpy as np
import re
import warnings

plt.rcParams["font.family"] = "serif"

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
OUTPUT_DIR = SCRIPT_DIR / "figures"
OPAL_STAT_PATH = DATA_DIR / "GH200_Drift-4-open-bins.stat"

COLUMN_NAMES = (
    "time_s",
    "mean_x_m", "mean_y_m", "mean_z_m",
    "rms_x_m", "rms_y_m", "rms_z_m",
    "mean_px_beta_gamma", "mean_py_beta_gamma", "mean_pz_beta_gamma",
    "rms_px_beta_gamma", "rms_py_beta_gamma", "rms_pz_beta_gamma",
)

MODEL_STYLES = {
    "single_particle": {"label": "single particle", "color": "0.35", "linestyle": (0, (8, 3))},
    "liouville": {"label": "Liouville ensemble (PIC-referenced $s$)", "color": "tab:purple", "linestyle": (0, (3, 2)), "linewidth": 2.2, "zorder": 5},
    "1d_envelope": {"label": "1D Euler envelope", "color": "tab:blue", "linestyle": "-"},
    "3d_envelope": {"label": "3D Euler envelope", "color": "tab:green", "linestyle": "-"},
    "first_order": {"label": "1st-order perturbation", "color": "tab:orange", "linestyle": "-"},
    "second_order": {"label": "2nd-order perturbation", "color": "tab:orange", "linestyle": "--"},
    "pic": {"label": "3D PIC", "color": "black", "linestyle": "-"},
    "opal": {"label": "OPALX", "color": "tab:red", "linestyle": ":"},
}


def load_series(filename):
    path = DATA_DIR / filename
    data = np.genfromtxt(path, delimiter=",", names=True)
    if data.dtype.names != COLUMN_NAMES:
        raise ValueError(f"Unexpected columns in {path}: {data.dtype.names}")
    return {name: np.atleast_1d(data[name]) for name in COLUMN_NAMES}


def load_opal_series(path=OPAL_STAT_PATH):
    column_names = []
    in_data = False
    column_definition = None
    data_rows = []
    column_pattern = re.compile(r"name\s*=\s*([^,\s]+)")

    with path.open(encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if stripped.startswith("&column"):
                column_definition = stripped
            elif column_definition is not None:
                column_definition += " " + stripped
                if stripped.startswith("&end"):
                    match = column_pattern.search(column_definition)
                    column_definition = None
                    if not match:
                        continue
                    column_names.append(match.group(1))
            elif stripped.startswith("&data"):
                in_data = True
            elif in_data and stripped and not stripped.startswith("&"):
                values = stripped.split()
                if len(values) != len(column_names):
                    continue
                try:
                    data_rows.append([float(value) for value in values])
                except ValueError:
                    continue

    if not data_rows:
        raise ValueError(f"No numeric data found in {path}")

    data = dict(zip(column_names, np.asarray(data_rows).T))
    return {
        "time_s": data["t"] * 1e-9,
        "mean_x_m": data["mean_x"],
        "mean_y_m": data["mean_y"],
        "mean_z_m": data["s"],
        "rms_x_m": data["rms_x"],
        "rms_y_m": data["rms_y"],
        "rms_z_m": data["rms_s"],
        "mean_px_beta_gamma": data["ref_px"],
        "mean_py_beta_gamma": data["ref_py"],
        "mean_pz_beta_gamma": data["ref_pz"],
        "rms_px_beta_gamma": data["rms_px"],
        "rms_py_beta_gamma": data["rms_py"],
        "rms_pz_beta_gamma": data["rms_ps"],
    }


def limit_series_to_time(series, max_time_s):
    mask = series["time_s"] <= max_time_s
    return {name: values[mask] for name, values in series.items()}


def plot_series(ax, series, style, x_key, y_key, label=True, x_scale=1.0, max_x=None):
    values = series[y_key]
    x_values = series[x_key] * x_scale
    finite = np.isfinite(x_values) & np.isfinite(values)
    if not np.any(finite):
        return
    x_values = x_values[finite]
    values = values[finite]
    order = np.argsort(x_values, kind="stable")
    x_values = x_values[order]
    values = values[order]
    keep_last_at_x = np.r_[x_values[1:] != x_values[:-1], True]
    x_values = x_values[keep_last_at_x]
    values = values[keep_last_at_x]
    if max_x is not None:
        if x_values[0] > max_x:
            return
        endpoint_value = np.interp(max_x, x_values, values)
        within_limit = x_values <= max_x
        x_values = x_values[within_limit]
        values = values[within_limit]
        if not np.isclose(x_values[-1], max_x, rtol=1e-12, atol=1e-14):
            x_values = np.append(x_values, max_x)
            values = np.append(values, endpoint_value)
        else:
            x_values[-1] = max_x
    ax.plot(
        x_values,
        values,
        color=style["color"],
        linestyle=style["linestyle"],
        linewidth=style.get("linewidth", 1.2),
        zorder=style.get("zorder", 2),
        label=style["label"] if label else None,
    )


def common_final_position(series_by_model, quantities):
    final_positions = []
    for _, series in series_by_model:
        x_values = series["centroid_s_m"]
        for quantity in quantities:
            finite = np.isfinite(x_values) & np.isfinite(series[quantity])
            if np.any(finite):
                final_positions.append(np.max(x_values[finite]))
    if not final_positions:
        raise ValueError("No finite centroid-position data available for plotting")
    return min(final_positions)


def configure_longitudinal_axes(axes):
    axes[0, 0].set_ylabel("mean $z$ [m]")
    axes[0, 1].set_ylabel(r"mean $p_z/(m_ec)$ [$\beta\gamma$]")
    axes[1, 0].set_ylabel("RMS $z$ [m]")
    axes[1, 1].set_ylabel(r"RMS $p_z/(m_ec)$ [$\beta\gamma$]")
    for row_index, row in enumerate(axes):
        for column_index, ax in enumerate(row):
            ax.xaxis.set_major_locator(MaxNLocator(8))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_major_locator(MaxNLocator(7))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.grid(True, which="major", linestyle=":", linewidth=0.6, alpha=0.8)
            ax.grid(True, which="minor", linestyle=":", linewidth=0.35, alpha=0.45)
            ax.set_xlabel("time [ns]" if (row_index, column_index) == (0, 0) else r"$s$ [m]")


def map_centroid_to_reference(series, reference_series):
    reference_time = reference_series["time_s"]
    reference_s = reference_series["mean_z_m"]
    finite_reference = np.isfinite(reference_time) & np.isfinite(reference_s)
    reference_time = reference_time[finite_reference]
    reference_s = reference_s[finite_reference]

    order = np.argsort(reference_time, kind="stable")
    reference_time = reference_time[order]
    reference_s = reference_s[order]
    # Keep the last PIC state when multiple rows share a timestamp.
    keep_last_at_time = np.r_[reference_time[1:] != reference_time[:-1], True]
    reference_time = reference_time[keep_last_at_time]
    reference_s = reference_s[keep_last_at_time]

    target_time = series["time_s"]
    finite_target = np.isfinite(target_time)
    centroid_s = np.full_like(target_time, np.nan, dtype=float)
    in_reference_range = finite_target & (target_time >= reference_time[0]) & (target_time <= reference_time[-1])
    outside_count = np.count_nonzero(finite_target & ~in_reference_range)
    if outside_count:
        warnings.warn(
            f"Skipping {outside_count} Liouville sample(s) outside the PIC centroid time range; "
            "no centroid-position extrapolation was performed.",
            RuntimeWarning,
        )
    centroid_s[in_reference_range] = np.interp(
        target_time[in_reference_range],
        reference_time,
        reference_s,
    )
    return centroid_s


def save_figure(fig, stem):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def make_longitudinal_figure(series_by_model, filename, stem, final_position):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5))
    quantities = (
        ("mean_z_m", axes[0, 0], "time_s", 1e9),
        ("mean_pz_beta_gamma", axes[0, 1], "centroid_s_m", 1.0),
        ("rms_z_m", axes[1, 0], "centroid_s_m", 1.0),
        ("rms_pz_beta_gamma", axes[1, 1], "centroid_s_m", 1.0),
    )
    # Draw PIC first so analytic curves, especially Liouville, remain visible.
    ordered_series = sorted(
        series_by_model,
        key=lambda item: 0 if item[0] == "pic" else 1,
    )
    for model_name, series in ordered_series:
        style = MODEL_STYLES[model_name]
        for index, (quantity, ax, x_key, x_scale) in enumerate(quantities):
            plot_series(
                ax,
                series,
                style,
                x_key,
                quantity,
                label=index == 0,
                x_scale=x_scale,
                max_x=final_position if x_key == "centroid_s_m" else None,
            )
    configure_longitudinal_axes(axes)
    legend_handles = [
        Line2D(
            [], [],
            color=MODEL_STYLES[model_name]["color"],
            linestyle=MODEL_STYLES[model_name]["linestyle"],
            linewidth=MODEL_STYLES[model_name].get("linewidth", 1.2),
            label=MODEL_STYLES[model_name]["label"],
        )
        for model_name, _ in series_by_model
    ]
    axes[0, 0].legend(handles=legend_handles, frameon=False, loc="best")
    fig.tight_layout()
    save_figure(fig, stem)


def make_transverse_figure(series_by_model, final_position):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    quantities = (("rms_x_m", axes[0]), ("rms_px_beta_gamma", axes[1]))
    for model_name, series in series_by_model:
        style = MODEL_STYLES[model_name]
        for index, (quantity, ax) in enumerate(quantities):
            plot_series(ax, series, style, "centroid_s_m", quantity, label=index == 0, max_x=final_position)
    axes[0].set_ylabel("RMS $x$ [m]")
    axes[1].set_ylabel(r"RMS $p_x/(m_ec)$ [$\beta\gamma$]")
    for ax in axes:
        ax.xaxis.set_major_locator(MaxNLocator(8))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_major_locator(MaxNLocator(7))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.set_xlabel(r"$s$ [m]")
        ax.grid(True, which="major", linestyle=":", linewidth=0.6, alpha=0.8)
        ax.grid(True, which="minor", linestyle=":", linewidth=0.35, alpha=0.45)
    axes[0].legend(frameon=False, loc="best")
    fig.tight_layout()
    save_figure(fig, "simple_transverse_rms")


def main():
    complex_pic = load_series("complex_3d_pic.csv")
    opal = limit_series_to_time(load_opal_series(), complex_pic["time_s"][-1])
    complex_single_particle = load_series("complex_single_particle.csv")
    complex_liouville = load_series("complex_liouville.csv")
    complex_liouville["centroid_s_m"] = map_centroid_to_reference(complex_liouville, complex_pic)
    complex_single_particle["centroid_s_m"] = complex_single_particle["mean_z_m"]
    complex_pic["centroid_s_m"] = complex_pic["mean_z_m"]
    opal["centroid_s_m"] = opal["mean_z_m"]
    complex_series = [
        ("single_particle", complex_single_particle),
        ("liouville", complex_liouville),
        ("1d_envelope", load_series("complex_1d_envelope.csv")),
        ("pic", complex_pic),
        ("opal", opal),
    ]
    for _, series in complex_series:
        if "centroid_s_m" not in series:
            series["centroid_s_m"] = series["mean_z_m"]

    simple_series = [
        ("1d_envelope", load_series("simple_1d_envelope.csv")),
        ("3d_envelope", load_series("simple_3d_envelope.csv")),
        ("first_order", load_series("simple_1st_order_perturbation.csv")),
        ("second_order", load_series("simple_2nd_order_perturbation.csv")),
        ("pic", load_series("simple_3d_pic.csv")),
    ]
    for _, series in simple_series:
        series["centroid_s_m"] = series["mean_z_m"]

    complex_final_position = common_final_position(
        complex_series,
        ("mean_pz_beta_gamma", "rms_z_m", "rms_pz_beta_gamma"),
    )
    simple_final_position = common_final_position(
        simple_series,
        ("mean_pz_beta_gamma", "rms_z_m", "rms_pz_beta_gamma", "rms_x_m", "rms_px_beta_gamma"),
    )

    make_longitudinal_figure(complex_series, "complex_moments.csv", "complex_longitudinal_rms", complex_final_position)
    make_longitudinal_figure(simple_series, "simple_moments.csv", "simple_longitudinal_rms", simple_final_position)
    make_transverse_figure(
        [
            simple_series[1],
            simple_series[2],
            simple_series[3],
            simple_series[4],
        ],
        simple_final_position,
    )


if __name__ == "__main__":
    main()
