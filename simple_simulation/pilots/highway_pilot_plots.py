"""
Plots of the values that the HighwayPilot monitors, see HighwayPilot.plot_monitoring().
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def save_monitor_plots(
    values: dict[str, np.ndarray], directory: Path, name: str
) -> None:
    plots = {
        "ref_line": _plot_reference,
        "thw": _plot_longitudinal_control,
        "cross_track_error": _plot_cross_track_error,
        "heading": _plot_heading,
    }
    for plot_name, plot in plots.items():
        figure = plot(values)
        figure.tight_layout()
        figure.savefig(directory / f"{name}_{plot_name}.png")
        plt.close(figure)


def _plot_reference(values: dict[str, np.ndarray]) -> Figure:
    figure, axs = plt.subplots(3, figsize=(9, 12))
    figure.suptitle("Reference")

    ax = axs[0]
    ax.plot(values["ref_x"], values["ref_y"], "r--", label="Ref line in cart. cs")
    _finish(ax, title="Trajectory", xlabel="x in m", ylabel="y in m")

    ax = axs[1]
    ax.plot(values["ref_velocity"], "r--", label="Target velocity")
    _add_second_scale(ax, 3.6 * values["ref_velocity"], "km/h")
    _finish(ax, title="Velocity", xlabel="Timestep", ylabel="m/s")

    ax = axs[2]
    ax.plot(values["ref_theta"], "r--", label="Theta of ref_line")
    _add_second_scale(ax, np.rad2deg(values["ref_theta"]), "deg")
    _finish(ax, title="Heading", xlabel="Timestep", ylabel="rad")

    return figure


def _plot_longitudinal_control(values: dict[str, np.ndarray]) -> Figure:
    figure, axs = plt.subplots(6, figsize=(9, 12))
    active = values["timegap_control_active"]

    ax = axs[0]
    ax.plot(values["thw"], "c--", label="actual THW")
    ax.plot(np.where(active, values["thw"], np.nan), "b-", label="masked THW")
    ax.plot(values["min_timegap"], "r--", label="Target THW")
    _finish(ax, title="THW", ylabel="s")

    ax = axs[1]
    ax.plot(values["ego_v"], "c-", label="v")
    ax.plot(np.where(active, values["ego_v"], np.nan), "b-", label="v (thw ctrl)")
    ax.plot(values["ref_velocity"], "r--", label="ref_velocity")
    ax.plot(values["lead_v"], "g--", label="lead_v")
    _finish(ax, title="Velocity", ylabel="m/s")

    ax = axs[2]
    ax.plot(active, "b-", label="Timegap control active")
    ax.plot(2 * values["aeb_active"].astype(int), "g-", label="AEB active")
    _finish(ax)

    ax = axs[3]
    ax.plot(np.where(active, values["dthw"], 0.0), "r-", label="thw error in s")
    _finish(ax, title="THW Error", ylabel="s")

    ax = axs[4]
    ax.plot(np.where(active, 0.0, values["dv"]), "m-", label="v error")
    _finish(ax, title="V Error", ylabel="m/s")

    ax = axs[5]
    ax.plot(values["a"], "r-", label="a")
    ax.plot(np.where(active, values["a"], np.nan), "b-", label="masked_a")
    _finish(ax, xlabel="Timestep", ylabel="m/s^2")

    return figure


def _plot_cross_track_error(values: dict[str, np.ndarray]) -> Figure:
    figure, axs = plt.subplots(3, figsize=(9, 12))

    ax = axs[0]
    ax.plot(values["ref_x"], values["ref_y"], "r--", label="ref_line")
    ax.plot(values["ego_x"], values["ego_y"], "b-", label="Trajectory in cart. cs")
    _finish(ax, title="Position", xlabel="x in m", ylabel="y in m")

    ax = axs[1]
    ax.plot(values["ego_x"], values["cte"], "r-", label="Cross track error")
    _finish(ax, xlabel="x in m", ylabel="m")

    ax = axs[2]
    ax.plot(values["cte"], "r-", label="Cross track error")
    _finish(ax, xlabel="Timestep", ylabel="m")

    return figure


def _plot_heading(values: dict[str, np.ndarray]) -> Figure:
    figure, axs = plt.subplots(4, figsize=(9, 14))

    ax = axs[0]
    ax.plot(values["ref_theta"], "r--", label="Ref Theta")
    ax.plot(values["ego_theta"], "b-", label="Theta")
    _add_second_scale(ax, np.rad2deg(values["ref_theta"]), "deg")
    _finish(ax, title="Heading", xlabel="Timestep", ylabel="rad")

    for ax, name, line, label, title, unit in (
        (axs[1], "dtheta", "r-", "Theta error", "Theta error", "rad"),
        (axs[2], "ego_delta", "b-", "delta", "Delta", "rad"),
        (axs[3], "delta_v", "r-", "delta_v", "Delta_v", "rad/s"),
    ):
        ax.plot(values[name], line, label=label)
        _add_second_scale(ax, np.rad2deg(values[name]), unit.replace("rad", "deg"))
        _finish(ax, title=title, xlabel="Timestep", ylabel=unit)

    return figure


def _add_second_scale(ax: Axes, values: np.ndarray, label: str) -> None:
    ax_twin = ax.twinx()
    ax_twin.plot(values, alpha=0.0)
    ax_twin.set(ylabel=label)


def _finish(ax: Axes, **labels: str) -> None:
    ax.set(**labels)
    ax.legend()
    ax.grid()
