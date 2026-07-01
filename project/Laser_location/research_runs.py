from __future__ import annotations

"""
research_runs.py

Файл для автоматизации исследования параметров проекта Laser_location.

Как использовать:
1. Положить этот файл в корень проекта Laser_location рядом с main.py и gui_app.py.
2. Убедиться, что установлен Python 3 и библиотеки проекта:
       pip install numpy matplotlib
3. Запустить:
       python research_runs.py

Что делает скрипт:
- читает базовую конфигурацию из configs/default_config.json;
- фиксирует основные параметры базового запуска;
- выполняет серию экспериментов, меняя по одному параметру;
- сохраняет сводную таблицу в outputs/research/research_summary.csv;
- сохраняет подробные результаты каждого запуска в отдельные подпапки.
"""

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from simulation.config import SimulationConfig
from simulation.runner import export_results, run_simulation


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default_config.json"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "research"


# Основные параметры, которые нужно зафиксировать в отчёте
REPORT_PARAMETERS = [
    "L_min",
    "L_max",
    "dL",
    "N",
    "M",
    "theta_0",
    "d_target",
    "sigma_w_value",
    "sigma_w_slope",
    "sigma_A",
    "T",
    "p_required",
]


@dataclass(frozen=True)
class Experiment:
    """Описание одного эксперимента."""

    name: str
    changed_parameter: str
    changed_value: Any
    description: str
    overrides: dict[str, Any]


def make_experiments(base_config: SimulationConfig) -> list[Experiment]:
    """
    Формирует план исследования.

    Каждый эксперимент меняет только один параметр относительно базовой
    конфигурации. Так удобнее анализировать влияние каждого фактора отдельно.
    """

    return [
        Experiment(
            name="01_base",
            changed_parameter="none",
            changed_value="base",
            description="Базовый запуск с параметрами из configs/default_config.json",
            overrides={},
        ),
        Experiment(
            name="02_sigma_w_value_low",
            changed_parameter="sigma_w_value",
            changed_value=base_config.sigma_w_value * 0.5,
            description="Уменьшенное начальное блуждание луча",
            overrides={"sigma_w_value": base_config.sigma_w_value * 0.5},
        ),
        Experiment(
            name="03_sigma_w_value_high",
            changed_parameter="sigma_w_value",
            changed_value=base_config.sigma_w_value * 2.0,
            description="Увеличенное начальное блуждание луча",
            overrides={"sigma_w_value": base_config.sigma_w_value * 2.0},
        ),
        Experiment(
            name="04_sigma_w_slope_low",
            changed_parameter="sigma_w_slope",
            changed_value=base_config.sigma_w_slope * 0.5,
            description="Меньший рост блуждания луча с расстоянием",
            overrides={"sigma_w_slope": base_config.sigma_w_slope * 0.5},
        ),
        Experiment(
            name="05_sigma_w_slope_high",
            changed_parameter="sigma_w_slope",
            changed_value=base_config.sigma_w_slope * 2.0,
            description="Больший рост блуждания луча с расстоянием",
            overrides={"sigma_w_slope": base_config.sigma_w_slope * 2.0},
        ),
        Experiment(
            name="06_sigma_A_low",
            changed_parameter="sigma_A",
            changed_value=base_config.sigma_A * 0.5,
            description="Уменьшенный амплитудный шум",
            overrides={"sigma_A": base_config.sigma_A * 0.5},
        ),
        Experiment(
            name="07_sigma_A_high",
            changed_parameter="sigma_A",
            changed_value=base_config.sigma_A * 2.0,
            description="Увеличенный амплитудный шум",
            overrides={"sigma_A": base_config.sigma_A * 2.0},
        ),
        Experiment(
            name="08_T_low",
            changed_parameter="T",
            changed_value=base_config.T * 0.9,
            description="Пониженный порог обнаружения",
            overrides={"T": base_config.T * 0.9},
        ),
        Experiment(
            name="09_T_high",
            changed_parameter="T",
            changed_value=base_config.T * 1.1,
            description="Повышенный порог обнаружения",
            overrides={"T": base_config.T * 1.1},
        ),
        Experiment(
            name="10_p_required_low",
            changed_parameter="p_required",
            changed_value=max(0.0, base_config.p_required - 0.05),
            description="Менее строгое требование к вероятности успешной работы",
            overrides={"p_required": max(0.0, base_config.p_required - 0.05)},
        ),
        Experiment(
            name="11_p_required_high",
            changed_parameter="p_required",
            changed_value=min(1.0, base_config.p_required + 0.03),
            description="Более строгое требование к вероятности успешной работы",
            overrides={"p_required": min(1.0, base_config.p_required + 0.03)},
        ),
        Experiment(
            name="12_dL_finer",
            changed_parameter="dL",
            changed_value=max(base_config.dL / 2.0, 1.0),
            description="Более мелкий шаг по расстоянию для уточнения результата",
            overrides={"dL": max(base_config.dL / 2.0, 1.0)},
        ),
    ]


def save_base_parameters(config: SimulationConfig, output_dir: Path) -> None:
    """Сохраняет основные параметры базового запуска для отчёта."""

    output_dir.mkdir(parents=True, exist_ok=True)
    config_dict = config.to_dict()

    rows = [
        {
            "parameter": parameter,
            "value": config_dict[parameter],
        }
        for parameter in REPORT_PARAMETERS
    ]

    csv_path = output_dir / "base_parameters_for_report.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["parameter", "value"])
        writer.writeheader()
        writer.writerows(rows)

    json_path = output_dir / "base_parameters_for_report.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {key: config_dict[key] for key in REPORT_PARAMETERS},
            handle,
            indent=2,
            ensure_ascii=False,
        )


def run_one_experiment(
    base_config: SimulationConfig,
    experiment: Experiment,
    output_root: Path,
) -> dict[str, Any]:
    """Запускает один эксперимент и возвращает строку для сводной таблицы."""

    config = base_config.merge(experiment.overrides)
    results = run_simulation(config)

    experiment_dir = output_root / experiment.name
    experiment_dir.mkdir(parents=True, exist_ok=True)

    artifacts = export_results(
        results=results,
        config=config,
        output_dir=experiment_dir,
        save_plots=True,
    )

    description_path = experiment_dir / "experiment_description.json"
    with description_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "name": experiment.name,
                "changed_parameter": experiment.changed_parameter,
                "changed_value": experiment.changed_value,
                "description": experiment.description,
                "overrides": experiment.overrides,
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )

    return {
        "experiment": experiment.name,
        "description": experiment.description,
        "changed_parameter": experiment.changed_parameter,
        "changed_value": experiment.changed_value,
        "max_geometric_distance_m": results.max_geometric_distance,
        "operating_distance_m": results.operating_distance,
        "L_min": config.L_min,
        "L_max": config.L_max,
        "dL": config.dL,
        "N": config.N,
        "M": config.M,
        "theta_0": config.theta_0,
        "d_target": config.d_target,
        "sigma_w_value": config.sigma_w_value,
        "sigma_w_slope": config.sigma_w_slope,
        "sigma_A": config.sigma_A,
        "T": config.T,
        "p_required": config.p_required,
        "results_csv": str(artifacts.get("results_csv", "")),
        "used_config_json": str(artifacts.get("used_config_json", "")),
        "spot_diameter_plot": str(artifacts.get("spot_diameter_plot", "")),
        "success_probability_plot": str(artifacts.get("success_probability_plot", "")),
    }


def save_summary(rows: list[dict[str, Any]], output_root: Path) -> Path:
    """Сохраняет общую таблицу всех экспериментов."""

    summary_path = output_root / "research_summary.csv"

    fieldnames = [
        "experiment",
        "description",
        "changed_parameter",
        "changed_value",
        "max_geometric_distance_m",
        "operating_distance_m",
        "L_min",
        "L_max",
        "dL",
        "N",
        "M",
        "theta_0",
        "d_target",
        "sigma_w_value",
        "sigma_w_slope",
        "sigma_A",
        "T",
        "p_required",
        "results_csv",
        "used_config_json",
        "spot_diameter_plot",
        "success_probability_plot",
    ]

    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return summary_path


def main() -> None:
    if not DEFAULT_CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Не найден файл конфигурации: {DEFAULT_CONFIG_PATH}\n"
            "Запускайте этот скрипт из корня проекта Laser_location."
        )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    base_config = SimulationConfig.from_json(DEFAULT_CONFIG_PATH)

    print("Базовая конфигурация загружена:")
    print(DEFAULT_CONFIG_PATH)

    save_base_parameters(base_config, OUTPUT_ROOT)

    experiments = make_experiments(base_config)
    summary_rows: list[dict[str, Any]] = []

    print("\nЗапуск серии экспериментов:")
    for index, experiment in enumerate(experiments, start=1):
        print(f"{index:02d}/{len(experiments):02d}: {experiment.name} — {experiment.description}")
        row = run_one_experiment(base_config, experiment, OUTPUT_ROOT)
        summary_rows.append(row)

        print(
            "    max_geometric_distance = "
            f"{row['max_geometric_distance_m']}, "
            "operating_distance = "
            f"{row['operating_distance_m']}"
        )

    summary_path = save_summary(summary_rows, OUTPUT_ROOT)

    print("\nГотово.")
    print(f"Основная сводная таблица: {summary_path}")
    print(f"Параметры базового запуска: {OUTPUT_ROOT / 'base_parameters_for_report.csv'}")
    print(f"Подробные результаты каждого эксперимента: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
