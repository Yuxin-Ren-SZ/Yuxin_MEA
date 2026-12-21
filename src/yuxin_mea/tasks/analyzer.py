from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from yuxin_mea.config import ParamSpec
from yuxin_mea.pipeline import BaseAnalysisTask
from yuxin_mea.tasks.auto_merge import AutoMergeTask
from yuxin_mea.tasks.preprocessing import PreprocessingTask


class AnalyzerTask(BaseAnalysisTask):
    """Creates a SpikeInterface SortingAnalyzer and computes standard extensions.

    Reads the preprocessed recording (zarr) from PreprocessingTask and the
    (optionally merged) sorting from AutoMergeTask.  Computes the full set
    of extensions needed for curation and downstream analysis.
    """

    task_name = "analyzer"
    dependencies = ["auto_merge"]

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {
            "output_root": "./analyzer_data",
            "preprocessing_output_root": "./preprocessed_data",
            "auto_merge_output_root": "./auto_merge_data",
            "radius_um": 50,
            "ms_before": 1.0,
            "ms_after": 2.0,
            "unit_locations_method": "monopolar_triangulation",
            "n_jobs": 1,
            "random_spikes_seed": 42,
        }

    @classmethod
    def params_schema(cls) -> dict[str, ParamSpec]:
        defaults = cls.default_params()
        return {
            "output_root": ParamSpec(
                "path", defaults["output_root"],
                "Directory where SortingAnalyzer outputs are written "
                "(per recording/well).",
            ),
            "preprocessing_output_root": ParamSpec(
                "path", defaults["preprocessing_output_root"],
                "Root directory of the upstream PreprocessingTask Zarr outputs.",
            ),
            "auto_merge_output_root": ParamSpec(
                "path", defaults["auto_merge_output_root"],
                "Root directory of the upstream AutoMergeTask sorting outputs.",
            ),
            "radius_um": ParamSpec(
                "float", defaults["radius_um"],
                "Sparsity radius in µm used by estimate_sparsity (method='radius').",
                min=0,
            ),
            "ms_before": ParamSpec(
                "float", defaults["ms_before"],
                "Waveform window before each spike, in milliseconds.",
                min=0,
            ),
            "ms_after": ParamSpec(
                "float", defaults["ms_after"],
                "Waveform window after each spike, in milliseconds.",
                min=0,
            ),
            "unit_locations_method": ParamSpec(
                "str", defaults["unit_locations_method"],
                "SpikeInterface method used to estimate unit locations.",
                choices=[
                    "monopolar_triangulation",
                    "center_of_mass",
                    "grid_convolution",
                ],
            ),
            "n_jobs": ParamSpec(
                "int", defaults["n_jobs"],
                "Parallel worker count for analyzer.compute().",
                min=1,
            ),
            "random_spikes_seed": ParamSpec(
                "int", defaults["random_spikes_seed"],
                "Seed for the random_spikes extension's spike subsampling. "
                "Unseeded, every run draws a different subset and templates / "
                "unit_locations / template_metrics drift. Changing this changes "
                "which spikes are used, so it invalidates comparisons against "
                "analyzer outputs produced with a different value.",
                min=0,
            ),
        }

    @staticmethod
    def split_compound_well_id(well_id: str) -> tuple[str, str]:
        return PreprocessingTask.split_compound_well_id(well_id)

    @staticmethod
    def build_output_path(
        output_root: str | Path,
        recording_key: str,
        rec_name: str,
        well_id: str,
    ) -> Path:
        return (
            Path(output_root)
            / Path(recording_key)
            / rec_name
            / well_id
            / "analyzer"
        )

    def run(
        self,
        recording_key: str,
        well_id: str,
        data_path: Path,
        params: dict[str, Any],
    ) -> Path:
        import spikeinterface.full as si

        p = self.resolve_params(params)
        rec_name, actual_well_id = self.split_compound_well_id(well_id)

        preprocessed_path = PreprocessingTask.build_output_path(
            p["preprocessing_output_root"],
            recording_key,
            rec_name,
            actual_well_id,
        )
        sorting_path = AutoMergeTask.build_output_path(
            p["auto_merge_output_root"],
            recording_key,
            rec_name,
            actual_well_id,
        )
        output_path = self.build_output_path(
            p["output_root"],
            recording_key,
            rec_name,
            actual_well_id,
        )

        if output_path.exists():
            shutil.rmtree(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        recording = si.load(preprocessed_path)
        sorting = si.load(sorting_path)

        sparsity = si.estimate_sparsity(
            sorting,
            recording,
            method="radius",
            radius_um=int(p["radius_um"]),
            peak_sign="neg",
        )

        analyzer = si.create_sorting_analyzer(
            sorting,
            recording,
            format="binary_folder",
            folder=output_path,
            sparsity=sparsity,
            return_in_uV=True,
        )

        ext_list = [
            "random_spikes",
            "spike_amplitudes",
            "waveforms",
            "templates",
            "noise_levels",
            "quality_metrics",
            "template_metrics",
            "unit_locations",
        ]
        ext_params = {
            # Without an explicit seed SpikeInterface draws a different
            # max_spikes_per_unit subset on every run (ComputeRandomSpikes
            # defaults to seed=None -> OS entropy), so waveforms, templates,
            # template_metrics and unit_locations all drift between otherwise
            # identical runs. Pinning UMAP downstream buys nothing while the
            # spike table under it moves.
            "random_spikes": {"seed": int(p["random_spikes_seed"])},
            "waveforms": {
                "ms_before": float(p["ms_before"]),
                "ms_after": float(p["ms_after"]),
            },
            "unit_locations": {"method": str(p["unit_locations_method"])},
            "quality_metrics": {
                "metric_names": [
                    "presence_ratio",
                    # SI ≥0.104 renamed the metric to "rp_violation"; its output
                    # still includes the "rp_contamination" column that auto_curation reads.
                    "rp_violation",
                    "firing_rate",
                    "amplitude_median",
                ],
            },
        }

        analyzer.compute(ext_list, extension_params=ext_params, n_jobs=int(p["n_jobs"]))
        return output_path
