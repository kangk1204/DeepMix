"""CLI parser smoke tests for newly added user-facing commands."""
from __future__ import annotations

from deepmix._cli import _build_parser


def test_parse_doctor():
    p = _build_parser()
    ns = p.parse_args(["doctor"])
    assert ns.cmd == "doctor"
    assert ns.rscript_bin == "Rscript"
    assert ns.r_libs_user is None
    assert ns.install_r_baselines is False
    assert ns.cran_mirror == "https://cloud.r-project.org"


def test_parse_doctor_install_flags():
    p = _build_parser()
    ns = p.parse_args(
        [
            "doctor",
            "--rscript-bin",
            "/opt/homebrew/bin/Rscript",
            "--r-libs-user",
            "~/.deepmix_r_lib",
            "--install-r-baselines",
            "--cran-mirror",
            "https://cran.r-project.org",
        ]
    )
    assert ns.cmd == "doctor"
    assert ns.rscript_bin == "/opt/homebrew/bin/Rscript"
    assert ns.r_libs_user == "~/.deepmix_r_lib"
    assert ns.install_r_baselines is True
    assert ns.cran_mirror == "https://cran.r-project.org"


def test_parse_report_interactive():
    p = _build_parser()
    ns = p.parse_args(
        [
            "report",
            "interactive",
            "--input",
            "reports/demo.json",
            "--out",
            "reports/demo.html",
        ]
    )
    assert ns.cmd == "report"
    assert ns.report_cmd == "interactive"


def test_parse_fit_beginner():
    p = _build_parser()
    ns = p.parse_args(
        [
            "fit",
            "beginner",
            "--data",
            "data/demo.csv",
            "--outcome",
            "Y",
            "--exposures",
            "X1",
            "X2",
        ]
    )
    assert ns.cmd == "fit"
    assert ns.fit_cmd == "beginner"
    assert ns.official_baselines is False
    assert ns.official_rscript_bin == "Rscript"
    assert ns.wqs_official_b == 100
    assert ns.wqs_official_validation == 0.6
    assert ns.wqs_official_rh == 1


def test_parse_fit_beginner_official_flags():
    p = _build_parser()
    ns = p.parse_args(
        [
            "fit",
            "beginner",
            "--data",
            "data/demo.csv",
            "--outcome",
            "Y",
            "--exposures",
            "X1",
            "X2",
            "--official-baselines",
            "--official-rscript-bin",
            "/usr/local/bin/Rscript",
            "--wqs-official-b",
            "250",
            "--wqs-official-validation",
            "0.5",
            "--wqs-official-rh",
            "3",
            "--official-baseline-fail-fast",
        ]
    )
    assert ns.official_baselines is True
    assert ns.official_rscript_bin == "/usr/local/bin/Rscript"
    assert ns.wqs_official_b == 250
    assert ns.wqs_official_validation == 0.5
    assert ns.wqs_official_rh == 3
    assert ns.official_baseline_fail_fast is True


def test_parse_fit_compare():
    p = _build_parser()
    ns = p.parse_args(
        [
            "fit",
            "compare",
            "--data",
            "data/demo.csv",
            "--outcome",
            "Y",
            "--exposures",
            "X1",
            "X2",
        ]
    )
    assert ns.cmd == "fit"
    assert ns.fit_cmd == "compare"
    assert ns.missing_strategy == "complete_case"
    assert ns.official_baselines is False


def test_parse_eval_nhanes_summary():
    p = _build_parser()
    ns = p.parse_args(
        [
            "eval",
            "nhanes-summary",
            "--base-dir",
            "reports/paper_eval/stage26_runs",
            "--out-dir",
            "reports/nhanes_generalization_summary",
        ]
    )
    assert ns.cmd == "eval"
    assert ns.eval_cmd == "nhanes-summary"


def test_parse_eval_nhanes_missing_sweep():
    p = _build_parser()
    ns = p.parse_args(
        [
            "eval",
            "nhanes-missing-sweep",
            "--base-dir",
            "reports/paper_eval/stage26_runs",
            "--out-dir",
            "reports/nhanes_missing_sweep_summary",
        ]
    )
    assert ns.cmd == "eval"
    assert ns.eval_cmd == "nhanes-missing-sweep"
    assert ns.dashboard_html is None
    assert "Missing-Data Strategy Dashboard" in ns.dashboard_title


def test_parse_eval_nhanes_core_compare_batch():
    p = _build_parser()
    ns = p.parse_args(
        [
            "eval",
            "nhanes-core-compare-batch",
            "--base-dir",
            "reports/paper_eval/stage26_runs",
            "--out-dir",
            "reports/nhanes_core_compare_batch",
            "--dataset-side",
            "external",
            "--missing-strategy",
            "median_impute",
            "--max-cases",
            "5",
        ]
    )
    assert ns.cmd == "eval"
    assert ns.eval_cmd == "nhanes-core-compare-batch"
    assert ns.dataset_side == "external"
    assert ns.missing_strategy == "median_impute"
    assert ns.max_cases == 5


def test_parse_eval_mixture_benchmark():
    p = _build_parser()
    ns = p.parse_args(
        [
            "eval",
            "mixture-benchmark",
            "--scenarios",
            "LM",
            "NMI",
            "--n-values",
            "100",
            "500",
            "--p-values",
            "5",
            "20",
            "--rho-values",
            "0.3",
            "0.75",
            "--replications",
            "10",
            "--counteracting-effects",
            "--qgcomp-backend",
            "official_r",
            "--qgcomp-rscript-bin",
            "/opt/homebrew/bin/Rscript",
            "--wqs-backend",
            "official_r",
            "--wqs-official-b",
            "250",
            "--wqs-official-validation",
            "0.5",
            "--wqs-official-rh",
            "2",
            "--wqs-rscript-bin",
            "/opt/homebrew/bin/Rscript",
            "--deepmix-arch",
            "imn",
            "--deepmix-patience",
            "35",
            "--deepmix-min-delta",
            "0.001",
            "--include-elastic-net",
            "--include-super-learner",
            "--super-learner-folds",
            "4",
            "--super-learner-alpha",
            "0.2",
            "--include-bkmr",
            "--include-bart",
            "--bart-n-trees",
            "150",
            "--bart-n-skip",
            "120",
            "--bart-n-post",
            "320",
            "--bart-keep-every",
            "2",
            "--bkmr-iter",
            "400",
            "--optional-baseline-fail-fast",
            "--out",
            "reports/mixture_benchmark/custom.json",
        ]
    )
    assert ns.cmd == "eval"
    assert ns.eval_cmd == "mixture-benchmark"
    assert ns.scenarios == ["LM", "NMI"]
    assert ns.n_values == [100, 500]
    assert ns.p_values == [5, 20]
    assert ns.rho_values == [0.3, 0.75]
    assert ns.replications == 10
    assert ns.counteracting_effects is True
    assert ns.qgcomp_backend == "official_r"
    assert ns.qgcomp_rscript_bin == "/opt/homebrew/bin/Rscript"
    assert ns.wqs_backend == "official_r"
    assert ns.wqs_official_b == 250
    assert ns.wqs_official_validation == 0.5
    assert ns.wqs_official_rh == 2
    assert ns.wqs_rscript_bin == "/opt/homebrew/bin/Rscript"
    assert ns.deepmix_arch == "imn"
    assert ns.deepmix_patience == 35
    assert ns.deepmix_min_delta == 0.001
    assert ns.include_elastic_net is True
    assert ns.include_super_learner is True
    assert ns.super_learner_folds == 4
    assert ns.super_learner_alpha == 0.2
    assert ns.include_bkmr is True
    assert ns.include_bart is True
    assert ns.bart_n_trees == 150
    assert ns.bart_n_skip == 120
    assert ns.bart_n_post == 320
    assert ns.bart_keep_every == 2
    assert ns.bkmr_iter == 400
    assert ns.optional_baseline_fail_fast is True
    assert str(ns.out).endswith("reports/mixture_benchmark/custom.json")


def test_parse_eval_full_benchmark_profile():
    p = _build_parser()
    ns = p.parse_args(
        [
            "eval",
            "full-benchmark-profile",
            "--out-dir",
            "reports/full_profile_custom",
            "--seed",
            "11",
            "--deepmix-device",
            "mps",
            "--no-type1",
            "--no-scalability",
            "--run-nhanes-core",
            "--unified-replications",
            "5",
            "--unified-deepmix-arch",
            "auto_dual",
            "--unified-deepmix-patience",
            "45",
            "--unified-deepmix-min-delta",
            "0.0005",
            "--unified-verbose",
            "--type1-replications",
            "40",
            "--scalability-seeds",
            "3",
            "--qgcomp-backend",
            "official_r",
            "--qgcomp-rscript-bin",
            "/opt/homebrew/bin/Rscript",
            "--wqs-backend",
            "official_r",
            "--wqs-official-b",
            "200",
            "--wqs-official-validation",
            "0.45",
            "--wqs-official-rh",
            "2",
            "--wqs-rscript-bin",
            "/opt/homebrew/bin/Rscript",
            "--include-bkmr",
            "--include-elastic-net",
            "--include-super-learner",
        ]
    )
    assert ns.cmd == "eval"
    assert ns.eval_cmd == "full-benchmark-profile"
    assert str(ns.out_dir).endswith("reports/full_profile_custom")
    assert ns.seed == 11
    assert ns.deepmix_device == "mps"
    assert ns.no_type1 is True
    assert ns.no_scalability is True
    assert ns.run_nhanes_core is True
    assert ns.unified_replications == 5
    assert ns.unified_deepmix_arch == "auto_dual"
    assert ns.unified_deepmix_patience == 45
    assert ns.unified_deepmix_min_delta == 0.0005
    assert ns.unified_verbose is True
    assert ns.type1_replications == 40
    assert ns.scalability_seeds == 3
    assert ns.qgcomp_backend == "official_r"
    assert ns.qgcomp_rscript_bin == "/opt/homebrew/bin/Rscript"
    assert ns.wqs_backend == "official_r"
    assert ns.wqs_official_b == 200
    assert ns.wqs_official_validation == 0.45
    assert ns.wqs_official_rh == 2
    assert ns.wqs_rscript_bin == "/opt/homebrew/bin/Rscript"
    assert ns.include_bkmr is True
    assert ns.include_elastic_net is True
    assert ns.include_super_learner is True


def test_parse_eval_full_benchmark_profile_cuda_device():
    p = _build_parser()
    ns = p.parse_args(
        [
            "eval",
            "full-benchmark-profile",
            "--deepmix-device",
            "cuda:0",
        ]
    )
    assert ns.deepmix_device == "cuda:0"


def test_parse_fit_gaussian_new_flags():
    p = _build_parser()
    ns = p.parse_args(
        [
            "fit",
            "gaussian",
            "--data",
            "data/demo.csv",
            "--outcome",
            "Y",
            "--exposures",
            "X1",
            "X2",
            "--fit-preset",
            "hd_cpu",
            "--auto-hd",
            "--emt-drop-path-rate",
            "0.06",
            "--emt-layer-scale-init",
            "0.15",
            "--deepmix-ema-decay",
            "0.997",
            "--deepmix-ensemble-members",
            "3",
            "--deepmix-ensemble-seed-step",
            "19",
            "--deepmix-model-soup",
            "--stacking-enable",
            "--stacking-folds",
            "4",
            "--stacking-meta-alpha",
            "0.5",
            "--stacking-deepmix-epochs",
            "60",
            "--stacking-no-deepmix",
            "--entity-id-col",
            "SEQN",
            "--strict-no-leakage",
            "--external-pretrain-paths",
            "data/ext1.csv",
            "data/ext2.csv",
            "--external-pretrain-val-frac",
            "0.2",
            "--missing-strategy",
            "median_impute",
            "--importance-permutation",
            "--importance-permutation-repeats",
            "30",
            "--importance-alpha",
            "0.1",
            "--comparison-out-dir",
            "reports/core4",
            "--qgcomp-backend",
            "official_r",
            "--qgcomp-rscript-bin",
            "/opt/homebrew/bin/Rscript",
            "--wqs-backend",
            "official_r",
            "--wqs-rscript-bin",
            "/opt/homebrew/bin/Rscript",
            "--wqs-official-b",
            "300",
            "--wqs-official-validation",
            "0.7",
            "--wqs-official-rh",
            "2",
            "--official-baseline-fail-fast",
        ]
    )
    assert ns.fit_preset == "hd_cpu"
    assert ns.auto_hd is True
    assert ns.emt_drop_path_rate == 0.06
    assert ns.emt_layer_scale_init == 0.15
    assert ns.deepmix_ema_decay == 0.997
    assert ns.deepmix_ensemble_members == 3
    assert ns.deepmix_ensemble_seed_step == 19
    assert ns.deepmix_model_soup is True
    assert ns.stacking_enable is True
    assert ns.stacking_folds == 4
    assert ns.stacking_meta_alpha == 0.5
    assert ns.stacking_deepmix_epochs == 60
    assert ns.stacking_no_deepmix is True
    assert ns.entity_id_col == "SEQN"
    assert ns.strict_no_leakage is True
    assert [str(p) for p in ns.external_pretrain_paths] == ["data/ext1.csv", "data/ext2.csv"]
    assert ns.external_pretrain_val_frac == 0.2
    assert ns.missing_strategy == "median_impute"
    assert ns.importance_permutation is True
    assert str(ns.comparison_out_dir).endswith("reports/core4")
    assert ns.qgcomp_backend == "official_r"
    assert ns.qgcomp_rscript_bin == "/opt/homebrew/bin/Rscript"
    assert ns.wqs_backend == "official_r"
    assert ns.wqs_rscript_bin == "/opt/homebrew/bin/Rscript"
    assert ns.wqs_official_b == 300
    assert ns.wqs_official_validation == 0.7
    assert ns.wqs_official_rh == 2
    assert ns.official_baseline_fail_fast is True
