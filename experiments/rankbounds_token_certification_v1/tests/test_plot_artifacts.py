from __future__ import annotations

import csv

from plot_artifacts import (
    PLOT_SPECS,
    PlotSpec,
    _select_one_configuration,
    generate_plots,
)


def test_plot_filter_never_connects_oracle_and_shadow_groups():
    spec = PlotSpec(
        "candidate.svg",
        "candidate",
        "candidate_agreement",
        "rank",
        "top_token_agreement",
        "rank",
        "rate",
    )
    base = {
        "split": "test",
        "evidence_grade": "empirical_shadow_agreement",
        "suffix_depth": "1",
        "approximation_scope": "final_selected_expert_down_only",
        "codec": "high2_centered",
        "basis": "activation_pca",
        "coefficient_precision": "int16_row_scaled",
        "competitor_k": "32",
        "target_dtype": "authoritative_q8_backend_f32_output",
    }
    rows = [
        {**base, "candidate_source": "shadow", "rank": "0"},
        {**base, "candidate_source": "shadow", "rank": "2"},
        {
            **base,
            "candidate_source": "exact_target_oracle_control",
            "rank": "0",
        },
    ]
    selected, note = _select_one_configuration(rows, spec)
    assert len(selected) == 2
    assert {row["candidate_source"] for row in selected} == {"shadow"}
    assert note is not None and "omitted" in note


def test_missing_rows_are_explicitly_unavailable(tmp_path):
    run = tmp_path / "run"
    tables = run / "tables"
    tables.mkdir(parents=True)
    for spec in PLOT_SPECS:
        path = tables / f"{spec.table}.csv"
        if not path.exists():
            path.write_text("run_id,rank\n", encoding="utf-8")
    generated = generate_plots(run)
    assert len(generated) == 25
    for path in generated:
        text = path.read_text(encoding="utf-8")
        assert "UNAVAILABLE" in text
        assert "No missing result has been plotted as zero." in text
        assert "sample count: 0 measurement rows" in text


def test_available_plot_states_required_metadata(tmp_path):
    run = tmp_path / "run"
    tables = run / "tables"
    tables.mkdir(parents=True)
    path = tables / "candidate_agreement.csv"
    fields = [
        "run_id", "model_sha256", "trace_sha256", "split", "evidence_grade",
        "candidate_source", "suffix_depth", "approximation_scope", "codec",
        "basis", "rank", "coefficient_precision", "competitor_k",
        "target_dtype", "tokens_evaluated", "top_token_agreement",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                "run_id": "run",
                "model_sha256": "a" * 64,
                "trace_sha256": "b" * 64,
                "split": "validation",
                "evidence_grade": "empirical_shadow_agreement",
                "candidate_source": "q8fp2",
                "suffix_depth": "1",
                "approximation_scope": "final_down",
                "codec": "high2_centered",
                "basis": "activation_pca",
                "rank": "8",
                "coefficient_precision": "float32",
                "competitor_k": "16",
                "target_dtype": "float32",
                "tokens_evaluated": "32",
                "top_token_agreement": "0.75",
            }
        )
    generated = generate_plots(run)
    target = next(item for item in generated if item.name == "target_token_agreement_vs_rank.svg")
    text = target.read_text(encoding="utf-8")
    assert "UNAVAILABLE" not in text
    assert "split: validation" in text
    assert "evidence: empirical_shadow_agreement" in text
    assert "tokens/config=32" in text
    assert "candidate: q8fp2" in text
    assert "suffix depth: 1" in text
    assert "basis: activation_pca" in text
    assert "rank range: 8–8" in text
    assert "coefficients: float32" in text
    assert "target dtype: float32" in text
