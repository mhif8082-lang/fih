from fih.model_guidance import describe


def test_unknown_model_does_not_inherit_evaluation_by_brand_name():
    m = {
        "name": "forge-gemma4-12b:latest",
        "digest": "not-the-tested-digest",
        "capabilities": ["completion", "vision"],
        "size": 123,
    }
    guide = describe(m)
    assert guide["evaluation_status"] == "untested artifact"
    assert guide["local_evaluation"] == {}
    assert guide["runtime_advertised_capabilities"] == ["completion", "vision"]
    assert guide["practical_context_ceiling"] == 8192


def test_exact_artifact_gets_provenance_and_bounded_claims():
    import json
    from pathlib import Path

    entry = json.loads((Path(__file__).parents[1] / "model_catalog.json").read_text())["models"][0]
    variant = next(v for v in entry["installed_variants"] if v.get("digest"))
    guide = describe(
        {"name": variant.get("name", "fixture"), "digest": variant["digest"], "capabilities": ["completion"]}
    )
    assert guide["catalog_id"] == entry["id"]
    assert guide["source"]["license"]
    assert "limits" in guide and guide["suggested_use"]
