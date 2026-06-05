from __future__ import annotations

from src.perturb.medication_terminology_policy import load_medication_terminology_policy


def test_policy_excludes_stale_pre_audit_rxcuis() -> None:
    load_medication_terminology_policy.cache_clear()
    lookup = load_medication_terminology_policy()

    assert ("11124", "ingredient_alias") not in lookup
    assert ("197361", "ingredient_alias") not in lookup
    assert ("197362", "ingredient_alias") not in lookup


def test_policy_keeps_audited_expanded_run_entries() -> None:
    load_medication_terminology_policy.cache_clear()
    lookup = load_medication_terminology_policy()

    assert lookup[("1719286", "ingredient_alias")].accepted_alternate_codes == "4603"
    assert lookup[("895996", "brand_generic")].accepted_alternate_codes == "895994"
    assert lookup[("896001", "ingredient_alias")].accepted_alternate_codes == "41126,50121"
