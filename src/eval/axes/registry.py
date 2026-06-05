from __future__ import annotations

from typing import Callable

from src.eval.axes.common.direct_concept_terminology import (
    DirectConceptTerminologyAxisBuilder,
)
from src.eval.axes.common.integrity import IntegrityAxisBuilder
from src.eval.axes.common.temporal import TemporalAxisBuilder
from src.eval.axes.common.terminology import GenericTerminologyAxisBuilder
from src.eval.axes.drug_exposure.dose_quantity import DrugDoseQuantityAxisBuilder
from src.eval.axes.drug_exposure.route import DrugRouteAxisBuilder
from src.eval.axes.measurement.unit_value import MeasurementUnitValueAxisBuilder
from src.eval.axes.protocol import AxisBuilder

AXIS_REGISTRY: dict[str, Callable[[], AxisBuilder]] = {
    IntegrityAxisBuilder.id: IntegrityAxisBuilder,
    TemporalAxisBuilder.id: TemporalAxisBuilder,
    MeasurementUnitValueAxisBuilder.id: MeasurementUnitValueAxisBuilder,
    DrugDoseQuantityAxisBuilder.id: DrugDoseQuantityAxisBuilder,
    DrugRouteAxisBuilder.id: DrugRouteAxisBuilder,
    GenericTerminologyAxisBuilder.id: GenericTerminologyAxisBuilder,
    DirectConceptTerminologyAxisBuilder.id: DirectConceptTerminologyAxisBuilder,
}


def register(builder_id: str, factory: Callable[[], AxisBuilder]) -> None:
    if builder_id in AXIS_REGISTRY:
        raise ValueError(f"Axis builder {builder_id!r} already registered.")
    AXIS_REGISTRY[builder_id] = factory


def resolve(builder_id: str) -> AxisBuilder:
    try:
        factory = AXIS_REGISTRY[builder_id]
    except KeyError as exc:
        known = ", ".join(sorted(AXIS_REGISTRY)) or "<none>"
        raise KeyError(
            f"Unknown axis builder {builder_id!r}. Registered: {known}"
        ) from exc
    return factory()


__all__ = ["AXIS_REGISTRY", "register", "resolve"]
