from __future__ import annotations

import random
import time
import argparse
import json
import os
from pathlib import Path
from typing import Dict, Any

import pandas as pd
from openai import OpenAI, RateLimitError

MODEL_NAME = "gpt-5.4-mini"
AUTO_ACCEPT_CONFIDENCE = 0.90
REVIEW_CONFIDENCE = 0.70

UNKNOWN_LABEL = "Unknown"
DRIVER_MISTAKE_LABEL = "Driver Mistake"

SPECIAL_TOP_LEVEL_CATEGORIES = [UNKNOWN_LABEL, DRIVER_MISTAKE_LABEL]

CATEGORY_DEFINITIONS = {
    "Localization": "Issues involving self-position, mapping, navigation, lane-position, or localization mismatch.",
    "Perception": "Issues involving sensing or interpreting objects, lanes, traffic lights, traffic signs, stop lines, intersections, or road features.",
    "Prediction": "Issues involving estimation of the future behavior or trajectory of other road users.",
    "Planning": "Issues involving path planning, maneuver selection, yielding, lane change planning, or self trajectory generation.",
    "Control": "Issues involving execution of vehicle motion such as braking, steering, speed control, lane keeping, or maneuver execution.",
    "System": "Issues involving software faults, hardware faults, system performance, readiness, or sensor input delay.",
    "Non-ADS Factors": "External factors such as other road users, pedestrians, cyclists, obstacles, construction zones, or unexpected road conditions.",
    UNKNOWN_LABEL: "Not enough concrete causal information exists for an informed category judgment.",
    DRIVER_MISTAKE_LABEL: "The driver accidentally or unintentionally caused ADS disengagement, such as accidental disengagement, mistaken button press, or inadvertent manual override.",
}

CATEGORY_TO_ATTRIBUTES = {
    "Localization": [
        "Mapping Discrepancy",
        "Lane Detection Issue",
        "Navigation/Localization Issue",
        "Positioning Error/Discrepancy",
    ],
    "Perception": [
        "Sensor Issue",
        "Inaccurate Road/Road-Lines Perception",
        "Inaccurate Intersection Perception",
        "Inaccurate Traffic-Light Detection at Intersection",
        "Inaccurate Traffic-Sign Detection at Intersection",
        "Inaccurate Object Detection",
        "Inaccurate Car Detection",
        "Lane Detection Issue",
        "Inaccurate Traffic-Light or Stop-Line Perception",
    ],
    "Prediction": [
        "Incorrect Behavior/Trajectory Estimation of Other Road Users",
    ],
    "Planning": [
        "Motion-Planning Issue",
        "Failure to Yield/Give Priority to Another Road User",
        "Traffic Situation",
        "Inaccurate Path Planning",
        "Incorrect Self Trajectory Plan",
        "Lane-Change Planning Issue",
    ],
    "Control": [
        "Lane-Keeping Issue",
        "Maneuver Issue",
        "Maintaining Desired Path",
        "Braking Issue",
        "Speed Control",
        "ODD Issue",
        "Acceleration Issue",
        "Steering Issue",
    ],
    "System": [
        "Hardware Issue",
        "Software Issue",
        "System Performance Issue",
        "Sensor Input Delay",
    ],
    "Non-ADS Factors": [
        "Another Vehicle Making an Illegal Maneuver",
        "Other Road User",
        "User Behaving Poorly",
        "Obstacle in Path",
        "Construction Zone",
        "Unexpected Road Conditions",
    ],
}


def category_attribute_inventory_text() -> str:
    blocks = []
    for category, attrs in CATEGORY_TO_ATTRIBUTES.items():
        block = f"{category}:\n" + "\n".join([f"  - {attr}" for attr in attrs])
        blocks.append(block)
    return "\n\n".join(blocks)


def build_category_prompt(review_key: str, conditions_text: str | None = None) -> str:
    defs = "\n".join([f"- {k}: {v}" for k, v in CATEGORY_DEFINITIONS.items()])
    inventory = category_attribute_inventory_text()

    conditions_block = ""
    if conditions_text and str(conditions_text).strip():
        conditions_block = f"\nConditions/status text:\n{conditions_text}\n"

    return f"""
You are classifying an autonomous vehicle disengagement narrative into one top-level category.

Choose exactly one:
- Localization
- Perception
- Prediction
- Planning
- Control
- System
- Non-ADS Factors
- {UNKNOWN_LABEL}
- {DRIVER_MISTAKE_LABEL}

Use only the text itself and strongly supported implications.
Do not infer hidden causes beyond what is stated or strongly implied.

Category definitions:
{defs}

Table 7 category-specific attribute inventories:
{inventory}

Core rules:
- Prefer a real Table 7 category if the narrative contains any concrete functional clue.
- Use {UNKNOWN_LABEL} only when the narrative contains no concrete category-level clue.
- Do not use {UNKNOWN_LABEL} just because the narrative is short.
- Do not use {UNKNOWN_LABEL} if the text explicitly names a type of issue such as perception, planning, braking, control, system, software, hardware, localization, mapping, or prediction.
- If explicit category wording appears, classify accordingly unless the rest of the text clearly contradicts it.

Explicit override rules:
- If the text explicitly says "perception issue", "caused by perception issue", or similar, classify as Perception.
- If the text explicitly says "planning issue", "planning logic", "planner", "planner trajectory", or "braking proposal", classify as Planning unless it explicitly says the root cause was perception.
- If the text explicitly says "motion control system", "system issue", "software issue", "hardware issue", "sensor fusion incident", "recording module incident", or describes a system module reporting an incident, classify as System unless the text clearly points to another category.
- If the text explicitly says "maps", "mapping", "map incident", "localization", or "navigation mismatch", classify as Localization unless the text clearly points elsewhere.
- If the text explicitly says "braking" or "steering", that alone is not enough to force Control if the text explicitly says the cause was Perception or Planning. Root-cause wording beats surface behavior wording.

Driver Mistake rule:
- Use {DRIVER_MISTAKE_LABEL} ONLY when the text explicitly indicates that the disengagement or takeover itself was accidental, unintended, mistaken, or inadvertent.
- Strong positive cues: "accidental takeover", "driver took over accidentally", "accidentally disengaged", "unintended disengagement", "mistaken button press", "inadvertent manual override", "unintended takeover".
- Do NOT use {DRIVER_MISTAKE_LABEL} merely because the driver pressed the brake, accelerator, or steering, manually disengaged, performed a lane change, or took over in response to traffic conditions.
- If the narrative does not explicitly contain accidental/unintended/mistaken/inadvertent language, do not assign {DRIVER_MISTAKE_LABEL}.

Lexical cue rules:
- Planning: planning, planning logic, planner, planner trajectory, trajectory plan, trajectory, yield, yielding, path planning, lane-change planning, motion planning, braking proposal
- Perception: perception, perception error, perception issue, detection, object detection, lane detection, traffic light detection, stop line, road-line perception, sensor detection
- Control: braking, brake force, too much braking, too little braking, steering, speed control, acceleration, lane keeping, maneuver execution
- Localization: localization, mapping, map mismatch, maps incident, positioning, navigation
- System: software, hardware, system performance, system fault, motion control system, sensor fusion, recording module, readiness, sensor input delay
- Prediction: prediction, trajectory estimation, estimating another road user's future behavior
- Non-ADS Factors: obstacle, construction, road condition, pedestrian, cyclist, other road user, illegal maneuver by another vehicle

Tie-break rules:
- Explicit root-cause wording beats weaker contextual wording.
- If the text says a behavior was "caused by perception issue", choose Perception, not Control.
- If the text says a behavior was "caused by planning issue" or "planning logic", choose Planning, not Control.
- Prefer System only when the text supports software, hardware, module, fusion, or system-level issues; do not use it as a generic fallback.
- Prefer Control for execution problems only when no stronger root-cause wording is present.
- Prefer Perception for sensing, detection, or interpretation failures.
- Prefer Planning for maneuver selection, yielding, lane-change planning, or self-trajectory issues.
- Prefer Localization for map, position, or navigation mismatch.
- Prefer Prediction for future-behavior estimation of other road users.

Ignore generic weather, lighting, and status text unless clearly causal.{conditions_block}

Input:
{review_key}
""".strip()


def build_attribute_prompt(
    review_key: str,
    category: str,
    conditions_text: str | None = None,
) -> str:
    allowed_attributes = CATEGORY_TO_ATTRIBUTES[category]
    attrs = "\n".join([f"- {a}" for a in allowed_attributes])

    conditions_block = ""
    if conditions_text and str(conditions_text).strip():
        conditions_block = f"\nConditions/status text:\n{conditions_text}\n"

    return f"""
You are classifying an autonomous vehicle disengagement narrative into a specific Table 7 attribute.

The selected top-level category is:
{category}

Allowed attributes:
{attrs}

Choose the single best attribute supported by the text.
Do not infer hidden root causes beyond the narrative.

Return attribute="{UNKNOWN_LABEL}" only if the text supports the category but not a reliable attribute.
Do not use broad residual attributes just because the text is somewhat vague.

Helpful mapping rules:
- For Planning, prefer Failure to Yield/Give Priority to Another Road User when yielding language is explicit.
- For Planning, prefer Lane-Change Planning Issue when lane-change planning is explicit.
- For Planning, prefer Incorrect Self Trajectory Plan when the issue is with the AV's own trajectory or planner trajectory.
- For Control, prefer Braking Issue, Steering Issue, Speed Control, Acceleration Issue, or Lane-Keeping Issue when execution wording is explicit.
- For Perception, prefer Inaccurate Object Detection, Inaccurate Car Detection, Lane Detection Issue, or Inaccurate Traffic-Light or Stop-Line Perception when those are directly named.
- For System, prefer Software Issue or Hardware Issue when the text explicitly says software or hardware.
- For Non-ADS Factors, prefer Obstacle in Path, Construction Zone, or Other Road User based on the external actor described.

Ignore generic weather, lighting, and status text unless clearly causal.{conditions_block}

Input:
{review_key}
""".strip()


CATEGORY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "category": {
            "type": "string",
            "enum": list(CATEGORY_TO_ATTRIBUTES.keys()) + SPECIAL_TOP_LEVEL_CATEGORIES,
        },
        "confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
        },
        "evidence": {"type": "string"},
        "rationale": {"type": "string"},
        "ambiguous": {"type": "boolean"},
        "alternate_category": {
            "type": ["string", "null"],
            "enum": list(CATEGORY_TO_ATTRIBUTES.keys()) + SPECIAL_TOP_LEVEL_CATEGORIES + [None],
        },
    },
    "required": [
        "category",
        "confidence",
        "evidence",
        "rationale",
        "ambiguous",
        "alternate_category",
    ],
}


def attribute_schema_for_category(category: str) -> Dict[str, Any]:
    allowed = CATEGORY_TO_ATTRIBUTES[category] + [UNKNOWN_LABEL]
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "attribute": {
                "type": "string",
                "enum": allowed,
            },
            "confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
            },
            "evidence": {"type": "string"},
            "rationale": {"type": "string"},
            "ambiguous": {"type": "boolean"},
            "alternate_attribute": {
                "type": ["string", "null"],
                "enum": allowed + [None],
            },
        },
        "required": [
            "attribute",
            "confidence",
            "evidence",
            "rationale",
            "ambiguous",
            "alternate_attribute",
        ],
    }


class Table7LLMClassifier:
    def __init__(
        self,
        model_name: str = MODEL_NAME,
        request_delay_s: float = 0.2,
        max_retries: int = 8,
        base_backoff_s: float = 5.0,
    ):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Export it in your shell before running this script."
            )

        self.client = OpenAI(api_key=api_key)
        self.model_name = model_name
        self.request_delay_s = request_delay_s
        self.max_retries = max_retries
        self.base_backoff_s = base_backoff_s

    def _call_json_schema(
        self,
        prompt: str,
        schema_name: str,
        schema: Dict[str, Any],
    ) -> Dict[str, Any]:
        last_err = None

        for attempt in range(self.max_retries):
            try:
                response = self.client.responses.create(
                    model=self.model_name,
                    input=prompt,
                    text={
                        "format": {
                            "type": "json_schema",
                            "name": schema_name,
                            "strict": True,
                            "schema": schema,
                        }
                    },
                )

                text = response.output_text.strip()
                time.sleep(self.request_delay_s)
                return json.loads(text)

            except RateLimitError as e:
                last_err = e
                sleep_s = self.base_backoff_s * (2 ** attempt) + random.uniform(0, 1.5)
                print(
                    f"Rate limit hit. Sleeping {sleep_s:.1f}s before retry "
                    f"{attempt + 1}/{self.max_retries}..."
                )
                time.sleep(sleep_s)

        raise RuntimeError(f"Exceeded max retries after repeated rate limit errors: {last_err}")

    def classify_category(self, review_key: str, conditions_text: str | None = None) -> Dict[str, Any]:
        prompt = build_category_prompt(review_key, conditions_text)
        return self._call_json_schema(prompt, "category_result", CATEGORY_SCHEMA)

    def classify_attribute(
        self,
        review_key: str,
        category: str,
        conditions_text: str | None = None,
    ) -> Dict[str, Any]:
        prompt = build_attribute_prompt(review_key, category, conditions_text)
        schema_name = f"attribute_result_{category.lower().replace('-', '_').replace(' ', '_')}"
        return self._call_json_schema(
            prompt,
            schema_name,
            attribute_schema_for_category(category),
        )


def classify_distinct_review_keys(
    review_key_df: pd.DataFrame,
    model_name: str = MODEL_NAME,
) -> pd.DataFrame:
    llm = Table7LLMClassifier(model_name=model_name)
    rows = []

    for _, row in review_key_df.iterrows():
        review_key = str(row.get("review_key", "")).strip()
        if not review_key or review_key.lower() == "nan":
            continue

        conditions_text = ""
        if "conditions_texts" in review_key_df.columns and pd.notna(row.get("conditions_texts")):
            conditions_text = str(row.get("conditions_texts"))

        cat_result = llm.classify_category(review_key, conditions_text=conditions_text)
        pred_category = str(cat_result.get("category", "")).strip()

        cat_conf = float(cat_result.get("confidence", 0.0) or 0.0)
        cat_ambiguous = bool(cat_result.get("ambiguous"))

        if pred_category not in CATEGORY_TO_ATTRIBUTES and pred_category not in SPECIAL_TOP_LEVEL_CATEGORIES:
            pred_category = UNKNOWN_LABEL

        if pred_category in SPECIAL_TOP_LEVEL_CATEGORIES:
            if cat_conf >= AUTO_ACCEPT_CONFIDENCE and not cat_ambiguous:
                review_status = "auto_accept_candidate"
            elif cat_conf >= REVIEW_CONFIDENCE:
                review_status = "review_recommended"
            else:
                review_status = "manual_review_required"

            rows.append(
                {
                    "review_key": review_key,
                    "count": row.get("count"),
                    "manufacturers": row.get("manufacturers"),
                    "source_files": row.get("source_files"),
                    "initiators": row.get("initiators"),
                    "locations": row.get("locations"),
                    "years": row.get("years"),
                    "conditions_texts": row.get("conditions_texts"),
                    "pred_category": pred_category,
                    "pred_attribute": None,
                    "pred_confidence": cat_conf,
                    "pred_category_confidence": cat_conf,
                    "pred_attribute_confidence": None,
                    "pred_evidence_category": cat_result.get("evidence"),
                    "pred_evidence_attribute": None,
                    "pred_rationale_category": cat_result.get("rationale"),
                    "pred_rationale_attribute": None,
                    "pred_ambiguous": cat_ambiguous,
                    "pred_alt_category": cat_result.get("alternate_category"),
                    "pred_alt_attribute": None,
                    "exclude_from_table9_10": True,
                    "review_status": review_status,
                }
            )
            continue

        attr_result = llm.classify_attribute(
            review_key,
            pred_category,
            conditions_text=conditions_text,
        )

        pred_attribute = str(attr_result.get("attribute", "")).strip()
        attr_conf = float(attr_result.get("confidence", 0.0) or 0.0)
        attr_ambiguous = bool(attr_result.get("ambiguous"))

        final_conf = min(cat_conf, attr_conf)

        if pred_attribute == UNKNOWN_LABEL or not pred_attribute:
            pred_attribute_out = None
        else:
            pred_attribute_out = pred_attribute

        if final_conf >= AUTO_ACCEPT_CONFIDENCE and not (cat_ambiguous or attr_ambiguous):
            review_status = "auto_accept_candidate"
        elif final_conf >= REVIEW_CONFIDENCE:
            review_status = "review_recommended"
        else:
            review_status = "manual_review_required"

        rows.append(
            {
                "review_key": review_key,
                "count": row.get("count"),
                "manufacturers": row.get("manufacturers"),
                "source_files": row.get("source_files"),
                "initiators": row.get("initiators"),
                "locations": row.get("locations"),
                "years": row.get("years"),
                "conditions_texts": row.get("conditions_texts"),
                "pred_category": pred_category,
                "pred_attribute": pred_attribute_out,
                "pred_confidence": final_conf,
                "pred_category_confidence": cat_conf,
                "pred_attribute_confidence": attr_conf,
                "pred_evidence_category": cat_result.get("evidence"),
                "pred_evidence_attribute": attr_result.get("evidence"),
                "pred_rationale_category": cat_result.get("rationale"),
                "pred_rationale_attribute": attr_result.get("rationale"),
                "pred_ambiguous": cat_ambiguous or attr_ambiguous,
                "pred_alt_category": cat_result.get("alternate_category"),
                "pred_alt_attribute": attr_result.get("alternate_attribute"),
                "review_status": review_status,
                "attribute_unknown": pred_attribute_out is None,
                "exclude_from_table9_10": pred_category in {UNKNOWN_LABEL, DRIVER_MISTAKE_LABEL},
            }
        )

    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Table 7 LLM classification for all years defined in config.py."
    )
    parser.add_argument(
        "--model",
        default=MODEL_NAME,
        help="OpenAI model name",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip review_keys already present in the output file and append new results.",
    )
    parser.add_argument("--year", type=int,
                        help="Process only this year (default: all years in config.py).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    ROOT_DIR = Path(__file__).parent.parent
    import sys
    sys.path.insert(0, str(ROOT_DIR))
    from config import DISENGAGEMENT_YEARS

    years_to_run = DISENGAGEMENT_YEARS
    if args.year:
        years_to_run = [y for y in years_to_run if y["year"] == args.year]
        if not years_to_run:
            print(f"Year {args.year} not found in config.py")
            return 1

    for cfg in years_to_run:
        out_dir = ROOT_DIR / cfg["output_dir"]
        input_path = out_dir / "distinct_descriptions_review_key.csv"
        output_path = out_dir / "LLM_classification.csv"

        print(f"\n=== Year {cfg['year']} ===")
        review_key_df = pd.read_csv(input_path)

        required_cols = {"review_key"}
        missing = required_cols - set(review_key_df.columns)
        if missing:
            raise RuntimeError(f"Input CSV is missing required columns: {sorted(missing)}")

        # Resume mode: skip any review_keys already classified in the output file.
        existing_df = None
        if args.resume and output_path.exists():
            existing_df = pd.read_csv(output_path)
            already_done = set(existing_df["review_key"].dropna().unique())
            before = len(review_key_df)
            review_key_df = review_key_df[~review_key_df["review_key"].isin(already_done)].reset_index(drop=True)
            print(f"Resume: {len(already_done)} already classified, {len(review_key_df)} remaining of {before}.")

        if len(review_key_df) == 0:
            print("Nothing new to classify.")
            continue

        predictions_df = classify_distinct_review_keys(
            review_key_df=review_key_df,
            model_name=args.model,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)

        if existing_df is not None:
            predictions_df = pd.concat([existing_df, predictions_df], ignore_index=True)

        predictions_df.to_csv(output_path, index=False)
        print(f"Wrote predictions to {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
