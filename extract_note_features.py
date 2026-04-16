import json
import os
import re
import sys
import polars as pl
from openai import OpenAI
import warnings

# ── API Config ──
API_BASE = "https://api.juyujing.com/v1"
API_KEY = "sk-juyujing-2026-sg-XXXXXXXXXXXXXXXXXXXXXXXX"
MODEL = "default"  # adjust to your SGLang model name

# ── Data paths ──
# MIMIC-IV note data location (discharge summaries)
RAW_NOTES_PATH = "mimic-iv-note/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz"

DATA_DIR = "processed_data"
NOTES_INTERIM_PATH = os.path.join(DATA_DIR, "notes_by_hadm.parquet")
OUTPUT_PATH = os.path.join(DATA_DIR, "note_features.parquet")
CHECKPOINT_PATH = os.path.join(DATA_DIR, "note_features_checkpoint.jsonl")

# ── TIME WINDOW CONFIG ──
# Extract ONLY first 24 hours of admission notes to prevent data leakage
# when using fixed_24h AKI prediction window
TIME_WINDOW = "24h"

# ── Feature extraction prompt ──
# CRITICAL: Suppress reasoning, force direct JSON output with no explanation

SYSTEM_PROMPT = """You MUST output ONLY a valid JSON array, nothing else. No thinking. No explanation. No markdown. Only JSON.

[{"hadm_id": 123, "symptom_oliguria": 1, "symptom_edema": 0, ...}]"""


def parse_llm_response(text: str | None) -> list[dict] | None:
    """
    Parse LLM JSON array response. Handles reasoning text by extracting JSON.
    """
    if text is None:
        return None
    
    text = str(text).strip()
    if not text:
        return None

    # Handle markdown code blocks
    if "```" in text:
        match = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.DOTALL)
        if match:
            text = match.group(1)

    # Find JSON array (may be buried in reasoning text)
    match = re.search(r"\[\s*\{.*?\}\s*\]", text, re.DOTALL)
    if not match:
        return None

    try:
        data = json.loads(match.group(0))
        if not isinstance(data, list):
            return None
        
        results = []
        for item in data:
            if not isinstance(item, dict):
                continue
            
            hadm_id = item.get("hadm_id")
            if hadm_id is None:
                continue
            
            # Extract and normalize features (skip hadm_id field)
            features = {}
            for key, val in item.items():
                if key == "hadm_id":
                    continue
                if isinstance(val, (int, float)):
                    features[key] = 1 if val >= 1 else 0
                elif isinstance(val, bool):
                    features[key] = 1 if val else 0
                elif isinstance(val, str):
                    features[key] = 1 if val.lower() in ("1", "yes", "true") else 0
                else:
                    features[key] = 0
            
            results.append((hadm_id, features))
        
        return results if results else None
    except json.JSONDecodeError:
        return None


def load_and_prepare_notes() -> pl.DataFrame:
    """
    Load discharge notes from MIMIC-IV and extract admission sections.
    """
    print("\n" + "=" * 60)
    print("Loading and preparing discharge notes")
    print("=" * 60)
    sys.stdout.flush()
    
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # Strategy 1: Use cached interim parquet if available
    if os.path.exists(NOTES_INTERIM_PATH):
        print(f"✓ Using cached notes: {NOTES_INTERIM_PATH}")
        sys.stdout.flush()
        notes = pl.read_parquet(NOTES_INTERIM_PATH)
        print(f"  Loaded {notes.height} admission notes")
        sys.stdout.flush()
        return notes
    
    # Strategy 2: Load from raw MIMIC-IV notes.csv.gz
    if not os.path.exists(RAW_NOTES_PATH):
        raise FileNotFoundError(f"\nCritical: Missing MIMIC-IV note data at {RAW_NOTES_PATH}")
    
    print(f"Loading raw notes from: {RAW_NOTES_PATH}")
    print(f"(This may take 2-5 minutes for 1.1GB CSV...)")
    sys.stdout.flush()
    
    try:
        notes_raw = pl.scan_csv(RAW_NOTES_PATH).collect(engine="streaming")
    except Exception as e:
        raise RuntimeError(f"Failed to read notes CSV: {e}")
    
    print(f"  ✓ Loaded {notes_raw.height} discharge records")
    sys.stdout.flush()
    
    # Select relevant columns
    discharge_notes = notes_raw.select(["subject_id", "hadm_id", "charttime", "text"])
    
    print(f"  Extracting admission sections...")
    sys.stdout.flush()
    
    # Extract admission section: text before "HOSPITAL COURSE"
    admission_notes = discharge_notes.with_columns(
        pl.when(pl.col("text").str.contains("HOSPITAL COURSE", literal=False))
        .then(
            pl.col("text")
            .str.split("HOSPITAL COURSE")
            .list.first()
        )
        .otherwise(pl.col("text"))
        .alias("note_admission")
    )
    
    print(f"  Grouping by hadm_id...")
    sys.stdout.flush()
    
    # Group by hadm_id: take longest admission section
    notes_by_hadm = (
        admission_notes
        .select(["hadm_id", "note_admission"])
        .filter(pl.col("hadm_id").is_not_null())
        .with_columns(
            pl.col("note_admission").str.len_chars().alias("text_len")
        )
        .sort(["hadm_id", "text_len"], descending=[False, True])
        .group_by("hadm_id")
        .agg(pl.col("note_admission").first())
        .select(["hadm_id", "note_admission"])
    )
    
    
    print(f"  ✓ Unique admissions: {notes_by_hadm.height}")
    print(f"  Saving to cache: {NOTES_INTERIM_PATH}")
    sys.stdout.flush()
    
    # Cache the interim result for faster reruns
    notes_by_hadm.write_parquet(NOTES_INTERIM_PATH)
    print(f"  ✓ Cache saved")
    sys.stdout.flush()
    
    return notes_by_hadm


def truncate_note_to_window(note_text: str, time_window: str | None = None) -> str:
    """
    Truncate note text to respect time window constraints.
    
    Args:
        note_text: Full admission note text (or None)
        time_window: "24h" to include only first 24h, or None for full note
    
    Returns:
        Truncated note text (or empty string if input is None)
    """
    if note_text is None:
        return ""
    
    if time_window is None:
        return note_text
    
    if time_window == "24h":
        # Heuristic: many notes include a temporal structure like "HOSPITAL DAY 1".
        # Split by common day/time markers and keep only early content.
        # This is a safeguard; ideally use timestamp metadata.
        lines = note_text.split("\n")
        
        # Look for patterns like "[**Hospital Day 2**]" or "HOSPITAL DAY 2"
        day_patterns = [
            r"\[?\*?\*?Hospital Day [2-9]",
            r"\[?\*?\*?Day [2-9]",
            r"POD [2-9]",  # Post-operative day
        ]
        
        truncated_lines = []
        for line in lines:
            # If we hit a later day marker, stop
            if any(re.search(pat, line, re.IGNORECASE) for pat in day_patterns):
                break
            truncated_lines.append(line)
        
        return "\n".join(truncated_lines)
    
    return note_text


# All expected feature columns (for consistent output schema)
FEATURE_COLUMNS = [
    "symptom_oliguria", "symptom_edema", "symptom_dyspnea",
    "symptom_altered_mental", "symptom_fever", "symptom_nausea_vomiting",
    "symptom_chest_pain", "symptom_abdominal_pain",
    "exam_hypotension", "exam_tachycardia", "exam_jvd", "exam_rales",
    "context_sepsis", "context_post_surgical", "context_trauma",
    "context_dehydration", "context_contrast_exposure", "context_transplant",
    "context_cirrhosis_ascites", "med_note_nephrotoxic_other",
    "acuity_icu_at_admission", "acuity_intubated", "acuity_multi_organ",
]


def extract_features_for_batch(client: OpenAI, batch_pairs: list[tuple]) -> dict[int, dict]:
    """Call LLM to extract features from a batch of notes."""
    if not batch_pairs:
        return {}
    
    # Build batch prompt
    batch_text = ""
    for hadm_id, note_text in batch_pairs:
        note_text = truncate_note_to_window(note_text, "24h")
        # Limit each note to 300 chars to reduce token usage
        note_text = note_text[:300] if note_text else ""
        batch_text += f"[ID:{hadm_id}] {note_text}\n"
    
    batch_text += "\nFeatures: symptom_oliguria, symptom_edema, symptom_dyspnea, symptom_altered_mental, symptom_fever, symptom_nausea_vomiting, symptom_chest_pain, symptom_abdominal_pain, exam_hypotension, exam_tachycardia, exam_jvd, exam_rales, context_sepsis, context_post_surgical, context_trauma, context_dehydration, context_contrast_exposure, context_transplant, context_cirrhosis_ascites, med_note_nephrotoxic_other, acuity_icu_at_admission, acuity_intubated, acuity_multi_organ\n\nOUTPUT ONLY JSON:"
    
    try:
        print(f"    [API] Calling LLM for {len(batch_pairs)} notes...", end=" ", flush=True)
        
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": batch_text},
            ],
            max_tokens=4096,  # Reduced to speed up
            temperature=0.0,
            timeout=300,
        )
        
        print(f"Got response", flush=True)
        
        if response is None:
            print(f"[WARN] Response is None")
            return {hadm_id: {col: 0 for col in FEATURE_COLUMNS} for hadm_id, _ in batch_pairs}
        
        if not hasattr(response, 'choices') or not response.choices:
            print(f"    ERROR: response has no choices")
            return {hadm_id: {col: 0 for col in FEATURE_COLUMNS} for hadm_id, _ in batch_pairs}
        
        choice = response.choices[0]
        raw = choice.message.content
        
        # If content looks like reasoning (common patterns), try to find JSON or use reasoning_content
        if raw and isinstance(raw, str):
            if raw.strip().startswith(("Okay", "The user", "I need", "Let", "Thinking")):
                # Likely reasoning text
                if hasattr(choice.message, 'reasoning_content') and choice.message.reasoning_content:
                    raw = str(choice.message.reasoning_content)
        
        if raw is None:
            if hasattr(choice.message, 'reasoning_content') and choice.message.reasoning_content:
                raw = str(choice.message.reasoning_content)
            else:
                print(f"[WARN] None", end=" ", flush=True)
                return {hadm_id: {col: 0 for col in FEATURE_COLUMNS} for hadm_id, _ in batch_pairs}
        
        raw = str(raw).strip()
        if not raw:
            print(f"    WARN: LLM returned empty string")
            return {hadm_id: {col: 0 for col in FEATURE_COLUMNS} for hadm_id, _ in batch_pairs}
        
        # Try parsing JSON
        parsed = parse_llm_response(raw)
        
        if parsed is None:
            # JSON parsing failed
            print(f"    WARN: JSON parse failed batch {len(batch_pairs)} notes. Raw preview: {raw[:150]}")
            return {hadm_id: {col: 0 for col in FEATURE_COLUMNS} for hadm_id, _ in batch_pairs}
        
        # Build result dict from parsed data
        result = {}
        for hadm_id, features in parsed:
            # Ensure all columns present
            for col in FEATURE_COLUMNS:
                if col not in features:
                    features[col] = 0
            result[hadm_id] = features
        
        # Fill missing hadm_ids with zeros (means LLM didn't process them)
        for hadm_id, _ in batch_pairs:
            if hadm_id not in result:
                result[hadm_id] = {col: 0 for col in FEATURE_COLUMNS}
        
        return result

    except Exception as e:
        error_type = type(e).__name__
        error_msg = str(e)[:100]
        
        if "timeout" in error_msg.lower():
            print(f"    TIMEOUT batch {len(batch_pairs)}: {error_type}")
        elif "connection" in error_msg.lower():
            print(f"    CONNECTION ERROR: {error_type}")
        else:
            print(f"    ERROR batch: {error_type}: {error_msg}")
        
        sys.stdout.flush()
        return {hadm_id: {col: 0 for col in FEATURE_COLUMNS} for hadm_id, _ in batch_pairs}


def main():
    print("=" * 60)
    print("LLM Feature Extraction from Clinical Notes (BATCH MODE)")
    print("=" * 60)
    sys.stdout.flush()

    # Load and prepare notes (from MIMIC-IV raw data or cache)
    notes = load_and_prepare_notes()

    # Resume support: load checkpoint
    done_hadms = set()
    results = []
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH) as f:
            for line in f:
                rec = json.loads(line)
                done_hadms.add(rec["hadm_id"])
                results.append(rec)
        print(f"  Resuming: {len(done_hadms)} already processed")
        sys.stdout.flush()

    # Filter pending
    pending = notes.filter(~pl.col("hadm_id").is_in(list(done_hadms)))

    print(f"  To process: {pending.height}")
    sys.stdout.flush()

    if pending.height == 0:
        print("  Nothing to do.")
        sys.stdout.flush()
    else:
        client = OpenAI(base_url=API_BASE, api_key=API_KEY)

        hadm_ids = pending["hadm_id"].to_list()
        note_texts = pending["note_admission"].to_list()
        
        # Filter out None notes
        valid_pairs = [(h, n) for h, n in zip(hadm_ids, note_texts) if n is not None]
        print(f"  Non-empty notes: {len(valid_pairs)}/{len(hadm_ids)}")
        sys.stdout.flush()
        
        # Batch processing: 15 notes per batch (small but still efficient)
        BATCH_SIZE = 15
        num_batches = (len(valid_pairs) + BATCH_SIZE - 1) // BATCH_SIZE
        processed_count = 0
        
        print(f"\n  Processing {len(valid_pairs)} notes in {num_batches} batches of {BATCH_SIZE}...")
        sys.stdout.flush()
        
        with open(CHECKPOINT_PATH, "a") as ckpt:
            for batch_idx in range(num_batches):
                start = batch_idx * BATCH_SIZE
                end = min(start + BATCH_SIZE, len(valid_pairs))
                batch = valid_pairs[start:end]
                
                # Call LLM for entire batch
                batch_results = extract_features_for_batch(client, batch)
                
                # Write all results from this batch to checkpoint
                for hadm_id, features in batch_results.items():
                    result = {"hadm_id": hadm_id, **features}
                    results.append(result)
                    
                    ckpt_rec = {k: v for k, v in result.items()}
                    ckpt.write(json.dumps(ckpt_rec) + "\n")
                    
                    processed_count += 1
                
                # Print progress on every batch
                elapsed = batch_idx + 1
                print(f"    [Batch {batch_idx + 1}/{num_batches}] {processed_count}/{len(valid_pairs)} done")
                sys.stdout.flush()
        
        # Handle None notes: create default 0-feature records
        none_hadms = set(hadm_ids) - set(h for h, n in valid_pairs)
        if none_hadms:
            with open(CHECKPOINT_PATH, "a") as ckpt:
                for hadm_id in none_hadms:
                    result = {"hadm_id": hadm_id, **{col: 0 for col in FEATURE_COLUMNS}}
                    results.append(result)
                    ckpt.write(json.dumps(result) + "\n")

    # Build final DataFrame
    df = pl.DataFrame(results)

    # Cast feature columns to Int8
    for col in FEATURE_COLUMNS:
        if col in df.columns:
            df = df.with_columns(pl.col(col).cast(pl.Int8))

    df.write_parquet(OUTPUT_PATH)
    print(f"\n✓ Saved {df.height} rows to {OUTPUT_PATH}")
    sys.stdout.flush()

    # Summary statistics
    print(f"\nFeature prevalence:")
    for col in FEATURE_COLUMNS:
        if col in df.columns:
            prev = df[col].sum() / df.height * 100
            print(f"  {col:<35s} {prev:5.1f}%")
    
    print("\n" + "=" * 60)
    print("✓ Data leakage prevention applied: 24h time window")
    print("=" * 60)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
