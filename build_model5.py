    import polars as pl
    import os

    DATA_DIR = "processed_data"

    NOTE_FEATURE_COLUMNS = [
        "symptom_oliguria", "symptom_edema", "symptom_dyspnea",
        "symptom_altered_mental", "symptom_fever", "symptom_nausea_vomiting",
        "symptom_chest_pain", "symptom_abdominal_pain",
        "exam_hypotension", "exam_tachycardia", "exam_jvd", "exam_rales",
        "context_sepsis", "context_post_surgical", "context_trauma",
        "context_dehydration", "context_contrast_exposure", "context_transplant",
        "context_cirrhosis_ascites", "med_note_nephrotoxic_other",
        "acuity_icu_at_admission", "acuity_intubated", "acuity_multi_organ",
    ]


    def main():
        print("=" * 60)
        print("Building Model 5 dataset (Model 4 + LLM note features)")
        print("=" * 60)

        # Load LLM-extracted features
        note_feat_path = os.path.join(DATA_DIR, "note_features.parquet")
        note_feats = pl.read_parquet(note_feat_path)
        print(f"  Note features: {note_feats.height} hadm_ids, "
            f"{len(NOTE_FEATURE_COLUMNS)} features")

        # Keep only hadm_id + feature columns
        keep_cols = ["hadm_id"] + [c for c in NOTE_FEATURE_COLUMNS if c in note_feats.columns]
        note_feats = note_feats.select(keep_cols)

        for split in ["train", "tune", "test"]:
            m4_path = os.path.join(DATA_DIR, f"model4_{split}.parquet")
            m5_path = os.path.join(DATA_DIR, f"model5_{split}.parquet")

            df = pl.read_parquet(m4_path)
            n_before = df.width

            # Left join: patients without notes get fill_null(0)
            df = df.join(note_feats, on="hadm_id", how="left")
            for col in NOTE_FEATURE_COLUMNS:
                if col in df.columns:
                    df = df.with_columns(pl.col(col).fill_null(0).cast(pl.Int8))

            # Verify no duplicate columns
            assert len(df.columns) == len(set(df.columns)), "Duplicate columns detected!"

            n_after = df.width
            n_with_note = df.filter(
                pl.col(NOTE_FEATURE_COLUMNS[0]) != 0
            ).height if NOTE_FEATURE_COLUMNS[0] in df.columns else 0

            df.write_parquet(m5_path)

            print(f"\n  {split.upper()}: {m4_path} → {m5_path}")
            print(f"    Rows: {df.height}")
            print(f"    Columns: {n_before} → {n_after} (+{n_after - n_before} note features)")
            print(f"    Rows with note data: {n_with_note} "
                f"({n_with_note / df.height * 100:.1f}%)")

        print(f"\nDone. Now train with: python train.py model5")


    if __name__ == "__main__":
        main()
