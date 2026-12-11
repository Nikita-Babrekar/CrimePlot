
import pandas as pd


def load_dataset(file_path):
    """Load the raw crime dataset."""
    return pd.read_csv(file_path, low_memory=False)


def clean_dataset(df):

    df = df.copy()

    original_rows = len(df)

    # Standardise column names
    df.columns = df.columns.str.strip()

    # Remove duplicate incident IDs
    if "ID" in df.columns:
        df.drop_duplicates(subset=["ID"], inplace=True)

    # Convert date column
    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    # Convert geographical columns
    for column in ["Latitude", "Longitude"]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Remove records without valid dates
    df.dropna(subset=["Date"], inplace=True)

    # Remove invalid geographic coordinates
    if "Latitude" in df.columns and "Longitude" in df.columns:

        valid_coordinates = (
            df["Latitude"].between(-90, 90) &
            df["Longitude"].between(-180, 180) &
            df["Latitude"].notna() &
            df["Longitude"].notna()
        )

        # Keep records without coordinates for non-map analysis
        invalid_coordinates = (
            df["Latitude"].notna() &
            df["Longitude"].notna() &
            ~valid_coordinates
        )

        df = df[~invalid_coordinates].copy()

    # Standardise text columns
    text_columns = [
        "Primary Type",
        "Description",
        "Location Description",
        "District",
        "Community Area"
    ]

    for column in text_columns:
        if column in df.columns:
            df[column] = (
                df[column]
                .fillna("Unknown")
                .astype(str)
                .str.strip()
                .str.upper()
            )

    # Standardise arrest and domestic fields
    for column in ["Arrest", "Domestic"]:
        if column in df.columns:
            df[column] = df[column].fillna(False).astype(bool)

    final_rows = len(df)

    # Data quality report
    report = {
        "Original Records": original_rows,
        "Final Records": final_rows,
        "Records Removed": original_rows - final_rows,
        "Missing Values Remaining": int(df.isnull().sum().sum()),
        "Duplicate IDs": (
            int(df["ID"].duplicated().sum())
            if "ID" in df.columns else 0
        ),
        "Valid Coordinates": (
            int(
                df["Latitude"].notna().mul(
                    df["Longitude"].notna()
                ).sum()
            )
            if "Latitude" in df.columns else 0
        )
    }

    return df, report


def save_cleaned_data(df, output_path):
    """Save cleaned dataset."""
    df.to_csv(output_path, index=False)
    return output_path
