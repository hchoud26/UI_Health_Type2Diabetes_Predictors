from sklearn.model_selection import train_test_split

testSize = 0.3
randomState = 42


def getSplit(df):
    """One shared stratified split so every model is scored on the same test rows."""
    return train_test_split(df, test_size=testSize, random_state=randomState, stratify=df["Diabetes_012"])


def splitsFromColumn(df):
    """train / val / test rows exactly as assigned by utils/cleaning/final_data.py (the `split` column).
    Every model should use this instead of splitting on its own."""
    return tuple(df[df["split"] == s].copy() for s in ("train", "val", "test"))