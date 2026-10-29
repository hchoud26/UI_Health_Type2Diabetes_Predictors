from sklearn.model_selection import train_test_split

testSize = 0.3
randomState = 42


def getSplit(df):
    """One shared stratified split so every model is scored on the same test rows."""
    return train_test_split(df, test_size=testSize, random_state=randomState, stratify=df["Diabetes_012"])