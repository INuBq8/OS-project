import pandas as pd
import numpy as np
# Function to preprocess the data by mapping catagorical columns and normalizing numeric columns
def data_preprocess(df, target_col=[], samples=0, no_norm_col=[], drop_nonpositive=False):
    df = df[target_col].copy() if target_col else df.copy()

    # detect original dtypes once
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    num_cols = df.select_dtypes(include=['number']).columns.tolist()

    # ----- CATEGORICAL → ONE-HOT (fit categories on TRAIN) -----
    cat_mapping = {}
    for col in cat_cols:
        cats = pd.Categorical(df[col]).categories
        cat_mapping[col] = cats

    dummies = []
    for col in cat_cols:
        ctype = pd.api.types.CategoricalDtype(categories=cat_mapping[col])
        s = df[col].astype(ctype)
        d = pd.get_dummies(s, prefix=col, prefix_sep="=", dtype="float64")
        dummies.append(d)

    if dummies:
        df = pd.concat([df.drop(columns=cat_cols), *dummies], axis=1)

    # ----- OPTIONAL: drop non-positive numeric rows (on original numeric) -----
    if drop_nonpositive and num_cols:
        df = df[(df[num_cols] > 0).all(axis=1)]

    # ----- SCALE ONLY the ORIGINAL numeric columns -----
    num_mapping = {}
    if num_cols:
        df.loc[:, num_cols] = df.loc[:, num_cols].astype('float64')
        for col in num_cols:
            min_val = df[col].min()
            max_val = df[col].max()
            rng = max_val - min_val
            df.loc[:, col] = 0.0 if rng == 0 else (df[col] - min_val) / rng
            num_mapping[col] = (min_val, max_val)

    if samples:
        df = df.sample(n=samples, random_state=42)

    # record final processed train columns to align test
    feature_cols = df.columns.tolist()

    mapping = {
        'catagorical': cat_mapping,     # dict: col -> Index(categories) from TRAIN
        'numeric': num_mapping,         # dict: col -> (min, max) from TRAIN
        'feature_cols': feature_cols    # exact processed TRAIN column order
    }
    return df, mapping

def apply_mapping(df, mapping):
    df = df.copy()

    # ----- rebuild one-hots with TRAIN categories -----
    cat_mapping = mapping['catagorical']
    cat_cols = list(cat_mapping.keys())
    dummies = []
    for col in cat_cols:
        ctype = pd.api.types.CategoricalDtype(categories=cat_mapping[col])
        s = df[col].astype(ctype)  # unseen categories -> NaN
        d = pd.get_dummies(s, prefix=col, prefix_sep="=", dtype="float64")

        # ensure all one-hot columns that existed in TRAIN are present
        expected = [c for c in mapping['feature_cols'] if c.startswith(f"{col}=")]
        d = d.reindex(columns=expected, fill_value=0.0)
        dummies.append(d)

    if dummies:
        df = pd.concat([df.drop(columns=cat_cols), *dummies], axis=1)
    else:
        # no categorical columns in mapping; leave df as is
        pass

    # ----- numeric scaling with TRAIN stats -----
    for col, (min_val, max_val) in mapping['numeric'].items():
        if col in df.columns:
            df.loc[:, col] = df[col].astype('float64')
            rng = max_val - min_val
            df.loc[:, col] = 0.0 if rng == 0 else (df[col] - min_val) / rng

    # ----- final alignment to TRAIN processed columns -----
    df = df.reindex(columns=mapping['feature_cols'], fill_value=0.0)

    return df

def clean_df(df, cols_to_check, treat_zero_as_missing=True):
    df = df.copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    if treat_zero_as_missing:
        num_cols = df.select_dtypes(include=['number']).columns.intersection(cols_to_check)
        for c in num_cols:
            df.loc[df[c] == 0, c] = np.nan
    # drop rows with NaN in required columns (features + target)
    return df.dropna(subset=cols_to_check)

# Function to visualize the data
def data_visualization(df, target_col=""):
    # Visualize the data
    import matplotlib.pyplot as plt
    df.hist(bins=50, figsize=(20, 15))
    plt.show()
    # show all columns vs target column
    if target_col != "":
        try:
            for col in df.columns:
                if col != target_col:
                    df.plot(kind='scatter', x=col, y=target_col)
                    plt.show()
        except: # if the target column is not found
            print("Target column not found")


# a function that denomrlized the data using the mapping
def denormlize_data(df, mapping, no_norm_col=[]):
    # ignore the columns that did not get normalized
    if len(no_norm_col) != 0:
        for col in no_norm_col:
            temp_df = df[col]
            df = df.drop(col, axis=1)
    # Denormalize numeric columns
    for col in mapping['numeric']:
        df[col] = df[col] * (mapping['numeric'][col][1] - mapping['numeric'][col][0]) + mapping['numeric'][col][0]
    # Denormalize categorical columns
    for col in mapping['catagorical']:
        # Reverse the mapping, turn into integer before mapping
        df[col] = df[col].apply(lambda x: int(x))
        df[col] = df[col].apply(lambda x: mapping['catagorical'][col][x])
    # add the columns that did not get normalized
    if len(no_norm_col) != 0:
        for col in no_norm_col:
            df.insert(0, col, temp_df)
    return df




if __name__ == '__main__':
    # Load the data
    df = pd.read_csv('processes_datasets.csv')
    # Preprocess the data
    df , mapping = data_preprocess(df, target_col=[
    'SubmitTime', 'WaitTime', 'AverageCPUTimeUsed', 'Used Memory',
    'ReqTime: ', 'ReqMemory', 'Status', 'UserID', 'RunTime '
], samples=100)
    # Visualize the data
    data_visualization(df, 'RunTime ')
    print(df)
    print(mapping)
    df.to_csv('Modified_Process_dataset.csv', index=False)
    # Denormalize the data
    df = denormlize_data(df, mapping)
    print(df)