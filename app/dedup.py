"""Near-copies: the same request shared again with a few words changed."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

NEAR_COPY = 0.9  # cosine similarity of character n-grams above which two messages count as the same request


def near_copy_groups(texts, threshold=NEAR_COPY):
    """For every message, the index of the first earlier message that is nearly identical (itself if none)."""
    group = list(range(len(texts)))
    if len(texts) < 2:
        return group
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(texts)
    for start in range(0, len(texts), 500):
        sim = (X[start:start + 500] @ X.T).toarray()
        for r, i in enumerate(range(start, min(start + 500, len(texts)))):
            if group[i] != i:
                continue
            for j in np.nonzero(sim[r, i + 1:] >= threshold)[0] + i + 1:
                if group[j] == j:
                    group[j] = i
    return group
