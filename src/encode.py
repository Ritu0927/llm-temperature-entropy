"""Optional local check of the runner's default text encoding."""
import re
import string
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def encode(text):
    sentences = re.split(r'(?<=[.!?])\s+', ' '.join(text.split()))
    if not sentences[0]:
        return ''
    features = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5)).fit_transform(sentences)
    similarity = cosine_similarity(features)
    alphabet = string.ascii_uppercase + string.ascii_lowercase + string.digits
    labels = [''] * len(sentences)
    cluster = 0
    for i in range(len(labels)):
        if labels[i]:
            continue
        for j in range(i, len(labels)):
            if not labels[j] and (i == j or similarity[i, j] >= .45):
                labels[j] = alphabet[cluster] if cluster < len(alphabet) else '_'
        cluster += 1
    return ''.join(labels)


if __name__ == '__main__':
    import csv
    with open(sys.argv[1], encoding='utf-8', newline='') as f:
        matches = [encode(row['Text_Response']) == row['symbol_sequence'] for row in csv.DictReader(f)]
    print(sum(matches), 'of', len(matches), 'sequences matched')
    sys.exit(0 if matches and all(matches) else 1)
