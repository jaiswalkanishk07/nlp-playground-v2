
import re
from collections import Counter
from math import log, log10, sqrt, exp

from bs4 import BeautifulSoup
from nltk import pos_tag
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import TreebankWordTokenizer


def words(text):
    return re.findall(
        r"[a-z]+(?:'[a-z]+)?|\d+", text.lower()
    )


def stage(title, tokens):
    return {
        'title': title,
        'tokens': tokens
    }


def table(title, headers, rows, heatmap=False):
    return {
        'title': title,
        'headers': headers,
        'rows': rows,
        'heatmap': heatmap
    }


def result(metrics, stages, tables, title, items,
           note, probability=False):

    return {
        'metrics': metrics,
        'stages': stages,
        'tables': tables,
        'chart': {
            'title': title,
            'items': items,
            'probability': probability
        },
        'note': note
    }


def mining(p):
    text = p['text']

    # Extract text from HTML if requested
    if p.get('html'):
        soup = BeautifulSoup(text, 'html.parser')

        for tag in soup(['script', 'style']):
            tag.decompose()

        text = soup.get_text(' ', strip=True)

    tokens = words(text)
    counts = Counter(tokens)

    patterns = {
        'words': r'\b[a-zA-Z]+\b',
        'numbers': r'\d+',
        'emails': r'\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b',
        'hashtags': r'#[A-Za-z0-9_]+'
    }

    pattern = patterns[p.get('pattern', 'words')]
    matches = re.findall(pattern, text)

    rows = []

    for word, count in counts.most_common(20):
        frequency = count / len(tokens)
        rows.append([word, count, round(frequency, 4)])

    return result(
        {
            'Characters': len(text),
            'Tokens': len(tokens),
            'Vocabulary': len(counts),
            'Regex matches': len(matches)
        },
        [
            {'title': 'Extracted text', 'text': text},
            stage('Regex: ' + pattern, matches),
            stage('Token stream', tokens)
        ],
        [
            table('Word frequency',
                  ['Word', 'Count', 'Relative frequency'],
                  rows)
        ],
        'Most frequent words',
        counts.most_common(12),
        'Frequency = count / total tokens.'
    )


def preprocessing(p):
    original = TreebankWordTokenizer().tokenize(p['text'])

    clean = []

    # Lowercase and punctuation removal
    for word in original:

        if p.get('lower', True):
            word = word.lower()

        if p.get('punct', True):
            if not any(c.isalnum() for c in word):
                continue

        clean.append(word)

    # Remove stop words
    filtered = clean

    if p.get('stop'):
        stops = set(stopwords.words('english'))
        filtered = [w for w in clean if w.lower() not in stops]

    mode = p.get('morph', 'none')

    tags = []

    if filtered and (p.get('pos') or mode == 'lemma'):
        tags = pos_tag(filtered)

    stemmer = PorterStemmer()
    lemma = WordNetLemmatizer()
    final = []

    # Apply stemming or lemmatization
    for i, word in enumerate(filtered):

        if mode == 'stem':
            word = stemmer.stem(word)

        elif mode == 'lemma':
            tag = tags[i][1][0]

            wordnet_tags = {
                'J': 'a',
                'V': 'v',
                'N': 'n',
                'R': 'r'
            }

            word = lemma.lemmatize(
                word, wordnet_tags.get(tag, 'n')
            )

        final.append(word)

    rows = []

    for i, word in enumerate(filtered):
        rows.append([
            word,
            final[i],
            tags[i][1] if tags else '—'
        ])

    return result(
        {
            'Original tokens': len(original),
            'Retained tokens': len(final),
            'Removed tokens': len(original) - len(final)
        },
        [
            stage('Tokenization', original),
            stage('Cleaning', clean),
            stage('Stop-word filtering', filtered),
            stage('Final output: ' + mode, final)
        ],
        [
            table('Word transformations',
                  ['Before', 'After', 'POS'], rows)
        ],
        'Tokens at each step',
        [
            ('Original', len(original)),
            ('Clean', len(clean)),
            ('Filtered', len(filtered)),
            ('Final', len(final))
        ],
        'Stemming cuts words; lemmatization uses dictionary forms and POS.'
    )


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))

    length = sqrt(
        sum(x * x for x in a) *
        sum(y * y for y in b)
    )

    return round(dot / length, 4) if length else None


def representation(p):

    # Each line represents one document
    docs = [
        words(line) for line in p['text'].splitlines()
        if line.strip()
    ]

    if not docs or len(docs) > 25 or not all(docs):
        raise ValueError('Enter 1-25 nonempty documents.')

    total = Counter()

    for doc in docs:
        total.update(doc)

    vocab = sorted(total, key=lambda w: (-total[w], w))

    if len(vocab) > 100:
        raise ValueError('Use at most 100 distinct words.')

    ids = {w: i+1 for i, w in enumerate(vocab)}

    # Document frequency and inverse document frequency
    df = {w: sum(w in doc for doc in docs) for w in vocab}
    idf = {w: log10(len(docs) / df[w]) for w in vocab}

    stats = [
        [w, ids[w], total[w], df[w], round(idf[w], 4)]
        for w in vocab
    ]

    tables = [
        table('Vocabulary',
              ['Word', 'ID', 'Count', 'DF', 'IDF'], stats)
    ]

    mode = p.get('mode', 'tfidf')
    labels = [f'D{i+1}' for i in range(len(docs))]

    # Integer encoding and padding
    if mode == 'integer':

        size = int(p.get('length', 8))

        if not 1 <= size <= 40:
            raise ValueError('Padding length must be 1-40.')

        rows = []

        for label, doc in zip(labels, docs):
            seq = [ids[w] for w in doc]
            padded = (seq + [0] * size)[:size]

            rows.append([label, str(seq), str(padded)])

        tables.append(
            table('Integer encoding',
                  ['Document', 'IDs', 'Padded IDs'], rows)
        )

    # One-hot encoding
    elif mode == 'onehot':

        rows = []

        for word in vocab:
            vector = [int(word == v) for v in vocab]
            rows.append([word] + vector)

        tables.append(
            table('One-hot encoding',
                  ['Word'] + vocab, rows, True)
        )

    # Bag of Words and TF-IDF
    else:
        matrix = []

        for doc in docs:
            row = []

            for word in vocab:
                count = doc.count(word)
                value = count

                if mode == 'tfidf':
                    value = count / len(doc) * idf[word]

                row.append(value)

            matrix.append(row)

        rows = [
            [label] + [round(v, 4) for v in row]
            for label, row in zip(labels, matrix)
        ]

        tables.append(
            table(mode.upper() + ' matrix',
                  ['Document'] + vocab, rows, True)
        )

        rows = [
            [label] + [cosine(a, b) for b in matrix]
            for label, a in zip(labels, matrix)
        ]

        tables.append(
            table('Cosine similarity (— = zero vector)',
                  ['Document'] + labels, rows, True)
        )

    return result(
        {'Documents': len(docs), 'Vocabulary': len(vocab)},
        [stage(label + ' tokens', doc)
         for label, doc in zip(labels, docs)],
        tables,
        'Corpus frequency',
        total.most_common(12),
        'TF = count / length; IDF = log10(N / DF). Zero is padding.'
    )


def language(p):

    n = int(p.get('n', 2))

    if n not in (1, 2, 3):
        raise ValueError('Choose 1, 2 or 3.')

    docs = [
        words(line) for line in p['text'].splitlines()
        if words(line)
    ]

    counts = Counter()

    # Generate n-grams using a sliding window
    for doc in docs:

        for i in range(len(doc) - n + 1):
            gram = tuple(doc[i:i+n])
            counts[gram] += 1

    if not counts:
        raise ValueError('Corpus is too short for this n-gram.')

    prompt = words(p.get('prompt', ''))

    context = tuple(prompt[-(n-1):]) if n > 1 else ()

    candidates = Counter()

    # Find words that follow the given context
    for gram, count in counts.items():

        if gram[:-1] == context:
            candidates[gram[-1]] += count

    total = sum(candidates.values())
    rows = []

    # Calculate next-word probabilities
    for word, count in candidates.most_common():

        probability = count / total
        rows.append([word, count, round(probability, 6)])

    best = rows[0][0] if rows else 'No observed continuation'

    windows = [
        ' '.join(docs[0][i:i+n])
        for i in range(len(docs[0])-n+1)
    ]

    return result(
        {
            'n': n,
            'Observed n-grams': sum(counts.values()),
            'Context count': total
        },
        [
            stage('Sliding windows (first document)', windows),
            stage('Context', list(context)),
            {'title': 'Next word', 'text': best}
        ],
        [
            table('N-gram counts', ['N-gram', 'Count'],
                  [[' '.join(g), c]
                   for g, c in counts.most_common(50)]),

            table('Conditional probability',
                  ['Word', 'Count', 'Probability'], rows)
        ],
        'Next-word probability',
        [(r[0], r[2]) for r in rows[:12]],
        'Probability = continuation count / context count. No smoothing.',
        True
    )


def labeled_docs(text):

    docs = []

    for line in text.splitlines():

        if not line.strip():
            continue

        label, sep, doc = line.partition('|')

        if not sep or not label.strip() or not words(doc):
            raise ValueError('Use label | document on each line.')

        docs.append((label.strip(), words(doc)))

    return docs


def classification(p):

    # STEP 1: Prepare training data
    train = labeled_docs(p['text'])

    priors = Counter(label for label, doc in train)
    labels = sorted(priors)

    if not 2 <= len(labels) <= 8 or len(train) > 100:
        raise ValueError('Use 2-8 classes and at most 100 documents.')

    alpha = float(p.get('alpha', 1))

    if not 0.01 <= alpha <= 5:
        raise ValueError('Alpha must be 0.01-5.')

    counts = {label: Counter() for label in labels}
    vocab = set()

    # STEP 2: Count words belonging to each class
    for label, doc in train:
        counts[label].update(doc)
        vocab.update(doc)

    totals = {
        label: sum(counts[label].values())
        for label in labels
    }

    # STEP 3: Calculate word likelihood
    def likelihood(word, label):

        numerator = counts[label][word] + alpha
        denominator = totals[label] + alpha * len(vocab)

        return numerator / denominator

    # STEP 4: Predict a class
    def predict(tokens):

        scores = {}

        for label in labels:

            prior = priors[label] / len(train)
            score = log(prior)

            for word in tokens:

                if word in vocab:
                    score += log(likelihood(word, label))

            scores[label] = score

        return max(scores, key=scores.get), scores

    query = words(p.get('query', ''))

    known = [w for w in query if w in vocab]

    prediction, scores = predict(known)

    # STEP 5: Convert scores into probabilities
    largest = max(scores.values())

    weights = {
        label: exp(scores[label] - largest)
        for label in labels
    }

    posterior = {
        label: weights[label] / sum(weights.values())
        for label in labels
    }

    rows = [
        [
            label,
            priors[label],
            round(priors[label] / len(train), 4),
            round(scores[label], 4),
            round(posterior[label], 6)
        ]
        for label in labels
    ]

    evidence = [
        [w, c] + [round(likelihood(w, l), 6) for l in labels]
        for w, c in Counter(known).items()
    ]

    tables = [
        table('Class scores',
              ['Class', 'Documents', 'Prior',
               'Log joint', 'Posterior'], rows),

        table('Word likelihoods',
              ['Word', 'Count'] + labels, evidence)
    ]

    metrics = {
        'Training documents': len(train),
        'Vocabulary': len(vocab),
        'Known query tokens': len(known),
        'Prediction': prediction if known else prediction + ' (prior only)'
    }

    # STEP 6: Evaluate using separate test data
    test = labeled_docs(p.get('test', ''))

    if test:

        cm = Counter()

        for actual, doc in test:

            if actual not in labels:
                raise ValueError('Unknown test label.')

            predicted, _ = predict(doc)

            cm[actual, predicted] += 1

        correct = sum(cm[l, l] for l in labels)

        metrics['Test accuracy'] = (
            f'{correct / len(test):.1%} ({len(test)} samples)'
        )

        tables.append(
            table(
                'Confusion matrix',
                ['Actual'] + labels,
                [[l] + [cm[l, k] for k in labels] for l in labels],
                True
            )
        )

    return result(
        metrics,
        [
            stage('Query', query),
            stage('Known words', known),
            stage('Unknown words (ignored)',
                  [w for w in query if w not in vocab])
        ],
        tables,
        'Class probabilities',
        list(posterior.items()),
        'Multinomial Naïve Bayes with additive smoothing; toy dataset only.',
        True
    )


# Connect experiment names to Python functions
EXPERIMENTS = {
    'mining': mining,
    'preprocessing': preprocessing,
    'representation': representation,
    'language': language,
    'classification': classification
}
