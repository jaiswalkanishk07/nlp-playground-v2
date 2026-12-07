"""Small, inspectable NLP experiments. No model or result is hard-coded."""
from collections import Counter, defaultdict
from math import log, log10, sqrt, exp
import re
from bs4 import BeautifulSoup
from nltk import pos_tag
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import TreebankWordTokenizer


def words(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?|\d+", text.lower())


def documents(text):
    docs = [words(line) for line in text.splitlines() if line.strip()]
    if not docs or len(docs) > 25 or not all(docs):
        raise ValueError('Enter 1–25 nonempty English documents, one per line.')
    if len(set(w for d in docs for w in d)) > 100:
        raise ValueError('Use at most 100 distinct words for a readable matrix.')
    return docs


def mining(p):
    text = p['text']
    if p.get('html'):
        soup = BeautifulSoup(text, 'html.parser')
        for tag in soup(['script', 'style']):
            tag.decompose()
        text = soup.get_text(' ', strip=True)
    tokens = words(text)
    counts = Counter(tokens)
    patterns = {'words': r'\b[a-zA-Z]+\b', 'numbers': r'\d+', 'emails': r'\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b', 'hashtags': r'#[A-Za-z0-9_]+'}
    pattern = patterns[p.get('pattern', 'words')]
    matches = re.findall(pattern, text)
    rows = [[w, n, round(n / len(tokens), 4)] for w, n in counts.most_common(20)]
    return {'metrics': {'Characters': len(text), 'Tokens': len(tokens), 'Vocabulary': len(counts), 'Regex matches': len(matches)}, 'stages': [{'title': 'Extracted text', 'text': text}, {'title': 'Regex: ' + pattern, 'tokens': matches}, {'title': 'Token stream', 'tokens': tokens}], 'tables': [{'title': 'Frequency distribution (top 20)', 'headers': ['Term', 'Count', 'Relative frequency'], 'rows': rows}], 'chart': {'title': 'Most frequent terms', 'items': [[w,n] for w,n in counts.most_common(12)]}, 'note': 'Token counts use lowercase English words and numbers. HTML is parsed locally; no website requests are made.'}


def preprocessing(p):
    original = TreebankWordTokenizer().tokenize(p['text'])
    tokens = [w.lower() if p.get('lower', True) else w for w in original]
    clean = [w for w in tokens if not p.get('punct', True) or any(c.isalnum() for c in w)]
    stops = set(stopwords.words('english')) if p.get('stop') else set()
    filtered = [w for w in clean if w.lower() not in stops]
    mode = p.get('morph', 'none')
    tagged = pos_tag(filtered) if filtered and (p.get('pos') or mode == 'lemma') else []
    if mode == 'stem':
        stemmer = PorterStemmer()
        final = [stemmer.stem(w) for w in filtered]
    elif mode == 'lemma':
        lemmatizer = WordNetLemmatizer()
        tags = {'J': wordnet.ADJ, 'V': wordnet.VERB, 'N': wordnet.NOUN, 'R': wordnet.ADV}
        final = [lemmatizer.lemmatize(w, tags.get(t[0], wordnet.NOUN)) for w,t in tagged]
    else:
        final = filtered
    return {'metrics': {'Original tokens': len(original), 'Retained tokens': len(final), 'Removed tokens': len(original)-len(final)}, 'stages': [{'title': 'Treebank tokenization', 'tokens': original}, {'title': 'Case & punctuation', 'tokens': clean}, {'title': 'Stop-word filter', 'tokens': filtered}, {'title': 'Final output: '+mode, 'tokens': final}], 'tables': [{'title': 'Token transformations', 'headers': ['Before morphology','After morphology','POS (before morphology)'], 'rows': [[w,v,tagged[i][1] if tagged else '—'] for i,(w,v) in enumerate(zip(filtered,final))]}], 'chart': {'title': 'Tokens retained at each step','items': [['Original',len(original)],['Cleaned',len(clean)],['Filtered',len(filtered)],['Final',len(final)]]}, 'note': 'Stemming can produce nonwords; lemmatization uses POS-aware WordNet dictionary forms. POS tags refer to the filtered input.'}


def representation(p):
    docs = documents(p['text'])
    vocab = sorted(set(w for d in docs for w in d), key=lambda w: (-sum(d.count(w) for d in docs), w))
    counts = [Counter(d) for d in docs]
    mode = p.get('mode', 'tfidf')
    ids = {w:i+1 for i,w in enumerate(vocab)}
    df = {w:sum(w in d for d in counts) for w in vocab}
    idf = {w:log10(len(docs)/df[w]) for w in vocab}
    dtm = [[c[w] for w in vocab] for c in counts]
    matrix = [[c[w]/len(d)*idf[w] for w in vocab] for c,d in zip(counts,docs)] if mode == 'tfidf' else dtm
    tables = [{'title':'Vocabulary / document statistics','headers':['Term','ID','Corpus count','DF','IDF'], 'rows':[[w,ids[w],sum(c[w] for c in counts),df[w],round(idf[w],4)] for w in vocab]}]
    if mode == 'integer':
        size = int(p.get('length', 8))
        if not 1 <= size <= 40: raise ValueError('Padding length must be 1–40.')
        seqs = [[ids[w] for w in d] for d in docs]
        padded = [(s+[0]*size)[:size] for s in seqs]
        tables.append({'title':'Integer encoding & post-padding / truncation','headers':['Document','Token IDs','Fixed length IDs'],'rows':[[f'D{i+1}',str(s),str(t)] for i,(s,t) in enumerate(zip(seqs,padded))]})
    elif mode == 'onehot':
        tables.append({'title':'One-hot word vectors (ID 1 maps to column 1)','headers':['Word']+vocab,'rows':[[w]+[int(w==v) for v in vocab] for w in vocab], 'heatmap':True})
    else:
        tables.append({'title':'Document-term matrix' if mode=='bow' else 'TF-IDF matrix','headers':['Document']+vocab,'rows':[[f'D{i+1}']+[round(x,4) for x in row] for i,row in enumerate(matrix)], 'heatmap':True})
        def cosine(a,b):
            denom=sqrt(sum(x*x for x in a)*sum(y*y for y in b))
            return round(sum(x*y for x,y in zip(a,b))/denom,4) if denom else None
        labels=[f'D{i+1}' for i in range(len(docs))]
        tables.append({'title':'Cosine similarity (— = undefined zero vector)','headers':['Document']+labels,'rows':[[label]+[cosine(a,b) for b in matrix] for label,a in zip(labels,matrix)],'heatmap':True})
    return {'metrics':{'Documents':len(docs),'Vocabulary':len(vocab),'DTM dimensions':f'{len(docs)} × {len(vocab)}'}, 'stages':[{'title':f'D{i+1} tokens','tokens':d} for i,d in enumerate(docs)], 'tables':tables, 'chart':{'title':'Corpus term frequency','items':[[w,sum(c[w] for c in counts)] for w in vocab[:12]]},'note':'IDs start at 1; 0 is reserved for padding. TF = count / document length; IDF = log10(N / DF), without smoothing. Shared terms may receive zero weight.'}


def language(p):
    n=int(p.get('n',2))
    if n not in (1,2,3): raise ValueError('Select unigram, bigram or trigram.')
    docs=[words(line) for line in p['text'].splitlines() if words(line)]
    counts=Counter(tuple(d[i:i+n]) for d in docs for i in range(len(d)-n+1))
    if not counts: raise ValueError('Corpus has no n-grams of that size.')
    prompt=words(p.get('prompt',''))
    context=tuple(prompt[-(n-1):]) if n>1 else ()
    candidates={g[-1]:c for g,c in counts.items() if g[:-1]==context}
    total=sum(candidates.values())
    rows=[[w,c,round(c/total,6)] for w,c in sorted(candidates.items(),key=lambda x:(-x[1],x[0]))] if total else []
    best=rows[0][0] if rows else 'No observed continuation'
    return {'metrics':{'n':n,'Observed n-grams':sum(counts.values()),'Distinct n-grams':len(counts),'Context count':total},'stages':[{'title':'First document: sliding windows','tokens':[' '.join(d) for d in [tuple(docs[0][i:i+n]) for i in range(len(docs[0])-n+1)]]},{'title':'Context used','tokens':list(context) or ['∅ (unigram or empty context)']},{'title':'Most likely next word','text':best}], 'tables':[{'title':'N-gram counts (top 50)','headers':['N-gram','Count'],'rows':[[' '.join(g),c] for g,c in counts.most_common(50)]},{'title':'Conditional probability','headers':['Next word','Joint count','P(word | context)'],'rows':rows}], 'chart':{'title':'Next-word probability','items':[[r[0],r[2]] for r in rows[:12]],'probability':True},'note':'Maximum-likelihood estimates: count(context, word) / count(context followed by any word). Newlines separate documents; no cross-document n-grams, smoothing or unseen-word guesses.'}


def classification(p):
    def parse(text):
        result=[]
        for line in text.splitlines():
            if not line.strip(): continue
            label, sep, doc=line.partition('|')
            if not sep or not label.strip() or not words(doc): raise ValueError('Each labeled line must be label | document.')
            result.append((label.strip(),words(doc)))
        return result
    train=parse(p['text']); labels=sorted({l for l,d in train})
    if not 2<=len(labels)<=8 or len(train)>100: raise ValueError('Use 2–8 classes and at most 100 training documents.')
    alpha=float(p.get('alpha',1))
    if not 0.01<=alpha<=5: raise ValueError('Alpha must be between 0.01 and 5.')
    vocab=set(w for _,d in train for w in d)
    priors=Counter(l for l,d in train)
    counts=defaultdict(Counter)
    for label,d in train: counts[label].update(d)
    totals={l:sum(counts[l].values()) for l in labels}
    def prob(w,l): return (counts[l][w]+alpha)/(totals[l]+alpha*len(vocab))
    def predict(doc):
        known=[w for w in doc if w in vocab]
        scores={l:log(priors[l]/len(train))+sum(log(prob(w,l)) for w in known) for l in labels}
        shift=max(scores.values()); mass={l:exp(s-shift) for l,s in scores.items()}; norm=sum(mass.values())
        return max(labels,key=lambda l:scores[l]),scores,{l:mass[l]/norm for l in labels},known
    query=words(p.get('query','')); predicted,scores,posterior,known=predict(query)
    test=parse(p.get('test',''))
    if any(l not in labels for l,_ in test): raise ValueError('Test labels must exist in training data.')
    cm=Counter((l,predict(d)[0]) for l,d in test)
    tables=[{'title':'Class scores','headers':['Class','Documents','Prior','Log joint','Posterior'],'rows':[[l,priors[l],round(priors[l]/len(train),4),round(scores[l],4),round(posterior[l],6)] for l in labels]}, {'title':'Likelihoods for known input words','headers':['Token','Query count']+labels,'rows':[[w,c]+[round(prob(w,l),6) for l in labels] for w,c in Counter(known).items()]}]
    metrics={'Training documents':len(train),'Vocabulary':len(vocab),'Known query tokens':len(known),'Prediction':predicted if known else predicted+' (prior only)'}
    if test:
        metrics['Test accuracy']=f'{sum(cm[l,l] for l in labels)/len(test):.1%} ({len(test)} samples)'
        tables.append({'title':'Confusion matrix (actual ↓ / predicted →)','headers':['Actual']+labels,'rows':[[l]+[cm[l,k] for k in labels] for l in labels],'heatmap':True})
    return {'metrics':metrics,'stages':[{'title':'Query tokens','tokens':query},{'title':'Known tokens used in model','tokens':known},{'title':'Out-of-vocabulary (ignored)','tokens':[w for w in query if w not in vocab]}], 'tables':tables,'chart':{'title':'Class posterior probabilities','items':[[l,posterior[l]] for l in labels],'probability':True},'note':'Multinomial Naïve Bayes with additive smoothing. Log scores prevent underflow; probabilities are normalized across classes. Tiny editable training sets are for learning, not reliable real-world sentiment prediction.'}


EXPERIMENTS={'mining':mining,'preprocessing':preprocessing,'representation':representation,'language':language,'classification':classification}
