import os
import math
from typing import Dict, List, Tuple, Set
import nltk
from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)


class ToySearchEngine:
    def __init__(self, corpus_root: str = './US_Inaugural_Addresses'):
        self.corpus_root = corpus_root
        self.tokenizer = RegexpTokenizer(r'[a-zA-Z]+')
        self.stop_words: Set[str] = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()

        self.doc_tokens: Dict[str, List[str]] = {}
        self.tf: Dict[str, Dict[str, int]] = {}
        self.df: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.tfidf_norm: Dict[str, Dict[str, float]] = {}
        self.postings: Dict[str, List[Tuple[str, float]]] = {}
        self.N: int = 0

        if os.path.exists(self.corpus_root):
            self._build_index()

    def _preprocess(self, text: str) -> List[str]:
        text = text.lower()
        tokens = self.tokenizer.tokenize(text)
        return [self.stemmer.stem(t) for t in tokens if t not in self.stop_words]

    def _build_index(self) -> None:
        for filename in os.listdir(self.corpus_root):
            if filename.endswith('.txt'):
                file_path = os.path.join(self.corpus_root, filename)
                try:
                    with open(file_path, 'r', encoding='windows-1252') as f:
                        tokens = self._preprocess(f.read())
                except IOError as e:
                    print(f"Error reading {filename}: {e}")
                    continue

                self.doc_tokens[filename] = tokens
                self.tf[filename] = {}

                for t in tokens:
                    self.tf[filename][t] = self.tf[filename].get(t, 0) + 1

                for t in set(tokens):
                    self.df[t] = self.df.get(t, 0) + 1

        self.N = len(self.doc_tokens)
        if self.N == 0:
            return

        for t, freq in self.df.items():
            self.idf[t] = math.log10(self.N / freq)

        for doc, term_counts in self.tf.items():
            vec = {}
            length = 0.0

            for t, count in term_counts.items():
                w = (1 + math.log10(count)) * self.idf[t]
                vec[t] = w
                length += w * w

            length = math.sqrt(length)
            if length != 0:
                for t in vec:
                    vec[t] /= length
            self.tfidf_norm[doc] = vec

        for doc, vec in self.tfidf_norm.items():
            for t, w in vec.items():
                self.postings.setdefault(t, []).append((doc, w))

        for t in self.postings:
            self.postings[t].sort(key=lambda x: x[1], reverse=True)

    def get_idf(self, token: str) -> float:
        token = self.stemmer.stem(token.lower())
        return self.idf.get(token, -1.0)

    def get_weight(self, filename: str, token: str) -> float:
        token = self.stemmer.stem(token.lower())
        return self.tfidf_norm.get(filename, {}).get(token, 0.0)

    def query(self, qstring: str) -> Tuple[str, float]:
        tokens = self._preprocess(qstring)
        if not tokens:
            return ("None", 0.0)

        qtf = {t: tokens.count(t) for t in tokens if t in self.idf}
        if not qtf:
            return ("None", 0.0)

        qvec = {}
        length = 0.0
        for t, c in qtf.items():
            w = (1 + math.log10(c)) * self.idf[t]
            qvec[t] = w
            length += w * w

        length = math.sqrt(length)
        if length > 0:
            for t in qvec:
                qvec[t] /= length

        top10 = {t: self.postings[t][:10] for t in qvec if t in self.postings}
        scores: Dict[str, float] = {}
        upper_bounds: Dict[str, float] = {}

        for d in self.tfidf_norm:
            actual = 0.0
            upper = 0.0

            for t in qvec:
                wtq = qvec[t]
                plist = top10.get(t, [])

                found = False
                for doc, wtd in plist:
                    if doc == d:
                        actual += wtq * wtd
                        found = True
                        break

                if not found and plist:
                    upper += wtq * plist[-1][1]

            scores[d] = actual
            upper_bounds[d] = actual + upper

        best_doc = max(scores, key=lambda k: scores[k])

        for d in scores:
            if d != best_doc and scores[best_doc] < upper_bounds[d]:
                return ("fetch more", 0.0)

        return (best_doc, scores[best_doc])


_engine = ToySearchEngine()
def getidf(token): return _engine.get_idf(token)
def getweight(filename, token): return _engine.get_weight(filename, token)
def query(qstring): return _engine.query(qstring)
