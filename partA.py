import re, nltk
from nltk.corpus import stopwords, wordnet
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

for res in ['punkt','stopwords','wordnet','averaged_perceptron_tagger_eng','punkt_tab']:
    nltk.download(res, quiet=True)

lemmatizer = WordNetLemmatizer()
stop_words  = set(stopwords.words('english'))

def get_pos(word):
    tag = nltk.pos_tag([word])[0][1][0].upper()
    return {'J': wordnet.ADJ, 'V': wordnet.VERB, 'N': wordnet.NOUN, 'R': wordnet.ADV}.get(tag, wordnet.NOUN)

def preprocess(text):
    tokens = word_tokenize(re.sub(r'[^a-z\s]', '', text.lower()))
    return ' '.join(lemmatizer.lemmatize(t, get_pos(t)) for t in tokens if t not in stop_words)

X_train_clean = [preprocess(t) for t in X_train]
X_val_clean   = [preprocess(t) for t in X_val]
X_test_clean  = [preprocess(t) for t in X_test]

# (1) Unigram BoW
bow_vectorizer = CountVectorizer(ngram_range=(1,1), min_df=2, max_df=0.95, max_features=50000)
X_train_bow    = bow_vectorizer.fit_transform(X_train_clean)
X_val_bow      = bow_vectorizer.transform(X_val_clean)
X_test_bow     = bow_vectorizer.transform(X_test_clean)

# (2) Bigram TF-IDF
tfidf_vectorizer = TfidfVectorizer(ngram_range=(2,2), min_df=2, max_df=0.95, max_features=50000)
X_train_tfidf    = tfidf_vectorizer.fit_transform(X_train_clean)
X_val_tfidf      = tfidf_vectorizer.transform(X_val_clean)
X_test_tfidf     = tfidf_vectorizer.transform(X_test_clean)

print(f"BoW   vocab : {len(bow_vectorizer.vocabulary_):,}  →  matrix {X_train_bow.shape}")
print(f"TF-IDF vocab: {len(tfidf_vectorizer.vocabulary_):,}  →  matrix {X_train_tfidf.shape}")