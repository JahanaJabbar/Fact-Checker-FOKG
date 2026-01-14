import rdflib
import pandas as pd
import numpy as np
from rdflib.namespace import RDF
from SPARQLWrapper import SPARQLWrapper, JSON
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from tqdm import tqdm

# CONFIG
DBPEDIA_ENDPOINT = "https://dbpedia.org/sparql"
TRAIN_PATH = "train.nt"
TEST_PATH = "test.nt"
OUTPUT_TTL = "result.ttl"

# DBPEDIA QUERY HELPERS
sparql = SPARQLWrapper(DBPEDIA_ENDPOINT)
sparql.setReturnFormat(JSON)

def ask_triple_exists(s, p, o):
    query = f"""
    ASK {{
      <{s}> <{p}> <{o}> .
    }}
    """
    sparql.setQuery(query)
    try:
        return int(sparql.query().convert()['boolean'])
    except:
        return 0

def count_predicate_usage(p):
    query = f"""
    SELECT (COUNT(*) as ?c)
    WHERE {{ ?s <{p}> ?o }}
    """
    sparql.setQuery(query)
    try:
        res = sparql.query().convert()
        return int(res['results']['bindings'][0]['c']['value'])
    except:
        return 0

# PARSE NT FILE
def parse_nt(path, with_label=True):
    g = rdflib.Graph()
    g.parse(path, format="nt")

    rows = []
    for stmt in g.subjects(RDF.type, RDF.Statement):
        s = g.value(stmt, RDF.subject)
        p = g.value(stmt, RDF.predicate)
        o = g.value(stmt, RDF.object)

        truth = None
        if with_label:
            truth = g.value(stmt, rdflib.URIRef("http://swc2017.aksw.org/hasTruthValue"))
            truth = float(truth) if truth else None

        rows.append({
            "fact_uri": str(stmt),
            "s": str(s),
            "p": str(p),
            "o": str(o),
            "label": truth
        })

    return pd.DataFrame(rows)


# FEATURE EXTRACTION (KG REASONING)
def extract_features(df):
    features = []

    for _, r in tqdm(df.iterrows(), total=len(df)):
        exists = ask_triple_exists(r.s, r.p, r.o)
        pred_count = count_predicate_usage(r.p)

        features.append({
            "ask_exists": exists,
            "predicate_popularity": pred_count
        })

    return pd.DataFrame(features)


# MAIN PIPELINE
print("Loading train and test data...")
train_df = parse_nt(TRAIN_PATH, with_label=True)
test_df = parse_nt(TEST_PATH, with_label=False)

print("Extracting KG features...")
X_train = extract_features(train_df)
X_test = extract_features(test_df)

y_train = train_df["label"].apply(lambda x: 1 if x >= 0.5 else 0)


# ML MODEL
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000))
])

print("Training ML model...")
model.fit(X_train, y_train)


# HYBRID SCORING
print("Scoring test facts...")
ml_probs = model.predict_proba(X_test)[:, 1]

# Hybrid rule:
# If DBpedia confirms → boost confidence
final_scores = []
for i, row in X_test.iterrows():
    if row.ask_exists == 1:
        score = max(ml_probs[i], 0.9)
    else:
        score = ml_probs[i]
    final_scores.append(score)


# WRITE RESULT.TTL
with open(OUTPUT_TTL, "w", encoding="utf-8") as f:
    for uri, score in zip(test_df.fact_uri, final_scores):
        f.write(
            f"<{uri}> <http://swc2017.aksw.org/hasTruthValue> "
            f"\"{score:.6f}\"^^<http://www.w3.org/2001/XMLSchema#double> .\n"
        )

print("result.ttl generated successfully")
