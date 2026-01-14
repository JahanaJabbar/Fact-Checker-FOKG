# Fact Checking System for FoKG (GERBIL Evaluation)

This project implements a fact-checking system for the FoKG task, evaluated using the GERBIL benchmarking platform.  
The system combines knowledge graph verification using DBpedia with a supervised machine learning model.



## Project Structure

```fact_checker_fokg/
├─ scripts/
│ └─ fact_checker.py
├─ README.md
├─ requirements.txt
└─ .gitignore
```
---

## Approach

The system follows a hybrid pipeline:

1. **Parsing RDF Data**
   - Reads RDF statements from `.nt` files.
   - Extracts subject, predicate, and object for each fact.
   - Uses provided truth values from the training data.

2. **Feature Extraction**
   - Checks whether the fact exists in DBpedia using SPARQL `ASK`.
   - Counts predicate usage frequency in DBpedia.
   - These two features represent semantic support from an external knowledge graph.

3. **Machine Learning Model**
   - Uses **Logistic Regression** (binary classification).
   - Input: extracted knowledge graph features.
   - Output: probability of a fact being true.

4. **Scoring**
   - Generates truth confidence scores in the range `[0, 1]`.
   - Outputs results in RDF format (`.ttl`) compatible with GERBIL.


---

## Installation

1. Clone the repository

```bash
git clone https://github.com/JahanaJabbar/Fact-Checker-FOKG.git
cd Fact-Checker-FOKG
```
2. Create and activate a Python environment (e.g., Conda or venv), then install dependencies:

```bash
pip install -r requirements.txt
```
---
## Execution
Run the fact checker using:
```bash
python scripts/fact_checker.py
```
This will:
-Train the model using train.nt
-Predict confidence scores for facts in test.nt
-Generate result.ttl for submission to GERBIL

---

## GERBIL Evaluation

1. Go to [GERBIL Fact Checking Configuration](http://gerbil-kbc.aksw.org/gerbil/config)
2. Choose **Fact Checking** as the experiment type
3. Upload `result.ttl`
4. Select:
   - **SW 2022 Train** for validation
   - **SW 2022 Test** for final evaluation
5. Submit the experiment





