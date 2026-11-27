# 📱 SMS Spam Text Classification (Classical NLP Pipeline)

**Course:** B.Tech Artificial Intelligence — *Large Language Models / NLP (Chapter 1)*  
**Dataset:** SMS Spam Collection Dataset (UCI Machine Learning Repository / Kaggle)  
**Task:** Binary Text Classification (`ham` [legitimate] vs. `spam` [unsolicited])  
**Submission Deliverables:**
1. `spam_nlp_classification.ipynb` (Executed, presentation-ready Jupyter Notebook)
2. `spam_nlp_classification.py` (Clean, modular, standalone Python script)
3. `requirements.txt` (Minimal reproducible dependencies)
4. `outputs/figures/` (High-resolution PNG charts ready to drop into slides)
5. `outputs/results.csv` (Full model comparison table)

---

## 🎤 10-Minute Presentation Slide Outline (1 Line Per Step)

Use this exact 13-step roadmap as the outline for your presentation slides:

- **Slide 1 (Step 1 — Data Loading & Inspection):** Loaded 5,572 Latin-1 SMS messages, resolved empty artifacts, and dropped 403 duplicates to prevent train-test data leakage across an 87:13 imbalanced dataset.
- **Slide 2 (Step 2 — Text Cleaning & Filtering):** Applied 5 progressive cleaning steps (lowercasing, contraction expansion, URL/email/phone regex tokenization, punctuation removal, number normalization) and verified output transformations on 3 sample messages.
- **Slide 3 (Step 3 — Tokenization):** Contrasted basic whitespace `.split()` against Penn Treebank `nltk.word_tokenize()`, and demonstrated modern subword tokenization (WordPiece/BPE) used in Transformer LLMs.
- **Slide 4 (Step 4 — Stopword Removal):** Filtered non-discriminative syntax words using NLTK stopwords while preserving critical negation cues (`not`, `no`) and spam markers (`free`, `win`), reducing corpus vocabulary by ~32%.
- **Slide 5 (Step 5 — Stemming vs. Lemmatization):** Compared Porter/Snowball stemmers with WordNet Lemmatizer on 12 benchmark words, selecting POS-aware Lemmatization for grammatically valid root words.
- **Slide 6 (Step 6 — Part-of-Speech Tagging):** Annotated tokens with Penn Treebank POS tags (`NN`, `VB`, `JJ`, `RB`) to provide grammatical context that disambiguates verb and noun forms during lemmatization.
- **Slide 7 (Step 7 — Named Entity Recognition Demo):** Extracted real-world entities (organizations, locations, currencies) using NLTK `ne_chunk` to showcase information extraction techniques.
- **Slide 8 (Step 8 — Final Cleaned Column & WordClouds):** Encapsulated steps 2–5 into a reusable `preprocess()` function, built `clean_text`, and contrasted top vocabulary using comparative Spam vs. Ham WordClouds.
- **Slide 9 (Step 9 — Text Vectorization):** Converted text into numerical feature matrices using CountVectorizer (BoW) and TfidfVectorizer (5,000 features, unigrams + bigrams), highlighting the >99% matrix sparsity.
- **Slide 10 (Step 10 — Train/Test Split & Modelling):** Implemented an 80/20 stratified split strictly fitting vectorizers on the training set to prevent data leakage, training Multinomial Naive Bayes, Logistic Regression, and LinearSVC.
- **Slide 11 (Step 11 — Model Evaluation & Cross-Validation):** Evaluated all 6 configurations on Precision, Recall, and Spam F1-Score, confirming top generalization via confusion matrix heatmap and 5-fold cross-validation.
- **Slide 12 (Step 12 — Real-World Prediction Demo):** Deployed an interactive `predict_message()` inference function that returns the predicted label and confidence score, successfully classifying 5 custom test messages including edge cases.
- **Slide 13 (Step 13 — Conclusion & LLM Future Work):** Summarized preprocessing gains and baseline limitations (lack of word order and semantics in BoW), setting the stage for Chapter 2's transition to Transformer embeddings (BERT) and LLMs.

---

## 🏆 Key Benchmark Results

Evaluated on the independent 20% stratified test set (1,034 messages: 903 Ham, 131 Spam):

| Model | Vectorizer | Accuracy | Precision (Spam) | Recall (Spam) | F1-Score (Spam) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Linear Support Vector (SVC)** | **TF-IDF** | **98.74%** | **96.83%** | **93.13%** | **94.94%** |
| Multinomial Naive Bayes | Bag-of-Words | 98.65% | 94.66% | 94.66% | 94.66% |
| Logistic Regression | Bag-of-Words | 98.55% | 99.15% | 89.31% | 93.98% |
| Linear Support Vector (SVC) | Bag-of-Words | 98.55% | 99.15% | 89.31% | 93.98% |
| Multinomial Naive Bayes | TF-IDF | 98.16% | 96.67% | 88.55% | 92.43% |
| Logistic Regression | TF-IDF | 97.49% | 96.46% | 83.21% | 89.34% |

- **Champion Pipeline:** `LinearSVC + TF-IDF` achieved **98.74% Accuracy**, **96.83% Precision**, and **94.94% Spam F1-Score**.
- **5-Fold Cross-Validation on Training Data:**
  - Mean Accuracy: **98.09% (± 0.45%)**
  - Mean Spam F1: **92.19% (± 1.76%)**

---

## 📂 Presentation Figures Generated (`outputs/figures/`)

Drop these ready-made PNG figures directly into your PowerPoint slides:
- `class_distribution.png`: Bar and Donut chart illustrating the 87.4% vs 12.6% class imbalance.
- `message_length_distribution.png`: Character length and word count KDE distributions for Spam vs. Ham (showing the 160-char SMS boundary clustering).
- `wordclouds_spam_ham.png`: Side-by-side comparative WordClouds displaying top discriminating keywords.
- `model_comparison.png`: Grouped bar chart comparing Accuracy, Precision, Recall, and F1 across all 6 model pipelines.
- `confusion_matrix.png`: Heatmap showing true positives, false positives, true negatives, and false negatives for the champion classifier.

---

## 🚀 How to Run

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Python Script
```bash
python spam_nlp_classification.py
```

### 3. Open the Jupyter Notebook
```bash
jupyter notebook spam_nlp_classification.ipynb
# or
jupyter lab spam_nlp_classification.ipynb
```
