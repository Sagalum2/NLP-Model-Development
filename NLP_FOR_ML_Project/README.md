# Natural Language Processing (NLP) Model Development

# Movie Review Sentiment Analysis: Preprocessing, Model Comparison and Error Analysis

**Task type:** Binary text classification (negative = 0, positive = 1)  
**Language:** English  
**Best model:** TF-IDF (unigrams + bigrams) + Linear SVM, test accuracy (0.902)

This is my capstone for the Somast NLP bootcamp. It takes raw IMDB movie reviews through cleaning, preprocessing and TF-IDF vectorization, trains and compares three approaches on the same split, and selects the best model with a stated rule. The full write-up is in project_paper.pdf.

## Dataset

| **Item**      | **Detail**                                                                                                                |
|---------------|---------------------------------------------------------------------------------------------------------------------------|
| File          | `imdb_dataset.csv`                                                                                                        |
| Source        | https://huggingface.co/datasets/stanfordnlp/imdb                                                                          |
| License       | No open-source license is stated by the authors (the Hugging Face card lists "other"). Used here for educational purposes. |
| Size          | 25,000 reviews (24,902 after removing duplicates)                                                                         |
| Text column   | `text` (the review)                                                                                                       |
| Target column | `label` (0 = negative, 1 = positive)                                                                                      |
| Class balance | 12,500 negative and 12,500 positive in the raw file                                                                       |
| Review length | median 174 words, mean 233.8, min 10, max 2,470                                                                           |

## Project structure

```
NLP-Model-Development/
├── dataset/
│   ├── imdb_dataset.csv     raw data
│   ├── clean_imdb.csv       cleaned data (made by preprocess.py)
│   ├── train.csv            training set (made by preprocess.py)
│   └── test.csv             test set (made by preprocess.py)
├── src/
│   ├── preprocess.py        explore, clean, split, compare preprocessing
│   ├── train.py             train and compare 3 approaches, save the best
│   └── evaluate.py          metrics, confusion matrix, errors, sanity checks
├── models/
│   └── best_model.joblib    best model (fitted TF-IDF + Linear SVM)
├── results/                 all tables saved as CSV / JSON
├── requirements.txt
├── README.md
└── project_paper.pdf
```

## How to run

```bash
pip install -r requirements.txt

python src/preprocess.py     # step 1: explore, clean, split, compare preprocessing
python src/train.py          # step 2: train and compare 3 approaches (about 3 minutes)
python src/evaluate.py       # step 3: evaluate the best model
```

Run every command from the project root folder. Each script prints a numbered, headed table for every step.

## Cleaning and preprocessing

All of this is done in code in `src/preprocess.py`.

| **Step**                  | **What it does**                                                       | **Reviews affected**     |
|---------------------------|------------------------------------------------------------------------|--------------------------|
| Missing text / bad labels | Remove rows with no text or a label that is not 0 or 1                 | 0                        |
| HTML                      | Decode entities, replace tags such as `<br />` with a space            | 14,667                   |
| URLs                      | Remove web links                                                       | 93                       |
| Lowercase                 | Make "Great" and "great" the same word                                 | 24,898                   |
| Negations                 | Expand `n't` to ` not` so "wasn't good" keeps its "not"                | 14,870                   |
| Whitespace                | Collapse extra spaces and line breaks                                  | 14,763                   |
| Duplicates                | Remove repeated reviews **before** splitting                           | 98 removed (24,902 left) |
| Split                     | 80% train (19,921) and 20% test (4,981), stratified, `random_state=42` | –                        |

The split is done before any vectorizer is fitted. The script checks that no text appears in both train and test (0 overlap). TF-IDF is fitted on the training set only and then applied to the test set.

### Preprocessing comparison

Four preprocessing choices were compared with 5-fold cross-validation on the training set only, using TF-IDF + Logistic Regression:

| **Variant**                                     | **CV accuracy** | **Std** | **CV macro-F1** |
|-------------------------------------------------|-----------------|---------|-----------------|
| A: unigrams, keep stopwords                     | 0.8886          | 0.0059  | 0.8885          |
| B: unigrams, naive stopword removal             | 0.8852          | 0.0045  | 0.8851          |
| C: unigrams, stopword removal keeping negations | 0.8867          | 0.0042  | 0.8867          |
| **D: unigrams + bigrams, keep stopwords**       | **0.8930**      | 0.0056  | **0.8930**      |

Variant D was chosen. The standard stopword list removes negation words such as "not", "never" and "no", which turns "not good" into "good". Variant C protects them. The negation check in `preprocess.py` (section 13) shows this.

## Approaches

All three use the chosen TF-IDF (unigrams + bigrams, `min_df=2`, `sublinear_tf=True`) and the same train/test split. Settings were tuned with 5-fold cross-validation on the training set only.

| **Approach**                 | **Settings tried**           | **Best setting** |
|------------------------------|------------------------------|------------------|
| TF-IDF + Logistic Regression | C in 0.1, 1, 10, 100         | C = 10           |
| TF-IDF + Naive Bayes         | alpha in 0.01, 0.1, 0.5, 1.0 | alpha = 0.1      |
| TF-IDF + Linear SVM          | C in 0.01, 0.1, 1, 10        | C = 1            |

## Results

| **Approach** | **CV macro-F1** | **Test accuracy** | **Test precision** | **Test recall** | **Test F1 (negative)** | **Test F1 (positive)** | **Test F1 (macro)** |
|---|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0.9046 | 0.9006 | 0.9008 | 0.9006 | 0.8994 | 0.9018 | 0.9006 |
| TF-IDF + Naive Bayes | 0.8873 | 0.8920 | 0.8921 | 0.8920 | 0.8926 | 0.8914 | 0.8920 |
| **TF-IDF + Linear SVM** | **0.9050** | **0.9020** | 0.9021 | 0.9020 | 0.9011 | 0.9029 | 0.9020 |

Precision and recall are macro averages. The confusion matrix counts for every approach are saved in `results/confusion_all_approaches.csv`.

**Selection rule:** the highest cross-validation macro-F1 on the training set. The classes are balanced, so macro-F1 treats negative and positive reviews equally. Choosing with cross-validation instead of the test set keeps the test score honest. Only the winning model is saved (`models/best_model.joblib`), together with its fitted vectorizer.

### Best model: per-class metrics (test set)

| **Class**    | **Precision** | **Recall** | **F1** | **Reviews** |
|--------------|---------------|------------|--------|-------------|
| negative (0) | 0.9081        | 0.8942     | 0.9011 | 2,486       |
| positive (1) | 0.8962        | 0.9098     | 0.9029 | 2,495       |

### Confusion matrix (rows = actual, columns = predicted):

|                     | **Predicted negative** | **Predicted positive** |
|---------------------|------------------------|------------------------|
| **Actual negative** | 2,223                  | 263                    |
| **Actual positive** | 225                    | 2,270                  |

## Example predictions on new text

These reviews were written for the sanity check and are not in the dataset.

| **Review**                                                                         | **Expected** | **Predicted** |
|------------------------------------------------------------------------------------|--------------|---------------|
| The acting was wonderful and the story kept me excited until the very last minute. | positive     | positive      |
| I wasn't impressed at all. The plot was boring and I almost fell asleep.           | negative     | negative      |
| Not bad at all! I expected a disaster, but it turned out to be a lot of fun.       | positive     | **negative**  |
| It started well, but the ending was a complete waste of time.                      | negative     | negative      |

New text must be cleaned with the same steps as the training text before it is predicted (see `clean_text` in `src/evaluate.py`).

## Results summary and limitations

The best model, TF-IDF with unigrams and bigrams and a Linear SVM, reaches 90.2% accuracy and about 0.90 F1 on both classes. Logistic Regression is almost as good (90.1%), so the two are effectively tied; Naive Bayes is about one point behind. Error analysis shows that the model struggles with irony, with negative words used to defend a film, and with reviews whose label does not match their wording. Length makes little difference (error rate 9.3% to 10.7%).

**Limitations:** the model sees words and word pairs, not meaning, so it can miss sarcasm and long-range negation (it got "Not bad at all! I expected a disaster, but..." wrong). It was trained on English movie reviews only and may do worse on other topics. Results come from one train/test split. No transformer model was tried.
