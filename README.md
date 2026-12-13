# text-sentiment-analysis-predictor
A machine learning project that classifies text (movie reviews) as positive or negative. It compares three classic NLP models, saves the best interpretable one, and lets you predict the sentiment of any new sentence.

Problem

Businesses receive thousands of reviews and comments. Reading them manually is slow, so an automated sentiment classifier helps track customer satisfaction.

Pipeline
Data: NLTK movie reviews (2,000 labelled reviews, balanced 50/50), or your own CSV
Cleaning: lowercase, remove HTML and punctuation. Stop words are kept, because words like "not" change the meaning.
Features: TF-IDF with unigrams and bigrams (e.g. "not good", "waste of time")
Models: Naive Bayes, Linear SVM, Logistic Regression
Evaluation: 5-fold cross-validation plus a held-out 20% test set
Prediction: predict.py returns the label with a confidence score
Results
Model	5-fold CV accuracy	Test accuracy	Test F1
Naive Bayes	0.845	0.830	0.837
Linear SVM	0.872	0.873	0.874
Logistic Regression	0.858	0.863	0.865

The final saved model is Logistic Regression (about 86% test accuracy). It performs close to the best model (Linear SVM) and also gives probabilities and interpretable word weights.

Model comparison Confusion matrix Top words

What the model learned: words like bad, worst, boring, waste, stupid push predictions negative, while great, perfect, excellent, hilarious push them positive.

How to Run
bash
pip install -r requirements.txt
python train.py                                   # trains, compares, saves charts
python predict.py "I loved this movie"            # single prediction
python predict.py                                 # interactive mode

To use a bigger dataset (e.g. the IMDB 50K reviews from Kaggle), save it in data/ and run:

bash
python train.py --data data/IMDB.csv --text-col review --label-col sentiment
Project Structure
data_loader.py   loading and text cleaning
train.py         training, comparison, charts
predict.py       predict new text
results/         model, metrics and charts
Limitations
Trained on only about 2,000 movie reviews, so confidence is low on short or out-of-domain text (e.g. product reviews or tweets).
It does not understand sarcasm or mixed opinions such as "fine but nothing special".
Some high-weight words (e.g. "also", "he is") reflect dataset quirks rather than real sentiment.
Future Work
Train on the larger IMDB 50K dataset
Try a transformer model (DistilBERT) and compare it with these baselines
Add a neutral class and a Streamlit web app
