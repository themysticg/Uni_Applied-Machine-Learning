# COM6302 - Applied Machine Learning

Coursework and practical exercises for COM6302 Applied Machine Learning.

## Class exercises

- [Week 2 - Data Analysis Lab](Class_Exercises/Week2/README.md)
- [Week 3 - OR Gate: Perceptron, TensorFlow and PyTorch](Class_Exercises/Week3/README.md)
- [Introduction to Data Science with Python](Class_Exercises/Intro_to_Data/README.md)
- [Week 9 - Binary classification confusion matrix](Class_Exercises/Week9/confusion_matrix.ipynb)
- [Week 11 - Gaussian Naive Bayes with Iris](Class_Exercises/Week11/gaussian_naive_bayes.ipynb)
- [Week 11 - Multinomial Naive Bayes for spam](Class_Exercises/Week11/multinomial_naive_bayes.ipynb)
- [Week 11 - Bernoulli Naive Bayes for emails](Class_Exercises/Week11/bernoulli_naive_bayes.ipynb)
- [Week 11 - Bernoulli Naive Bayes using the slide dataset](Class_Exercises/Week11/bernoulli_spam_ham_csv.ipynb)
- [Week 11 session 2 - Support Vector Machine exercises](Class_Exercises/Week11/svm_session2.ipynb)
- [Week 12 session 1 - Generative AI exercises and ethics discussion](Class_Exercises/Week12/README.md)
- [Week 12 session 2 - Build a tiny Transformer language model](Class_Exercises/Week12/tiny_transformer_session2.ipynb)

## Latest progress - 8 December 2026

Completed the Week 12 session 2 exercise: a commented PyTorch notebook that prepares a small corpus, trains a tiny Transformer to predict the next word and generates text. It runs with the Week 12 environment and requires no model download.

## Earlier progress - 7 December 2026

Added the Week 12 LoRA emotion classifier, Reuters neural-network and text-generation exercises, and notes for the ethics discussion. See the Week 12 README for model downloads, training options and the separate Python environment.

## Earlier progress - 1 December 2026

Completed the Week 11 session 2 Support Vector Machine exercises using RBF and polynomial kernels on synthetic data and a linear classifier on the breast-cancer dataset. Each example includes commented code, a decision-boundary plot and evaluation on held-out test data.

## Earlier progress - 30 November 2026

Completed the Week 11 session 1 Naive Bayes exercises: Gaussian classification of Iris flowers, Multinomial classification of sample messages, and Bernoulli classification of emails. The Bernoulli exercises use both the supplied `emails.zip` and the 5,171-row `spam_ham_dataset.csv` named in the slides. Each notebook contains commented code and evaluation results calculated when run.

Open the repository in VS Code and select the project `.venv` Python interpreter as the notebook kernel. Run each notebook from top to bottom using **Run All**. If recreating the environment, use a compatible Python installation and run `python -m venv .venv` followed by `.venv\Scripts\python -m pip install -r requirements.txt`.

## Earlier progress - 6 October 2026

Completed the OR-gate exercise using a from-scratch perceptron, TensorFlow and PyTorch. All three notebooks correctly predict `[0, 1, 1, 1]` for the four OR-gate input combinations, with their results saved in the notebooks.

TensorFlow and PyTorch are installed in the `University` Python environment. The exercise folder and links were corrected from Week 4 to **Week 3**.

Completed the introductory data lab with examples of numerical, nominal and ordinal data, calculations of mean, median, mode, variance and standard deviation, and a five-bin histogram. SciPy was installed in `University`, and the worksheet's mode calculation was updated for its current API. The executed notebook and histogram are saved in `Class_Exercises/Intro_to_Data`.

## Datasets

- [Student scores](student_scores.csv)


