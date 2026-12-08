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

## Course progress

The repository now includes exercises through **Week 12**. The latest work builds a small PyTorch Transformer that tokenises text, learns to predict the next word and generates a continuation.

- **Week 12:** Generative AI exercises covering LoRA emotion classification, Reuters text classification, GPT-2 and a small Transformer, plus ethics discussion notes. Session 2 builds a tiny language model from scratch.
- **Week 11:** Gaussian, Multinomial and Bernoulli Naive Bayes classifiers, followed by Support Vector Machine exercises with linear, RBF and polynomial kernels.
- **Week 9:** A binary confusion matrix and classification report, with mean absolute and mean squared error calculations.
- **Earlier work:** Data analysis and an OR-gate exercise implemented with a perceptron, TensorFlow and PyTorch.

## Running the notebooks in VS Code

Open the repository folder, select the appropriate Python kernel for the notebook, and use **Run All** to execute cells in order.

For the Week 12 exercises, select **`.venv-week12` (Python 3.12)**. See the [Week 12 README](Class_Exercises/Week12/README.md) for installation instructions, model downloads and training options.

For the earlier scikit-learn notebooks, use the project `.venv` environment. If it needs to be recreated, use a compatible Python installation and run `python -m venv .venv`, followed by `.venv\Scripts\python -m pip install -r requirements.txt`.

## Datasets

- [Student scores](student_scores.csv)


