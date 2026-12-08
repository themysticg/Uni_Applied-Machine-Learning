# Week 12 exercises

- [LoRA emotion classification](lora_emotion.ipynb): BERT and the emotion dataset, including evaluation, sample predictions and adapter reload.
- [Reuters and text generation](reuters_and_generation.ipynb): the three Reuters LSTM classifiers, pretrained GPT-2, and a small causal Transformer, following the supplied `Simple_LLM.ipynb`.
- [Session 2: Build a tiny Transformer](tiny_transformer_session2.ipynb): tokenize a small text, train a PyTorch next-word model and generate text.
- [Ethics discussion notes](ethics_discussion.md): preparation for the article and group discussion on slide 106.

## Running in VS Code

Select the `.venv-week12` Python 3.12 kernel and run notebook cells in order. If packages have just been installed, restart the notebook kernel before running. The session 2 tiny Transformer needs no model or dataset download. Other models and datasets download on first use; allow several gigabytes of storage and substantial CPU time. The Reuters notebook defaults to a short smoke test. Set `QUICK_RUN = False` for the course's larger examples. LoRA uses the full slide settings.

To recreate the environment with an installed Python 3.12, run:

```powershell
py -3.12 -m venv .venv-week12
.venv-week12\Scripts\python -m pip install -r Class_Exercises\Week12\requirements.txt
```

Open the repository root in VS Code and choose `.venv-week12` using **Select Kernel**. Outputs are saved under the current notebook working directory in `outputs/`; they are ignored by Git. The prior `.venv` may need recreation if its Codex-bundled Python runtime is no longer installed.
