# Running RoBERTa-base on a Windows PC with an NVIDIA GPU (RTX 3060 Ti)

Open PowerShell in the unzipped folder and run these one at a time.

1. Create a virtual environment (Python 3.11 or 3.12; install from python.org if `py` is missing):

       py -3.12 -m venv .venv
       .\.venv\Scripts\Activate.ps1

   If activation is blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then retry.

2. Install PyTorch with CUDA, then the rest:

       pip install torch --index-url https://download.pytorch.org/whl/cu124
       pip install -r requirements-pc.txt

3. Check the GPU is seen (should print `True` and the card name):

       python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

4. Build the cached tables and sentence embeddings (one-off, about a minute):

       python src/data.py

5. Train RoBERTa-base, 5 folds, 2 epochs, fp16 mixed precision (expect 30-40 minutes):

       python src/train_transformer.py --epochs 2 --model roberta-base --out roberta

   The script prints the device, loss every 200 steps, calibration accuracy per epoch
   and the test accuracy of each fold. The output file is `results/preds_roberta.csv`.

   Optional: DistilRoBERTa on the same GPU (15-20 minutes):

       python src/train_transformer.py --epochs 2 --out transformer

6. Copy `results/preds_roberta.csv` back into the Mac project's `results/` folder and
   run `python src/evaluate.py` and `python src/build_report.py` there (or send the CSV
   to Claude and ask it to fold the result into the paper and slides).

Troubleshooting
- `CUDA out of memory`: add `--bs 16`.
- A `urllib`/SSL error on first run: the script downloads `roberta-base` and
  `all-MiniLM-L6-v2` from Hugging Face; make sure the PC is online the first time.
- If PowerShell cannot find `py`, use `python -m venv .venv` instead.
