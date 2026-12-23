# Fine-tune the verifier on Colab: step by step

For someone who has never used Colab. You need a Google account. Nothing costs money.

1. Open this link in your browser:
   <https://colab.research.google.com/github/krupal2241/GroundCheck/blob/main/notebooks/finetune_verifier.ipynb>
   (it works once the branch with the notebook is merged to `main`; before that, open
   <https://colab.research.google.com>, choose **GitHub**, paste `krupal2241/GroundCheck`,
   pick the branch and click `notebooks/finetune_verifier.ipynb`).
2. Click **Connect** (top right) and wait for the green tick.
3. Click **Runtime → Change runtime type**, choose **T4 GPU**, click **Save**.
4. Click **Runtime → Run all**. If Colab says the notebook was not made by Google, click **Run anyway**.
5. Leave the tab open. The notebook builds the data, trains and prints progress; it takes about 20 to 40 minutes.
6. If a cell turns red, read the last line: "No GPU found" means step 3 was missed (do it, then Run all again); "CUDA out of memory" means set `BATCH_SIZE = 8` in the first code cell and Run all again.
7. At the end your browser downloads `groundcheck_verifier.zip`. If it does not, open the folder icon on the left, find the file under `content`, click the three dots and choose **Download**.
8. On your Mac, move the zip into your GroundCheck folder and unpack it into `models/`: `unzip ~/Downloads/groundcheck_verifier.zip -d models/`. This creates `models/verifier-deberta-v3-small` (`models/` is not committed to Git, which is intended).
9. Install the model runtime once: `pip install -e ".[verifiers]"`.
10. Evaluate it on the hand-labeled gold set (after `groundcheck export-labels`): `groundcheck eval-verifiers --verifier finetuned --model-path models/verifier-deberta-v3-small --cooldown-seconds 30`.
11. Read `results/verifier_eval.md`. The accuracy there, not the dev score printed in Colab, is the real result.
