# GitHub publication checklist

Nothing has been pushed, uploaded, made public, or even `git init`-ed. `git/` is a plain folder. Tick the boxes yourselves; items marked **[decision]** need the authors.

## A. Resolve before the repository is public

- [ ] **Model weights (D1).** The 45 files in `github_release_assets/checkpoints/` are the superseded fixed-data-order models. Build the release set from the final runs instead
      (reporting set: 165 files, 12.92 GB; minimum: the three `yolo26l_joint_seed*` files, 0.16 GB; see `docs/CHECKPOINTS.md`). Regenerate the SHA-256 list after copying and compare with `docs/checkpoints_manifest.tsv`.
- [ ] **`github/` folder (D2, D3, D4).** Decide: (a) keep it as a clearly labelled, partly superseded earlier packaging (current state; the root README says so), (b) update it (README table from `github/results/tables/main_results.md`, queue and seed fix in `scripts/train.py`, new run logs), or (c) drop it from the public copy.
      Dropping it requires first changing `manuscript/make_v7_figures.py` line 46, which reads `github/results/summary.json`. **[decision]**
- [ ] **Authors (D5).** `github/pyproject.toml` lists "Vijay Khatkar"; the paper, `LICENSE` and `CITATION.cff` list Abhishek Pawar. **[decision]**
- [ ] **IDD-AW terms (D18a).** Read the terms on <https://idd.insaan.iiit.ac.in/dataset/download/> before publishing `iddaw_vehicle_labels_v1.zip` (not in this repository; 1.4 MB, RGB labels only). The project page states no licence for the data. **[decision]**
- [ ] **RASMD terms.** RASMD is gated and, per the authors' notes, CC BY-NC-SA 4.0: check that the released RASMD split manifest and RASMD-trained weights can carry compatible terms. **[decision]**
- [ ] **Licence (D18d).** The MIT `LICENSE` was copied from `github/`. The code imports Ultralytics (AGPL-3.0) and the checkpoints are stamped `license: AGPL-3.0`. Decide the licence of the code and of the weights and state both in the README. **[decision]**
- [ ] **Paper text to confirm (D14, D7).** The Sect. 6 sentence quoting 0.595 / 0.588 as a "three-seed repeat" is a seed-42 result; the printed `-0.0001` and `4.9 ms` in Table 3 are not the rounded stored values. Correct in the camera-ready or leave; either way document. **[decision]**
- [ ] **Latency evidence (D6).** Keep a raw log for the YOLO26-l CPU latency (103.7 ms) or re-measure; make `pipeline_output/single_model/summary.*` consistent or annotate it.
- [ ] **Private information (D16).** No credentials were found. Decide whether `/home/<user>/...` strings in the 218 `args.yaml` files and in checkpoint metadata may stay. If not, scrub copies (not the originals) and re-checksum.
- [ ] **Annotation protocol, ethics (D18b, c).** The paper does not describe how the boxes were made; the notes say faces/plates blurring and ethics status are open. Add a short section to `docs/DATASET.md` once known. **[decision]**

## B. Content decisions already taken (change if you disagree)

| Decision | Taken |
|---|---|
| Manuscript source and PDF in the repository | excluded (figure scripts and the three figures included); add `docs/paper.pdf` or an arXiv link when you are allowed to |
| `HANDOFF.md`, third-party PDFs, Springer template, reviewer correspondence, `submission/work_abstract.txt`, root `.pt` files | excluded (D17) |
| `github/archive/development_study/` | excluded: 28 files, byte-identical to `scripts/scripts/` |
| Run diagnostic images (`train_batch*.jpg`, curves, confusion matrices), prediction caches, `.cache/`, `dataset/` | excluded; they stay in the project |
| Per-run stdout logs above 1 MB (144 of 153) | excluded; `results.csv` + `args.yaml` per run are included. They are in `_workspace/backup_small_assets_2026-10-22.tar.gz` and in the project |
| Original code, file names, folder layout, `github/` name | unchanged (`ROOT = parents[2]`, `make_v7_figures.py`) |

## C. Pre-push hygiene (checked 2026-10-22 on `git/`)

- [x] No weight, dataset image, cache or `.pyc` file in `git/` (`find` for `*.pt *.pth *.onnx *.pkl *.pyc`: 0).
- [x] Size: 70 MB in 760 files; the largest file is 9.5 MB (a Stage 3 training log), nothing near GitHub's 50 MB warning.
- [x] Credential scan of every text file in `git/` (GitHub / OpenAI / AWS / Hugging Face token patterns, private keys, `password=`, `api_key=`): 0 hits. IP addresses and host names: 0 hits.
- [x] `.gitignore` tested in a throwaway repository: all 760 files are tracked (none ignored), and a dummy `.pt`, `.onnx`, `.pkl`, `dataset/` and `.cache/` file, a run's `weights/best.pt`, confusion-matrix and `train_batch*.jpg` are ignored while `results.csv`, `args.yaml`, `*.log` and `*.json` stay tracked.
- [x] `tools/verify_manuscript_numbers.py` runs and reports the three known differences (D7, D14).
- [ ] Re-run the scan after your last edit: `grep -rInE "(ghp_|github_pat_|sk-[A-Za-z0-9]{32}|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY)" .` inside `git/`.
- [ ] Make a third copy of the 946 weights outside this machine (external disk or cloud) before any clean-up of the project folders, and compare checksums with `docs/checkpoints_manifest.tsv`.

## D. Publishing steps (for you to run, in this order, after section A)

```bash
cd "/home/saurabh/Sourabh/vehicle (Copy)/git"
git init -b main
git add .
git status --short | wc -l                      # 760 files expected; review the list, no .pt / dataset / cache files
git commit -m "Code, results and documentation for the RGB-NIR vehicle detection study"

# create the GitHub repository as PRIVATE first, review it in the browser, then switch it to public
gh repo create SourabhHooda/Lightweight-Vehicle-Detection-from-Visible-and-Near-Infrared-Imagery-Under-Adverse-Conditions --private --source . --push

# release assets (weights) from the final runs; add checksums
gh release create v1.0 <files> --title "Checkpoints" --notes "SHA-256 in docs/checkpoints_manifest.tsv"
```

The repository name above is the URL printed in the paper's data statement; the owner account must be the one that holds that name. Do not force-push, and do not rewrite history after the paper's URL is public.

## E. After publishing

- [ ] Open the repository in a clean clone: `pip install -r requirements.txt`, `python tools/verify_manuscript_numbers.py --pdf ...`, the README commands.
- [ ] Check that every link in the README and `docs/` resolves; put the hosting URL (Release / Zenodo / Hugging Face) for the weights in `docs/CHECKPOINTS.md`.
- [ ] Tag the release that matches the submitted paper; add the DOI to `CITATION.cff` when you have one.
- [ ] Add the final paper reference to the README and `CITATION.cff` after acceptance (`CITATION.cff` currently cites the code, not the paper).
