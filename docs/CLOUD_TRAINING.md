# Plan: training on a free online GPU

Goal: finish the remaining experiments from [STATUS.md](STATUS.md) without using the laptop GPU.

## What has to be trained

7 runs, 40 epochs each, batch 16, in this order (most important first, so a run cut short by
the quota still leaves the useful results):

| # | Run | Why |
|---|---|---|
| 1 | `gated_v2` seed 0 | our method |
| 2 | `single_large` (3.4M params) | strong single-image baseline |
| 3 | `concat` | ablation: reference without the gate |
| 4 | `gated` | ablation: gate without change head / gate loss |
| 5–6 | `gated_v2` seeds 1, 2 | mean ± std over 3 seeds |
| 7 | `single` (same size as concat) | same-size single-image baseline |

Then test-set evaluation and gate diagnostics (< 15 min).
**Total: about 12–18 GPU hours.** The first epoch shows the real speed.

Changed before this training (2026-12-04), so it doesn't have to be redone later:
- **Harder stale references** (`make_stale_reference`): soft-edged rectangles and ellipses, objects
  at a different scale, soft shadows. Before, the gate could find changes from sharp rectangle edges.
  Pilot numbers used the old version and are not comparable.
- **Validation spread evenly** over all val frames (`val_max_items` used to take the first N
  frames, which are one stretch of video), so `best.pt` is chosen fairly.
- **Batch 16 instead of 32:** twice the optimizer steps for the same GPU time (training is
  limited by image loading, not by the batch).
- **Ablations added** (runs 3, 4, 7) so the paper can show each part matters.

## Which platform

| | **Kaggle (main)** | **Google Colab (backup)** |
|---|---|---|
| Free GPU | T4 ×2 or P100, 16 GB | T4, 16 GB |
| Quota | ~30 h per week, fixed | not published, changes daily |
| Max session | 12 h | up to 12 h, often less |
| Runs with the browser closed | **yes** ("Save & Run All") | no, the tab must stay open |
| Data storage | private Kaggle dataset | Google Drive |

Kaggle is the main platform: its weekly quota covers the whole job, and runs continue with the
laptop off. Colab is the fallback if Kaggle is busy. The Colab notebook is already written
(`colab/train_colab.ipynb`).

## Steps

**One-time setup (you, ~20 min)**
1. Sign up at kaggle.com and **verify your phone number** (needed for GPU and internet access).
2. *Create → New Dataset*, upload `SmokeBench.zip` (1.5 GB), keep it **private**, name it `smokebench`.

**Code (me)**
3. Push the resume-capable training code to GitHub. Both notebooks clone the repo, so
   without this every disconnect would restart training from zero.
4. Write `kaggle/train_kaggle.ipynb`: same steps as the Colab notebook, but reads the data from
   `/kaggle/input/smokebench` and writes checkpoints to `/kaggle/working/runs`. When the
   output of the previous run is attached as input, it continues from there.

**Training (you click, it runs alone)**
5. Import the notebook into Kaggle, add the `smokebench` dataset, set *Accelerator: GPU*,
   *Internet: on*, then *Save Version → Save & Run All*. Close the laptop.
6. When a 12 h session ends, open the finished version, *Add Input → its output*, and
   run again. It skips finished runs and resumes unfinished ones. Expect 2 sessions.
7. Download `results/` from the last version's output and send it to me.

**After training (me)**
8. Add the tables (mean ± std over 3 seeds) to `docs/experiments.md` and the paper.

## Risks
- **Kaggle 12 h limit:** checkpoints are saved every epoch, so at most one epoch is lost.
- **Quota runs out mid-week:** wait for the weekly reset, or continue on Colab using the same code.
- **The notebooks have not been run on either platform yet:** the first session may need a
  small fix, so watch its first 10 minutes.
