# Belief state geometry

Paper: [Belief-State Geometry beyond Next-Token Prediction](paper.pdf), NeurReps 2026. arXiv
pending.

Poster: [poster.png](poster.png).

What does a sequence model believe about a hidden state when it is trained beyond next-token
prediction? This repository holds a library that answers the question for small transformers and
for three pretrained models, one script per experiment, and the scripts that draw the figures and
tables of the paper from saved results. The pretrained models have 7 to 8 billion parameters, and
this README calls them the 8B models.

    belief_state_geometry/   the library: processes, masking, exact beliefs, closed-form laws,
                             small and pretrained models, training objectives, probing,
                             statistics, saving results
    experiments/             one script per question, read from top to bottom
    run_8b.sh                every experiment on the 8B models, in order
    figures/                 the scripts that draw the figures and tables of the paper, and the
                             style they share
    checkpoints/             the twelve small transformers
    tests/
    LICENSE                  the licence of the code
    paper.pdf                the paper
    poster.png               the poster

## Setup

Python 3.12 or later. Run every command from this folder. One command installs the package with
numpy, torch and safetensors, and pytest, ruff and matplotlib for the tests:

    pip install -e ".[test]"

The install must be the editable one, because the weight files in `checkpoints/` and the default
`results/` folder are found beside the source.

The pretrained models need an optional extra. It pins the versions the adapters were made with,
transformers 4.46.3 and peft 0.14.0, and adds accelerate, which loads an 8B model without holding
it twice in host memory:

    pip install -e ".[test,pretrained]"

Without the extra, everything on the small models works, and the tests of the pretrained models
are skipped.

The figure scripts need matplotlib, which the `test` extra installs. Without the tests, the
`figures` extra installs it alone:

    pip install -e ".[figures]"

The tests were run with Python 3.13.12, numpy 2.5.2, torch 2.13.0 (its CPU build), matplotlib
3.11.1, transformers 4.46.3 and peft 0.14.0. Only transformers and peft are pinned, and there is
no lockfile. The tests of the figure scripts check details of what matplotlib draws: if one of
them fails under another version of matplotlib, install 3.11.1.

## Tests

    python -m pytest -q

The suite runs in about two minutes on one CPU thread, with the pretrained extra
installed. On a shared machine, set `OMP_NUM_THREADS=1`. The tests of the figure scripts draw from
small results that each test saves for itself.

The values the tests pin are those of the linear fit on the CPU. With a GPU in sight the fit runs
on the GPU, and those pins may not hold, so on a machine with a GPU run the tests as:

    CUDA_VISIBLE_DEVICES= python -m pytest -q

## Experiments

Each script asks one question. Its seeds and sizes are constants at its top, and `--help` prints
its docstring and the arguments it takes. The scripts in the table below save results, and each of
them that reads a model takes the models to run on the command line, and runs its default models
when given none:

    python experiments/readouts.py
    python experiments/readouts.py small-masked-seed-1 small-next-token-seed-1

| Script | Question | Default models | Time |
|---|---|---|---|
| `law_checks.py` | Do the closed-form laws agree with exact inference? | none: it reads no model | 10 s |
| `readouts.py` | Does a model carry the belief: by layer, by number of symbols hidden, by depth in a hidden run? | the four trained mess3 models, and a masked and a next-token model of each other process | 2 min |
| `past_only_ceiling.py` | Can a model's read-out beat the best that any past-only reader could do? | `small-masked`, `small-next-token` | 1.5 min |
| `masking_grid.py` | How does the read-out change with how many symbols are hidden, and where? | `small-masked` | 6 min |
| `loss_gap.py` | How far is each model's loss from the best that any model could do? | the ten trained models | 30 s |
| `layer_fade.py` | Why does the read-out fade in the last layers? Three kinds of read-out, and a read-out fitted on one string source applied to the other | `llada-base` | needs a GPU |
| `steering.py` | Does moving the residual stream along the probe direction move the output? | `llada-mess3`, `llama-mess3`, `qwen-mess3` | needs a GPU |

The times are for the default models, on one CPU thread. Each script prints its
headline numbers as it goes, and its docstring says what they are. `law_checks.py` exits with
status 1 if a law differs from exact inference by more than 1e-12.

`past_only_ceiling.py` takes a model trained on mess3 or on no process, `masking_grid.py` and
`layer_fade.py` a bidirectional one of those, and `loss_gap.py` a model trained on a process.
`steering.py` takes a model trained on mess3, once `past_only_ceiling.py` has saved that model's
`one_hidden` result in the same results folder: the edit moves the read-out of that probe.
`readouts.py` takes every model, and reads one trained on no process on mess3 strings. A script
stops before it loads any model if one named on its command line is not of these.

## Figures

Each figure and table of the paper has a script in `figures/` that draws it from saved results.
A script computes nothing but layout and colour: every number it shows is a saved value or the
value of a function of `belief_state_geometry/statistics.py`. It writes into `figures/out/`,
which git ignores, and prints the path of each file it writes:

    python figures/small_model_grid.py
    python figures/small_model_grid.py --results other/results --out drawn

`--results` names the results folder to read, in place of the folder that
`BELIEF_STATE_GEOMETRY_RESULTS` names or the default `results/`. `--out` names the folder to write
into, and makes it if it is missing. An image is a PNG 6 inches wide at 300 dots per inch, the
width it is printed at. A table is written twice from the same rows: as Markdown, and as a LaTeX
`tabular`, which needs the `booktabs` package. No caption is written.

The numbers in a figure or a table are those the experiments in this repository produce, and can
differ from the digits printed in the paper. Each read-out is quoted at the layer chosen on
validation strings, and each experiment draws its own strings.

A script stops and writes nothing when a result it needs is not saved. Its message names each
missing result, the folder it looked in, and the command that makes it. With `--results`, each
command sets `BELIEF_STATE_GEOMETRY_RESULTS` to that folder, so the experiment saves where the
script reads. A script stops the same way when two results of one experiment that it would draw
together were saved with different sizes or seeds, such as a short trial run beside a full one.

The table below gives each item of the paper, the commands that make its results, and the script
that draws it.

| Paper | What it shows | Results from | Drawn by |
|---|---|---|---|
| Figure 1 | The setup: a string with three hidden symbols, a model with one layer read by a probe, and the exact belief at each hidden symbol in the triangle of beliefs | `python experiments/law_checks.py` | `figures/setup_schematic.py` |
| Figure 2 | The exact beliefs at the hidden symbols in 35 cells: the number of symbols hidden runs across (1 to 58 of 64), and the share of them placed in the run that ends the string runs down | `python experiments/masking_grid.py` | `figures/theory_grid.py` |
| Table 1 | The past-only ceiling test on the two trained small mess3 models of seed 0, for both targets | `python experiments/past_only_ceiling.py small-next-token small-next-token-seed-1 small-masked small-masked-seed-1 small-masked-untrained small-masked-untrained-seed-1` | `figures/ceiling_tables.py` |
| Figure 3 | The read-outs of the small masked transformer in the same 35 cells, each coloured by the exact belief of its row | `python experiments/masking_grid.py` | `figures/small_model_grid.py` |
| Figure 4 | The read-outs of base LLaDA in the same 35 cells | `python experiments/masking_grid.py llada-base` | `figures/llada_grid.py` |
| Figure 5 | Test R² at every layer: (a) the affine read-out of base LLaDA and of base Llama; (b) three kinds of read-out of base LLaDA | `python experiments/layer_fade.py` and `python experiments/readouts.py llama-base` | `figures/fade_curves.py` |
| Table in section 5.3 | For each kind of read-out of base LLaDA and each source of strings: the layer it chose, its test R² there and at the last layer, and the share of the affine read-out's fall that it recovers | `python experiments/layer_fade.py` | `figures/fade_table.py` |
| Figure 6 | Test R² at every layer of the four trained small mess3 transformers | `python experiments/readouts.py` | `figures/small_layer_curves.py` |
| Table 2 | Table 1 with the models of seed 1, and the masked model with untrained weights at both seeds | `python experiments/past_only_ceiling.py small-next-token small-next-token-seed-1 small-masked small-masked-seed-1 small-masked-untrained small-masked-untrained-seed-1` | `figures/ceiling_tables.py` |

`ceiling_tables.py` writes Tables 1 and 2 together, from one set of results, so it needs all six
models. The other results of the experiments have no figure script: each experiment prints its
headline numbers and saves them.

Six of the nine items need no GPU: Figures 1, 2, 3 and 6, and Tables 1 and 2. Their results come
from four commands, which run on a CPU:

    python experiments/law_checks.py
    python experiments/masking_grid.py
    python experiments/readouts.py
    python experiments/past_only_ceiling.py small-next-token small-next-token-seed-1 \
        small-masked small-masked-seed-1 small-masked-untrained small-masked-untrained-seed-1

The other three, Figures 4 and 5 and the table of section 5.3, read results of base LLaDA and
base Llama, which only a run on a GPU makes (see the next section). Until then their scripts stop
and name the results they need.

## Running the 8B experiments

Every experiment on the 8B models runs on one GPU with at least 24 GB of memory and bfloat16
arithmetic. The three models take about 44 GiB in the Hugging Face cache; the nine adapters take
1.4 GiB where you keep them. Meta-Llama-3-8B is gated: accept its licence on its page of the Hub,
and log in to the Hub on the machine with `huggingface-cli login`. LLaDA runs model code from its
own repository on the Hub, pinned to the commit in the model table of
`belief_state_geometry/models.py`.

A pretrained model keeps its activations on disk, one float32 file per layer, written during the
forward pass and removed when they are dropped: 19 to 54 GB for one condition; `layer_fade.py`
holds two of about 20 GB at once. They go to the folder named by
`BELIEF_STATE_GEOMETRY_SCRATCH`, or else to the system's temporary folder, so point the variable at
a large, fast local disk. A forward pass that would not fit stops before it starts and says how
much room it needs. When no run is using that folder, any `activations-*` folder in it was left by
a run that was killed and is safe to delete.

Loading a base model passes its weights through host memory: the machine needs about 16 GB of
memory or swap for it. Install the extra and name the scratch folder first:

    pip install -e ".[pretrained]"
    export BELIEF_STATE_GEOMETRY_SCRATCH=/path/on/a/fast/local/disk

The fine-tuned models need their adapters, which are not published yet (see Results); the section
Pretrained models says where the code looks for them. A script checks every model named on its
command line before it loads the first, so a missing adapter stops it at its start. The base
models need no adapter. The three 8B items of the table of figures read only `llada-base` and
`llama-base`, from three commands:

    python experiments/masking_grid.py llada-base
    python experiments/layer_fade.py llada-base
    python experiments/readouts.py llama-base

A script runs one experiment on the models it is given, and `run_8b.sh` runs every 8B experiment:

    python experiments/past_only_ceiling.py --skip-saved llada-base
    bash run_8b.sh

`run_8b.sh` runs each experiment on the models its question names, in order of priority, each
with `--skip-saved`, so it can be run again after an interruption and goes on where it stopped.
`steering.py` comes after the ceiling test whose probes it reads, and the ceiling test under the
second token assignment comes last. `run_8b.sh`'s first `run` line names fine-tuned models, so
it needs the adapters. The models compute in bfloat16, so another card or another version of a
library can change the last digits.

## Results

A script writes each result to `results/<script>/<model>/<condition>/`: one `.npy` file per
array, and `result.json`, which records the code version and the sizes and seeds of the run, and,
for a script that reads a model, the model's sha256, or for a pretrained model its commit and, for
a fine-tuned one, its adapter's sha256, and the seconds its forward pass took, and its fits where
it fits any.
`law_checks.py` reads no model, and saves under the model name `exact`.
Set `BELIEF_STATE_GEOMETRY_RESULTS` to write the results elsewhere. Read them back with
`belief_state_geometry.results.load`; a saved probe or statistic loads back as what it was.

A run with the same sizes and seeds replaces a result. A run with other sizes or seeds never does:
the script stops before it loads any model, and names both settings. To go on, delete that result's
folder, or set `BELIEF_STATE_GEOMETRY_RESULTS` to another folder. With `--skip-saved`, each script
of the table of experiments that reads a model skips each condition already saved with its sizes
and seeds from the weights the model table names now, and does not load a model whose conditions
are all saved, so an interrupted run resumes where it stopped. `layer_fade.py` measures its two
conditions together, so it skips a model only when both are saved, and otherwise measures both:

    python experiments/masking_grid.py --skip-saved

The results these experiments save will be published here; they and the adapters are not
published yet. Until then, the results of the small models are made by running their
experiments, as the table of figures gives them, and the three 8B items cannot be drawn without a
run on a GPU. A fresh copy of this folder holds no results: `results/` is made by the first
experiment that saves one, and git ignores it.

`belief_state_geometry.statistics.grid_summary` gathers the cells of one model's masking grid from
the `probe` and `shuffled` that each cell saved: the lowest and highest test R² of a cell, the
highest test R² of a shuffled refit, the gap between validation and test R² at the chosen layer,
the range of the attenuation, the share of read-outs that leave the triangle, and the cost of
reading every cell at one shared layer. After the last cell of each model, `masking_grid.py`
prints from this summary the number of cells, the range of test R², the highest shuffled R², the
gap and the single-layer cost. It reads them from the saved cells, so a run with `--skip-saved`
that skips every cell prints them too.

## Models

Twelve small transformers are in `checkpoints/`. The table in `belief_state_geometry/models.py`
gives each one's process, attention, token layout and file sha256, which loading checks.

    mess3               small-masked and small-next-token, and the same at seed 1:
                        small-masked-seed-1, small-next-token-seed-1. As a control, the masked
                        model before its first training step, at both seeds:
                        small-masked-untrained, small-masked-untrained-seed-1.
    zero_one_random     small-masked-zero-one-random, small-next-token-zero-one-random.
    random_random_xor   small-next-token-random-random-xor, and three masked models,
                        small-masked-random-random-xor, -seed-1 and -lr-0.003. None of the three
                        learned the process: each predicts an approximately uniform
                        distribution.

The ten trained models come from a previous experiment.

## Pretrained models

The table names fourteen pretrained models: three base models, each pinned to a commit of its
Hugging Face repository, and fine-tuned versions of them, each a base model with a LoRA adapter.

    llada-base, llama-base, qwen-base        LLaDA-8B-Base, Meta-Llama-3-8B and Qwen2.5-7B
    llada-base-assignment-2, llama-base-assignment-2
                                             the first two, with the second token assignment
    llada-mess3, llama-mess3, qwen-mess3     fine-tuned on mess3
    llada-mess3-assignment-2, llama-mess3-assignment-2
                                             fine-tuned on mess3 with the second assignment
    llada-zero-one-random, llama-zero-one-random, llada-random-random-xor,
    llama-random-random-xor                  fine-tuned on the two-symbol processes

Each symbol is a word with a leading space: " stone", " river" and " cloud" in the first token
assignment, " glass", " door" and " lamp" in the second. A two-symbol process takes the first two
words of the first. LLaDA attends both ways, and Llama and Qwen are causal. In `readouts.py`, LLaDA
is read at each hidden symbol, where it sees its mask token, and Llama and Qwen with nothing
hidden, Llama with its start token before the first symbol and Qwen with none. There is no Qwen
model under the second assignment or on a two-symbol process.

The adapters come from a previous experiment, each trained on the process of its row, and are not
in this repository. The code looks for each in a folder named after its model, which holds
`adapter_config.json` and `adapter_model.safetensors`: inside the folder named by
`BELIEF_STATE_GEOMETRY_ADAPTERS` if that is set, and otherwise inside `adapters/` beside the
source. Loading checks the sha256 of `adapter_model.safetensors` against the table, and says where
it looked when the folder is missing. A result of a fine-tuned model records its adapter's sha256,
so a result made with another adapter does not count as saved.

A pretrained model needs a GPU: on a machine where torch finds none, loading one stops with a
message that says so, before anything is read. `BELIEF_STATE_GEOMETRY_DEVICE=cpu` loads it on the
CPU in float32 instead; the tests use it on tiny models, and an 8B model is far too slow for it.

## Training

    python experiments/train_small.py [--steps N] [model ...]

`train_small.py` trains small models of the table. With no names, `small-masked` and
`small-next-token` are trained. Its table `RECIPES` holds the recipe of each published checkpoint,
and a model is trained by its own recipe unless `--steps` gives another number of steps. It writes
`trained/<name>.safetensors` and a record of the run, `trained/<name>.json`. It refuses to overwrite
either, never writes to `checkpoints/`, and saves no result. Training draws its strings afresh, so
retrained weights differ from the published ones. At the speed measured, 50,000 steps take about 3
hours and 80,000 about 5, on one CPU thread; the experiments use the published checkpoints instead.
`--steps 0` writes the initial weights, and the two untrained checkpoints are exactly those files.

    python experiments/finetune.py [--learning-rate R] [--steps N] <fine-tuned model>

`finetune.py` holds the recipe of the adapters: a LoRA adapter of rank 16 on the seven linear maps
of every block, trained by the objectives and the loop of `training.py`, the masked objective for
LLaDA and the next-token objective for Llama and Qwen. By default it trains for 3,000 steps of 64
strings at each of two learning rates, and keeps the rate whose last 500 steps have the lowest
mean loss. The adapters the experiments read were each trained at 1e-4 for 3,000 steps, except
`llama-zero-one-random`, trained at 3e-4 for 6,000. `finetune.py` takes the name of a fine-tuned
model of the table, needs a GPU, and writes the adapter to `trained/<name>/` and a record of the
run to `trained/<name>.json`. It refuses to overwrite either and saves no result. It draws its
strings afresh, so its adapter differs from the one from the previous experiment; to read the new
one in its place, point `BELIEF_STATE_GEOMETRY_ADAPTERS` at `trained/` and put its sha256 into the
table. The adapters the experiments read were not trained again.

## Citation

```bibtex
@InProceedings{biswas26,
  title  = {{B}elief-{S}tate {G}eometry beyond {N}ext-{T}oken {P}rediction},
  author = {Biswas, Shrey},
  booktitle = {Proceedings of the NeurReps Workshop 2026},
  series = {Proceedings of Machine Learning Research},
  year   = {2026}
}
```

## Licence

The code is under the MIT licence, in [LICENSE](LICENSE). The weights of the twelve small
transformers in `checkpoints/` are under the Creative Commons Attribution 4.0 International
licence (CC BY 4.0), as [checkpoints/LICENSE](checkpoints/LICENSE) says. The paper (`paper.pdf`)
and the poster (`poster.png`) are not part of the software and are not under the MIT licence; their
copyright stays with the author. The base models are not in this repository, and each has its own
licence: LLaDA-8B-Base the MIT licence, Qwen2.5-7B the
Apache License 2.0, and Meta-Llama-3-8B the Meta Llama 3 Community License.

## Poster

![The poster: Belief-state geometry beyond next-token prediction](poster.png)
