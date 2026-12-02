# Predicting the performance of LLM collaboration graphs using machine learning

CAP 5937 final project by Ahasan Kabir and Rakibul Hasan Rajib.

A researcher building a question-answering system can send a draft directly to a final model or ask other models to review it first. Testing every design means running the models on questions with known answers. This application takes a proposed graph of model calls and estimates how often its final answer will be correct. A researcher can use those estimates to choose a few designs to evaluate on their own questions.

The fitted predictor covers the eight language models and the short-answer review protocol used to collect our data.

## Run the predictor

Use Python 3.11–3.13 on Linux or macOS. Extract the separately supplied `Course Dataset.zip` in the repository root so that `data/arena-topology/` and `results/arena-topology-model/` sit beside `arena_model.py`. The archive supplies the example graph and fitted model.

Install the CPU dependencies and run the fork–join example.

```sh
python -m pip install networkx==3.5 scikit-learn==1.7.2 numpy==2.2.6 scipy==1.16.3 joblib==1.5.2 matplotlib==3.10.7
python arena_model.py --graph fresh-fork-join-01-mixed
```

The example prints `15.80% predicted accuracy on the 56-question development set`. When we ran that graph, it answered 14 of the 56 questions correctly (25%). To score a different design, pass its graph JSON file to `--graph`.

## How we trained and tested it

We generated 3,960 examples by varying the connections between model calls and the models assigned to them. Each label is the fraction of 56 questions the graph answered correctly. MMLU-Pro, ARC-Challenge, GSM8K and MuSiQue supplied the questions and answer keys.

We compared two ridge regressors, Extra Trees and gradient boosting. Inputs described the graph before execution, including its depth and width, the output model and which models exchanged answers. We kept all assignments of a given structure together in four-fold cross-validation and selected Extra Trees by mean absolute error.

On held-out structures from familiar families, Extra Trees missed measured accuracy by **1.28 percentage points** on average. Two thirds of those configurations used one model throughout. On the 48 full-pool mixed assignments, the error was **4.24 points** for Extra Trees and **3.51** for gradient boosting. In a separate check with 448 new questions, the fitted predictor ranked the best of 16 mixed designs second. For estimating the finalists’ actual scores, a direct 56-question run was closer on average.

## Reproduce the analyses

Run these commands from the same directory after extracting the dataset.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 python arena_model.py
python arena_ablation.py
python arena_effects.py
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 python arena_review.py
```

[Model training and prediction](arena_model.py) splits by graph structure. [Feature ablation](arena_ablation.py) varies the graph inputs. [Assignment controls](arena_effects.py) compare measured outcomes across structures. [Follow-up analyses](arena_review.py) compute the paired tests, matched-panel comparisons and mixed-assignment sensitivity checks. They write their tables to `data/arena-topology/` or `results/arena-topology-model/`.

For GPU collection and trace auditing, use the pinned dependencies in [requirements.txt](requirements.txt) and the checkpoint and workload setup in the dataset archive’s `REPRODUCE.txt`. The [graph generator](arena_graphs.py), [measurement runner](arena_measure.py) and [dataset builder](arena_dataset.py) implement those steps.
