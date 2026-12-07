# Predicting the accuracy of LLM collaboration graphs with machine learning

CAP 5937 final project by Ahasan Kabir and Rakibul Hasan Rajib. [Video presentation](https://drive.google.com/file/d/1T1JZfuAUVLDM_mFpMvFrC3YCln4n2r3X/view?usp=sharing) · [Dataset](https://drive.google.com/file/d/1bwgN2Bdn4i9iN2j0zSXJ3MyktZynJ4WV/view?usp=drive_link)

A researcher building a question-answering system can send a draft directly to a final model or ask other models to review it first. Testing every design means running the models on questions with known answers. This application takes a proposed graph of model calls and estimates how often its final answer will be correct. A researcher can use those estimates to choose a few designs to evaluate on their own questions.

The fitted predictor covers the eight language models and the short-answer review protocol used to collect our data.

## Run the predictor

Use Python 3.11–3.13 on Linux or macOS. Download [`Course Dataset.zip`](https://drive.google.com/file/d/1bwgN2Bdn4i9iN2j0zSXJ3MyktZynJ4WV/view?usp=drive_link) (216 MB) from Google Drive and extract it in the repository root so that `data/` and `results/` sit beside `accuracy_model.py`. The archive supplies the dataset, the questions, the example graphs, the fitted models and the recorded model calls.

Install the CPU dependencies and run the fork–join example.

```sh
python -m pip install networkx==3.5 scikit-learn==1.7.2 numpy==2.2.6 scipy==1.16.3 joblib==1.5.2 matplotlib==3.10.7
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
python accuracy_model.py --graph fresh-fork-join-01-mixed
```

The example prints `26.05% predicted accuracy on the 56-question development set`. When we ran that graph, it answered 14 of the 56 questions correctly (25%). To score a different design, pass its graph JSON file to `--graph`. Add `--extra-trees` to use the Extra Trees regressor instead of the selected graph neural network.

## How we trained and tested it

We generated 3,960 examples by varying the connections between model calls and the models assigned to them. Each label is the fraction of 56 questions the graph answered correctly. MMLU-Pro, ARC-Challenge, GSM8K and MuSiQue supplied the questions and answer keys.

We compared five baselines, two ridge regressors, Extra Trees, gradient boosting and a directed graph neural network. The regressors used features that describe the graph before execution, such as its depth and width, the output model and which models exchange answers. The graph neural network reads the graph itself: each node carries its model and role, and information flows along the edges in both directions. We kept all assignments of a given structure together in four-fold cross-validation, and the graph neural network had the lowest validation error (1.05 percentage points, against 1.32 for Extra Trees).

On held-out structures from familiar families, the graph neural network missed measured accuracy by **1.02 percentage points** on average, against 1.28 for Extra Trees and 5.68 for predicting the training mean. Two thirds of those configurations used one model throughout. On the 48 graphs that mix different models, the hardest case, its error was **3.14 points**, against 3.51 for gradient boosting and 4.24 for Extra Trees. In paired tests over the same graphs, it was significantly more accurate than every other model overall, while on mixed graphs its advantage over gradient boosting and neighborhood ridge was not significant. On six communication families never seen in training it missed by 1.14 points. In a separate check with 448 new questions, its predictions ranked 16 mixed designs well (Spearman ρ = 0.79) and its top three contained the best design. For estimating the finalists’ actual scores, a direct 56-question run was closer on average.

## Reproduce the analyses

Run these commands from the same directory after extracting the dataset.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 python accuracy_model.py
python feature_ablation.py
python uniform_effects.py
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 python regressor_review.py
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 python graph_network.py --jobs 8
```

[Feature-based models](accuracy_model.py) fit the baselines and regressors, splitting by graph structure. [Feature ablation](feature_ablation.py) varies the graph inputs. [Assignment controls](uniform_effects.py) compare measured outcomes across structures. [Supplementary analyses](regressor_review.py) add the assignment lookup baseline, the transfer panels and the mixed-assignment weighting check. [Graph neural network](graph_network.py) tunes the network, selects the final model and computes the paired tests against every other model; `--jobs` changes speed only. The scripts write their tables to `data/collab-graphs/` or `results/model/`.

## Check the labels and rebuild the dataset

The dataset archive includes every recorded model call, so each label can be checked on a CPU. `python measure.py dev --audit`, and the same command for the other six runs listed in `REPRODUCE.txt`, rebuilds every node’s prompt, matches it to the stored response and regrades the final answer with the [answer grader](grading.py). The [graph generator](generate_graphs.py) regenerates every graph input from fixed seeds, and the [dataset builder](build_dataset.py) rebuilds the dataset from the audited runs. To collect the responses again on GPUs, use the pinned dependencies in [requirements.txt](requirements.txt) and the steps in the dataset archive’s `REPRODUCE.txt`; the [measurement runner](measure.py) runs each graph on the questions.
