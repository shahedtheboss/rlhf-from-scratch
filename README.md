# RLHF from scratch

Learning how language models are trained with rewards, using simple PyTorch and no RL library.
The goal is to build a **Reward Hacking Lab**: train a small LLM on a reward it can cheat, measure the cheating, and fix it.

## Main result so far

![Training with a weak and a strong reward](cheating_chart.png)

A 0.5B model writes Python code and is rewarded when one visible test passes. The model already cheats sometimes,
because a few cheating examples were planted on purpose. With the weak test (left), RL turns this into its only strategy:
it passes the visible test 100% of the time and solves 0% of the unseen tasks. With hidden tests in the reward (right), cheating falls to 4%.

Lecture 4 repeats this over several seeds and explains the limits. Cheating that was rare at the start (below 10%) did not take over.

## Lectures

Read them in order.

| Notebook | What it teaches | Status |
|---|---|---|
| `01_llm_is_a_policy.ipynb` | Tokens, probabilities, sampling, REINFORCE | done |
| `02_grpo_from_scratch.ipynb` | Rollouts, advantages, GRPO loss, KL, training | done |
| `03_sft_and_reward_model.ipynb` | SFT, learning a reward from human choices, finding a length shortcut | done |
| `04_teaching_a_model_to_cheat.ipynb` | A coding task with a weak test, LoRA, GRPO, and reward hacking | done |
| 05 | Comparing ways to stop the cheating | planned |

## How to run

**Colab or Kaggle:** upload a notebook, turn on the GPU, and run all cells.

**Your own computer:** a GPU with 6 GB of memory is enough.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

## Data used

- [no_robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots): answers written by people (non-commercial license)
- [hh-rlhf](https://huggingface.co/datasets/Anthropic/hh-rlhf): pairs of answers compared by people
