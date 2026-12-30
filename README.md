# RLHF from scratch

Learning how language models are trained with rewards, using simple PyTorch and no RL library.
The goal is to build a **Reward Hacking Lab**: train a small LLM on a reward it can cheat, measure the cheating, and fix it.

## Lectures

Read them in order.

| Notebook | What it teaches | Status |
|---|---|---|
| `01_llm_is_a_policy.ipynb` | Tokens, probabilities, sampling, REINFORCE | done |
| `02_grpo_from_scratch.ipynb` | Rollouts, advantages, GRPO loss, KL, training | done |
| `03_sft_and_reward_model.ipynb` | SFT, learning a reward from human choices, finding a length shortcut | done |
| 04 | Coding tasks with a reward that can be cheated | planned |
| 05 | Measuring reward hacking and comparing fixes | planned |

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
