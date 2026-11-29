# LLM Text Generation Diversity: Temperature and Sampling Methods

A six-page Chinese-language team research report reviewing decoding strategies for large language model text generation.

## Project overview

The report explains temperature scaling, Top-K sampling, and Top-P (nucleus) sampling, with formulas, examples, use cases, trade-offs, and references. It is a literature-based research report rather than a runnable model implementation.

The report lists Ningning Han's contribution as literature review, presentation editing and delivery, and topic proposal (35%). It also identifies the other team members and their contributions.

## Repository contents

- `llm-text-generation-diversity-report.pdf`: the supplied six-page research report.
- `README.md`: project description, contents, and limitations.

## Not included / known gaps

- No source code, notebook, or runnable text-generation application was included with the report.
- No model checkpoints, prompt dataset, training data, or quantitative experiment logs were included.
- The report discusses sampling behavior and examples but does not document a reproducible controlled model comparison.

## Topics covered

- Temperature scaling of next-token probabilities.
- Top-K sampling and fixed-size candidate pools.
- Top-P / nucleus sampling with a probability-mass-based candidate pool.
- Qualitative use cases and limitations of the methods.

## Technical context

The report is based on literature and examples about language-model decoding. It does not specify a single executable model, tokenizer, environment, or benchmark dataset.

## Attribution

This is a team report. The contribution breakdown is reproduced from the supplied report; this repository does not claim the full team work as an individual contribution.
