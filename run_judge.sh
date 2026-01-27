#!/bin/bash

python ./judge.py -m anthropic/claude-sonnet-4 -f test/gpt-5-2025-08-07_cot_mix_5_15_open.json -t open >> ./log/judge_output1.log
python ./judge.py -m anthropic/claude-sonnet-4 -f test/gpt-5-2025-08-07_rag_mix_5_15_open.json -t open >> ./log/judge_output1.log